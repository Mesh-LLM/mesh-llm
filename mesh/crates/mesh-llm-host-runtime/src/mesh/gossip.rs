//! Gossip protocol: peer announcement exchange, transitive peer tracking,
//! and peer list management (add/remove/update).

use super::{
    DEAD_PEER_TTL, InviteTokenMaterial, MeshOperationalEvent, MeshPeerRemovalReason,
    MeshPolicyRejectionReason, Node, PEER_CONNECT_AND_GOSSIP_TIMEOUT, PEER_STALE_SECS,
    PeerAnnouncement, PeerInfo, connect_mesh, elapsed_ms_u64, emit_mesh_info,
    mesh_peer_operational_context, parse_invite_token, record_mesh_operational_event,
    record_mesh_operational_event_with_context,
};
use crate::crypto::{OwnershipSummary, SignedNodeOwnership, verify_node_ownership};
use crate::mesh::peer_state::policy_accepts_peer;
use crate::mesh::plugin_keys::Announced;
use crate::mesh::requirements::current_time_unix_ms;
use crate::mesh::stage_transport::PeerLifecycleCaptureEvent;
use crate::protocol::{
    ControlProtocol, GossipWithPluginKeys, NODE_PROTOCOL_GENERATION, OutboundGossip, STREAM_GOSSIP,
    connection_protocol, read_len_prefixed, write_gossip_payload,
};
use anyhow::Result;
use iroh::{EndpointAddr, EndpointId, endpoint::Connection};
use mesh_llm_membership::announcements::{
    RebroadcastAnnouncements, peer_is_idle_transitive_client, version_allowed_for_rebroadcast,
};

use mesh_llm_membership::state::MembershipState;
use mesh_llm_membership::transitions::{TransitiveMention, TransitivePeerUpdate};
use tokio::sync::{MutexGuard, OwnedSemaphorePermit};

mod admission;
mod discovery;
pub(super) use discovery::{PendingDiscovery, ReservedDial};
pub(super) mod reply_limit;

/// Minimum peer version we accept into the local mesh table and re-broadcast.
///
/// Peers below this floor are rejected at ingest in both `add_peer`
/// (direct gossip exchange) and `apply_transitive_peer` (gossip relayed
/// by a bridge peer). They do not appear in `/api/status`, do not appear
/// in the UI, and are not included in outbound gossip. A peer that updates
/// and re-announces with a version at or above the floor is accepted on
/// the next exchange.
///
/// v0.60.0 is the cut where the on-wire `hardware` block landed; peers
/// older than that predate several gossip fields the current mesh relies
/// on. Peers that don't advertise a version at all (some legacy nodes
/// leave the field unset) are conservatively accepted, on the theory that
/// a missing version is more likely to be a legitimate old node than a
/// targeted bypass.
const MIN_REBROADCAST_VERSION_MAJOR: u64 = 0;
const MIN_REBROADCAST_VERSION_MINOR: u64 = 60;
const CLIENT_AUTO_JOIN_PROBE_LIMIT: usize = 4;
const CLIENT_AUTO_JOIN_PROBE_TIMEOUT: std::time::Duration = PEER_CONNECT_AND_GOSSIP_TIMEOUT;

#[derive(Clone, Copy)]
pub(crate) struct AnnouncedPeerContext {
    remote: EndpointId,
    rtt_ms: Option<u32>,
    negotiated_protocol_generation: Option<u32>,
    direct_peer_requirements_validated: bool,
    discover_peers: bool,
}

impl AnnouncedPeerContext {
    const fn direct(remote: EndpointId, negotiated_protocol_generation: Option<u32>) -> Self {
        Self {
            remote,
            rtt_ms: None,
            negotiated_protocol_generation,
            direct_peer_requirements_validated: true,
            discover_peers: false,
        }
    }
}

pub(crate) struct JoinProbeCandidate {
    token: String,
    mesh_name: Option<String>,
    addr: EndpointAddr,
}

pub(crate) struct JoinProbeSuccess {
    candidate: JoinProbeCandidate,
    conn: Connection,
    announcements: Vec<(EndpointAddr, PeerAnnouncement)>,
    /// The candidate's verified plugin keys, stored only once it is admitted.
    plugin_keys: Announced,
    rtt_ms: u32,
    /// Held until the announcements are applied or dropped.
    turn: Option<OwnedSemaphorePermit>,
    elapsed: std::time::Duration,
}

#[cfg(test)]
impl JoinProbeSuccess {
    /// Test-only constructor so sibling test modules can drive
    /// `commit_join_probe_success` against a real QUIC connection.
    pub(super) fn new_for_tests(
        token: String,
        mesh_name: Option<String>,
        addr: EndpointAddr,
        conn: Connection,
        announcements: Vec<(EndpointAddr, PeerAnnouncement)>,
        rtt_ms: u32,
    ) -> Self {
        Self {
            candidate: JoinProbeCandidate {
                token,
                mesh_name,
                addr,
            },
            conn,
            announcements,
            plugin_keys: Announced::default(),
            rtt_ms,
            turn: None,
            elapsed: std::time::Duration::from_millis(0),
        }
    }

    /// The plugin keys the candidate announced in its gossip.
    pub(super) fn with_plugin_keys(mut self, plugin_keys: impl Into<Announced>) -> Self {
        self.plugin_keys = plugin_keys.into();
        self
    }
}

pub(crate) fn emit_join_probe_race_started(candidate_count: usize) {
    tracing::info!(
        candidates = candidate_count,
        timeout_ms = CLIENT_AUTO_JOIN_PROBE_TIMEOUT.as_millis(),
        "Racing auto-join bootstrap candidates"
    );
    emit_mesh_info(format!(
        "Racing {candidate_count} auto-join bootstrap candidates"
    ));
}

pub(crate) fn emit_join_probe_fallback(last_error: Option<&anyhow::Error>) {
    if let Some(error) = last_error {
        tracing::debug!(
            "No auto-join candidate completed the fast probe; falling back to serial join: {error:#}"
        );
    }
    emit_mesh_info(
        "No auto-join candidate completed the fast probe; falling back to serial join".to_string(),
    );
}

impl Node {
    async fn validate_and_capture_inbound_gossip(
        &self,
        protocol: ControlProtocol,
        their_announcements: &[(EndpointAddr, PeerAnnouncement)],
        context: AnnouncedPeerContext,
    ) -> Result<()> {
        self.validate_direct_announcement_before_payload_apply(their_announcements, context)
            .await?;

        let (recovered_from_dead, prior_state) = {
            let mut state = self.state.lock().await;
            let recovered_from_dead = state.dead_peers.remove(&context.remote).is_some();
            state.departed_peers.remove(&context.remote);
            let prior_state = state
                .peers
                .get(&context.remote)
                .map(|peer| {
                    if peer.last_seen >= peer.last_mentioned {
                        "direct"
                    } else {
                        "transitive"
                    }
                })
                .unwrap_or("unknown")
                .to_string();
            if recovered_from_dead {
                super::emit_mesh_info(format!(
                    "🔄 Dead peer {} is gossiping — clearing dead status",
                    context.remote.fmt_short()
                ));
            }
            (recovered_from_dead, prior_state)
        };
        self.capture_gossip_inbound(context.remote, protocol, their_announcements.len());
        self.capture_direct_proof_of_life(
            context.remote,
            protocol,
            their_announcements.len(),
            recovered_from_dead,
            &prior_state,
        );
        Ok(())
    }

    pub(crate) async fn apply_announced_peer(
        &self,
        peer_id: EndpointId,
        addr: &EndpointAddr,
        ann: &PeerAnnouncement,
        context: AnnouncedPeerContext,
    ) -> Result<()> {
        let remote = context.remote;
        if peer_id == self.endpoint.id() {
            // Our own announcement echoed back is normal gossip: peers
            // rebroadcast their full peer table, including us. A peer sharing
            // our key is detected at join time instead, where the token
            // names our own id (#1699).
            return Ok(());
        }
        if !self
            .admits_mesh_peer(peer_id, remote, ann.mesh_id.as_deref())
            .await?
        {
            return Ok(());
        }
        if peer_id == remote {
            if !context.direct_peer_requirements_validated
                && let Err(reason) = self
                    .validate_direct_peer_requirements(
                        remote,
                        ann,
                        context.negotiated_protocol_generation,
                    )
                    .await
            {
                self.record_mesh_requirement_rejection(
                    super::requirements::MeshRequirementRejectionSource::Gossip,
                    Some(remote),
                    reason.clone(),
                )
                .await;
                self.state
                    .lock()
                    .await
                    .requirement_rejected_peers
                    .insert(remote);
                anyhow::bail!(
                    "peer {} rejected by mesh requirements: {}",
                    remote.fmt_short(),
                    reason.code()
                );
            }
            if self
                .add_peer_after_direct_requirements_validated(
                    remote,
                    addr.clone(),
                    ann,
                    context.negotiated_protocol_generation,
                )
                .await
            {
                if let Some(ref their_id) = ann.mesh_id {
                    self.set_mesh_id(their_id.clone()).await;
                }
                self.merge_remote_demand(&ann.model_demand);
                if let Some(rtt_ms) = context.rtt_ms {
                    self.update_peer_rtt(remote, rtt_ms).await;
                }
            }
            return Ok(());
        }
        if let Err(err) = self
            .validate_peer_announcement_against_active_policy(peer_id, ann)
            .await
        {
            tracing::debug!(
                "ignoring transitive peer {} because its policy announcement did not match the active mesh: {}",
                peer_id.fmt_short(),
                err.code()
            );
            return Ok(());
        }
        self.apply_transitive_peer(peer_id, addr, ann, remote, context.discover_peers)
            .await;
        Ok(())
    }

    pub(crate) async fn apply_announced_peers(
        &self,
        remote: EndpointId,
        their_announcements: &[(EndpointAddr, PeerAnnouncement)],
        rtt_ms: Option<u32>,
        negotiated_protocol_generation: Option<u32>,
        direct_peer_requirements_validated: bool,
    ) -> Result<()> {
        self.apply_announced_peers_with_context(
            their_announcements,
            AnnouncedPeerContext {
                remote,
                rtt_ms,
                negotiated_protocol_generation,
                direct_peer_requirements_validated,
                discover_peers: false,
            },
        )
        .await
    }

    async fn apply_announced_peers_with_context(
        &self,
        their_announcements: &[(EndpointAddr, PeerAnnouncement)],
        context: AnnouncedPeerContext,
    ) -> Result<()> {
        if !context.direct_peer_requirements_validated {
            self.validate_direct_announcement_before_payload_apply(their_announcements, context)
                .await?;
        } else {
            // Requirement validation is not an ownership admission proof.
            self.validate_direct_owner_before_payload_apply(their_announcements, context)
                .await?;
        }
        let context = AnnouncedPeerContext {
            direct_peer_requirements_validated: true,
            ..context
        };
        // The sender first, though it lists itself last. Its answer may wait for
        // its admission, which must not wait until plugins hear of the others.
        let (sender, others): (Vec<_>, Vec<_>) = their_announcements
            .iter()
            .partition(|(addr, _)| addr.id == context.remote);
        for (addr, ann) in sender.into_iter().chain(others) {
            self.apply_announced_peer(addr.id, addr, ann, context)
                .await?;
        }
        self.request_peer_evidence_refresh().await;
        Ok(())
    }

    pub(crate) async fn refresh_gossip_path_rtt(
        &self,
        remote: EndpointId,
        ceiling_rtt_ms: Option<u32>,
    ) {
        let conn = self.state.lock().await.connections.get(&remote).cloned();
        let Some(conn) = conn else {
            return;
        };
        self.refresh_gossip_path_rtt_for_connection(remote, &conn, ceiling_rtt_ms)
            .await;
    }

    pub(crate) async fn refresh_gossip_path_rtt_for_connection(
        &self,
        remote: EndpointId,
        conn: &Connection,
        ceiling_rtt_ms: Option<u32>,
    ) {
        let capture_source = if ceiling_rtt_ms.is_some() {
            "gossip_round_trip_path"
        } else {
            "inbound_gossip_path"
        };
        let Some(observation) = self.capture_selected_connection_path(remote, conn, capture_source)
        else {
            return;
        };
        if let Some(path_rtt_ms) = observation.rtt_ms {
            if ceiling_rtt_ms.is_some_and(|ceiling| path_rtt_ms >= ceiling) {
                self.update_peer_selected_path(remote, observation).await;
                return;
            }
            // Every gossip exchange with every peer passes here, so this is
            // debug output rather than an operator line.
            tracing::debug!(
                "📡 Peer {} RTT: {}ms ({}){}",
                remote.fmt_short(),
                path_rtt_ms,
                observation.path_type,
                if ceiling_rtt_ms.is_some() {
                    " [path info]"
                } else {
                    ""
                }
            );
        }
        self.update_peer_selected_path(remote, observation).await;
    }

    pub(crate) async fn remove_disallowed_peer(&self, id: EndpointId) {
        let mut state = self.state.lock().await;
        self.unlist_refused_peer(&mut state, id);
    }

    /// Drops a refused peer from the table and tells the plugins, which hear of
    /// every peer that is listed. They do in a task of its own: one that stalls
    /// must not hold up the next refusal, and the caller may end with the
    /// connection of the peer.
    fn unlist_refused_peer(&self, state: &mut MembershipState, id: EndpointId) {
        self.plugin_keys.purge_peer(id);
        let peer = state.peers.get(&id).cloned();
        if let Some(admitted_count) = state.remove_disallowed_peer(id) {
            let _ = self.peer_change_tx.send(admitted_count);
            let node = self.clone();
            tokio::spawn(async move {
                node.emit_plugin_mesh_event(
                    crate::plugin::proto::mesh_event::Kind::PeerDown,
                    peer.as_ref(),
                    String::new(),
                )
                .await;
            });
        }
    }

    pub(crate) async fn peer_owner_summary(
        &self,
        id: EndpointId,
        attestation: Option<&SignedNodeOwnership>,
    ) -> OwnershipSummary {
        let trust_store = self.trust_store.lock().await.clone();
        verify_node_ownership(
            attestation,
            id.as_bytes(),
            &trust_store,
            self.trust_policy,
            current_time_unix_ms(),
        )
    }

    pub(crate) async fn reject_direct_peer_for_policy(
        &self,
        id: EndpointId,
        owner_summary: &OwnershipSummary,
    ) -> bool {
        if policy_accepts_peer(self.trust_policy, owner_summary) {
            return false;
        }
        let state = self.state.lock().await;
        self.refuse_peer(state, id, owner_summary).await;
        true
    }

    /// Drops a peer and closes its connection, unless the certificate it is
    /// listed with is accepted: the refused one may come from an older
    /// announcement. Says whether it did.
    ///
    /// Takes over the lock, so that a caller can verify the listed certificate
    /// and refuse the peer before a renewed one is listed.
    pub(super) async fn refuse_peer(
        &self,
        mut state: MutexGuard<'_, MembershipState>,
        id: EndpointId,
        owner_summary: &OwnershipSummary,
    ) -> bool {
        if let Some(peer) = state.peers.get(&id).filter(|peer| peer.is_admitted()) {
            let listed = self
                .peer_owner_summary(id, peer.owner_attestation.as_ref())
                .await;
            if policy_accepts_peer(self.trust_policy, &listed) {
                return false;
            }
        }
        let last_status = state.policy_rejected_peers.get(&id).cloned();
        let newly_rejected = last_status.as_ref() != Some(&owner_summary.status);
        if newly_rejected {
            tracing::warn!(
                "Rejecting peer {} due to owner policy: {:?}",
                id.fmt_short(),
                owner_summary.status
            );
            state
                .policy_rejected_peers
                .insert(id, owner_summary.status.clone());
        }
        self.unlist_refused_peer(&mut state, id);
        let connection = state.connections.get(&id).cloned();
        drop(state);
        if newly_rejected
            && let Some(reason) =
                MeshPolicyRejectionReason::from_ownership_status(&owner_summary.status)
        {
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::GossipPolicyRejected(reason),
                mesh_peer_operational_context(id, self.authenticated_peer_path(id).await),
            );
        }
        // Otherwise the streams it already opened would keep running.
        if let Some(connection) = connection {
            connection.close(0u32.into(), b"owner-policy");
        }
        true
    }

    pub(crate) async fn publish_direct_peer_update(
        &self,
        updated_peer: PeerInfo,
        changed: bool,
        should_publish_count: bool,
        count: usize,
    ) {
        let capture_event = if should_publish_count {
            "peer_direct_update"
        } else {
            "peer_direct_seen"
        };
        self.capture_peer_observation(capture_event, &updated_peer, "direct", None);
        if should_publish_count {
            let _ = self.peer_change_tx.send(count);
        }
        if changed {
            self.emit_plugin_mesh_event(
                crate::plugin::proto::mesh_event::Kind::PeerUpdated,
                Some(&updated_peer),
                String::new(),
            )
            .await;
        }
    }

    async fn upsert_existing_direct_peer(
        &self,
        mut state: MutexGuard<'_, MembershipState>,
        id: EndpointId,
        addr: EndpointAddr,
        ann: &PeerAnnouncement,
        owner_summary: OwnershipSummary,
        now: std::time::Instant,
    ) {
        let Some(update) = state.upsert_existing_direct_peer(id, addr, ann, owner_summary, now)
        else {
            return;
        };
        drop(state);
        self.publish_direct_peer_update(
            update.peer,
            update.changed,
            update.publish_count,
            update.admitted_count,
        )
        .await;
    }

    async fn insert_new_direct_peer(
        &self,
        mut state: MutexGuard<'_, MembershipState>,
        id: EndpointId,
        addr: EndpointAddr,
        ann: &PeerAnnouncement,
        owner_summary: OwnershipSummary,
    ) {
        tracing::info!(
            "Peer added: {} role={:?} vram={:.1}GB assigned={:?} catalog={:?} (total: {})",
            id.fmt_short(),
            ann.role,
            ann.vram_bytes as f64 / 1e9,
            ann.serving_models.first(),
            ann.available_models,
            state.peers.len() + 1
        );
        let (peer, count) = state.insert_new_direct_peer(id, addr, ann, owner_summary);
        drop(state);
        self.capture_peer_observation("peer_direct_add", &peer, "direct", None);
        record_mesh_operational_event_with_context(
            MeshOperationalEvent::GossipDirectPeerPromoted,
            mesh_peer_operational_context(id, self.authenticated_peer_path(id).await)
                .numeric_summary("direct_peers", count as u64),
        );
        let _ = self.peer_change_tx.send(count);
        self.emit_plugin_mesh_event(
            crate::plugin::proto::mesh_event::Kind::PeerUp,
            Some(&peer),
            String::new(),
        )
        .await;
    }

    /// Open a gossip stream on an existing connection to exchange peer info.
    pub(super) async fn initiate_gossip(&self, conn: Connection, remote: EndpointId) -> Result<()> {
        self.exchange_and_apply_gossip(conn, remote).await?;
        self.start_peer_discovery().await;
        Ok(())
    }

    pub(super) async fn exchange_and_apply_gossip(
        &self,
        conn: Connection,
        remote: EndpointId,
    ) -> Result<()> {
        // Timeout only the gossip round-trip. A misbehaving peer may accept the
        // QUIC connection and even the bi-stream but never send a gossip response,
        // blocking the join path indefinitely and preventing fallback to other
        // candidates.
        match tokio::time::timeout(
            PEER_CONNECT_AND_GOSSIP_TIMEOUT,
            self.gossip_round_trip(&conn, remote),
        )
        .await
        {
            Ok(Ok((_turn, (their_announcements, their_plugin_keys), rtt_ms))) => {
                self.apply_gossip_announcements(remote, rtt_ms, &their_announcements, true)
                    .await?;
                self.store_plugin_keys_if_admitted(remote, their_plugin_keys)
                    .await;
                if !self.state.lock().await.connections.contains_key(&remote) {
                    self.refresh_gossip_path_rtt_for_connection(remote, &conn, Some(rtt_ms))
                        .await;
                }
                Ok(())
            }
            Ok(Err(e)) => Err(e),
            Err(_) => anyhow::bail!(
                "gossip exchange with {} timed out ({}s)",
                remote.fmt_short(),
                PEER_CONNECT_AND_GOSSIP_TIMEOUT.as_secs()
            ),
        }
    }

    pub(crate) async fn join_first_responsive_candidate(
        &self,
        join_attempts: &[(String, Option<String>)],
    ) -> Result<Option<(String, Option<String>)>> {
        let candidates = self.collect_join_probe_candidates(join_attempts).await;
        if candidates.len() <= 1 {
            tracing::debug!(
                valid_candidates = candidates.len(),
                "auto-join probe skipped"
            );
            return Ok(None);
        }

        emit_join_probe_race_started(candidates.len());
        match self.race_join_probe_candidates(candidates).await {
            Some(success) => self.commit_join_probe_success(success).await.map(Some),
            None => Ok(None),
        }
    }

    pub(crate) async fn collect_join_probe_candidates(
        &self,
        join_attempts: &[(String, Option<String>)],
    ) -> Vec<JoinProbeCandidate> {
        if join_attempts.len() <= 1 {
            return Vec::new();
        }

        let mut candidates = Vec::new();
        let mut invalid = 0usize;
        for (token, mesh_name) in join_attempts.iter().take(CLIENT_AUTO_JOIN_PROBE_LIMIT) {
            match self
                .prepare_join_probe_candidate(token, mesh_name.clone())
                .await
            {
                Ok(Some(candidate)) => candidates.push(candidate),
                Ok(None) => {}
                Err(error) => {
                    invalid += 1;
                    tracing::debug!("Skipping invalid auto-join candidate: {error:#}");
                }
            }
        }
        tracing::debug!(
            valid_candidates = candidates.len(),
            invalid_candidates = invalid,
            "collected auto-join probe candidates"
        );
        candidates
    }

    pub(crate) async fn race_join_probe_candidates(
        &self,
        candidates: Vec<JoinProbeCandidate>,
    ) -> Option<JoinProbeSuccess> {
        let mut probes = tokio::task::JoinSet::new();
        for candidate in candidates {
            let node = self.clone();
            probes.spawn(async move { node.probe_join_candidate(candidate).await });
        }

        let mut last_error = None;
        while let Some(result) = probes.join_next().await {
            match result {
                Ok(Ok(success)) => {
                    probes.abort_all();
                    return Some(success);
                }
                Ok(Err(error)) => {
                    tracing::debug!("auto-join candidate probe failed: {error:#}");
                    last_error = Some(error);
                }
                Err(error) => {
                    tracing::debug!("auto-join candidate probe task failed: {error:#}");
                }
            }
        }

        emit_join_probe_fallback(last_error.as_ref());
        None
    }

    pub(crate) async fn prepare_join_probe_candidate(
        &self,
        token: &str,
        mesh_name: Option<String>,
    ) -> Result<Option<JoinProbeCandidate>> {
        let addr = match parse_invite_token(token)
            .map_err(|reason| anyhow::anyhow!("join rejected: {}", reason.code()))?
        {
            InviteTokenMaterial::Legacy(addr) => addr,
            // Requirement-aware bootstrap tokens may require installing the
            // signed policy before gossip. Keep those on the established
            // serial join path rather than probing them out-of-band.
            InviteTokenMaterial::Signed(_) => return Ok(None),
        };

        if addr.id == self.endpoint.id() {
            return Ok(None);
        }

        let mut state = self.state.lock().await;
        if state.connections.contains_key(&addr.id) || state.pending_connection_is_active(addr.id) {
            return Ok(None);
        }
        if state
            .dead_peers
            .get(&addr.id)
            .is_some_and(|t| t.elapsed() < DEAD_PEER_TTL)
        {
            return Ok(None);
        }
        drop(state);

        Ok(Some(JoinProbeCandidate {
            token: token.to_string(),
            mesh_name,
            addr,
        }))
    }

    pub(crate) async fn probe_join_candidate(
        &self,
        candidate: JoinProbeCandidate,
    ) -> Result<JoinProbeSuccess> {
        let peer_id = candidate.addr.id;
        let started = std::time::Instant::now();
        let result = tokio::time::timeout(CLIENT_AUTO_JOIN_PROBE_TIMEOUT, async {
            let conn = connect_mesh(&self.endpoint, candidate.addr.clone()).await?;
            let (turn, (announcements, plugin_keys), rtt_ms) =
                self.gossip_round_trip(&conn, peer_id).await?;
            Ok::<_, anyhow::Error>((conn, announcements, plugin_keys, rtt_ms, turn))
        })
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "candidate {} timed out after {}s",
                peer_id.fmt_short(),
                CLIENT_AUTO_JOIN_PROBE_TIMEOUT.as_secs()
            )
        })??;

        Ok(JoinProbeSuccess {
            candidate,
            conn: result.0,
            announcements: result.1,
            plugin_keys: result.2,
            rtt_ms: result.3,
            turn: result.4,
            elapsed: started.elapsed(),
        })
    }

    pub(super) async fn commit_join_probe_success(
        &self,
        success: JoinProbeSuccess,
    ) -> Result<(String, Option<String>)> {
        let JoinProbeSuccess {
            turn: _turn,
            candidate,
            conn,
            announcements,
            plugin_keys,
            rtt_ms,
            elapsed,
        } = success;
        let peer_id = candidate.addr.id;

        {
            let mut state = self.state.lock().await;
            state.dead_peers.remove(&peer_id);
            state.departed_peers.remove(&peer_id);
            state.connections.insert(peer_id, conn.clone());
            state
                .redial_backoff
                .connected(peer_id, std::time::Instant::now());
        }
        let node_for_dispatch = self.clone();
        let conn_for_dispatch = conn.clone();
        tokio::spawn(async move {
            node_for_dispatch
                .dispatch_streams(conn_for_dispatch, peer_id)
                .await;
        });

        if let Err(error) = self
            .apply_gossip_announcements(peer_id, rtt_ms, &announcements, true)
            .await
        {
            // Drop the tracked entry AND close the QUIC connection. The
            // dispatcher task above holds its own `conn` clone, so removing the
            // map entry alone would leave a live, keep-alive'd connection and a
            // running dispatcher for a peer nobody tracks (and one whose
            // close-recovery path could even reconnect it). Closing here makes
            // the dispatcher's `accept_*` calls error so it unwinds cleanly.
            self.state.lock().await.connections.remove(&peer_id);
            conn.close(0u32.into(), b"join announcement-apply failed");
            record_mesh_operational_event(MeshOperationalEvent::AutoJoinFailed);
            return Err(error);
        }
        self.store_plugin_keys_if_admitted(peer_id, plugin_keys)
            .await;

        // Match `connect_to_peer`: the probe gossip RTT above likely reflects
        // relay latency, so refresh the selected-path/RTT after holepunch.
        self.schedule_selected_path_recheck(peer_id);
        self.start_peer_discovery().await;

        tracing::info!(
            peer = %peer_id.fmt_short(),
            elapsed_ms = elapsed_ms_u64(elapsed),
            rtt_ms,
            "Fast auto-join probe selected bootstrap candidate"
        );
        emit_mesh_info(format!(
            "Fast auto-join selected peer {} in {}ms",
            peer_id.fmt_short(),
            elapsed_ms_u64(elapsed)
        ));
        record_mesh_operational_event(MeshOperationalEvent::AutoJoinSucceeded);

        Ok((candidate.token, candidate.mesh_name))
    }

    pub(super) async fn initiate_gossip_inner(
        &self,
        conn: Connection,
        remote: EndpointId,
        discover_peers: bool,
    ) -> Result<()> {
        let (_turn, (their_announcements, their_plugin_keys), rtt_ms) =
            self.gossip_round_trip(&conn, remote).await?;
        self.apply_gossip_announcements(remote, rtt_ms, &their_announcements, discover_peers)
            .await?;
        self.store_plugin_keys_if_admitted(remote, their_plugin_keys)
            .await;
        if !self.state.lock().await.connections.contains_key(&remote) {
            self.refresh_gossip_path_rtt_for_connection(remote, &conn, Some(rtt_ms))
                .await;
        }
        if discover_peers {
            self.start_peer_discovery().await;
        }
        Ok(())
    }

    /// One gossip exchange: the remote's announcements and verified plugin
    /// keys, and the round-trip time. Validates the direct sender before
    /// retaining signed records; the caller stores plugin keys only once
    /// the remote is admitted (`store_plugin_keys_if_admitted`), and keeps
    /// the permit until it has applied the announcements.
    pub(crate) async fn gossip_round_trip(
        &self,
        conn: &Connection,
        remote: EndpointId,
    ) -> Result<(Option<OwnedSemaphorePermit>, GossipWithPluginKeys, u32)> {
        let protocol = connection_protocol(conn);
        let t0 = std::time::Instant::now();
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(&[STREAM_GOSSIP]).await?;

        // Whether the remote is admitted shows only in its answer. The rest of
        // the table follows with the next exchange.
        let outbound = if self.may_receive_mesh_data(remote).await {
            self.collect_outbound_gossip().await
        } else {
            self.collect_own_outbound_gossip().await
        };
        write_gossip_payload(
            &mut send,
            protocol,
            &outbound,
            self.endpoint.id(),
            &self.plugin_keys.own_announced(),
            &self.gossip_encoder,
            remote,
        )
        .await?;
        send.finish()?;

        let buf = read_len_prefixed(&mut recv).await?;
        let rtt_ms = t0.elapsed().as_millis() as u32;
        // Before the decode, so that the decoded message never waits for the remote.
        let _ = recv.read_to_end(0).await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        let (turn, inbound, their_plugin_keys) = self
            .decode_direct_gossip(protocol, remote, &buf, true)
            .await?;
        let their_announcements = self.resolve_inbound_gossip(remote, inbound).await;
        Ok((turn, (their_announcements, their_plugin_keys), rtt_ms))
    }

    /// Apply peer announcements and refresh observed path latency.
    pub(crate) async fn apply_gossip_announcements(
        &self,
        remote: EndpointId,
        rtt_ms: u32,
        their_announcements: &[(EndpointAddr, PeerAnnouncement)],
        discover_peers: bool,
    ) -> Result<()> {
        // A dial or redial is tracked only after this, so a reply with nothing
        // live is the first connection back.
        self.state.lock().await.forget_dead_peers_if_offline();
        self.apply_announced_peers_with_context(
            their_announcements,
            AnnouncedPeerContext {
                remote,
                rtt_ms: Some(rtt_ms),
                negotiated_protocol_generation: Some(NODE_PROTOCOL_GENERATION),
                direct_peer_requirements_validated: false,
                discover_peers,
            },
        )
        .await?;

        // Also check the connection's actual path info — the gossip round-trip
        // time above may reflect relay latency even if a direct path is now active.
        self.refresh_gossip_path_rtt(remote, Some(rtt_ms)).await;

        Ok(())
    }

    /// A remote that isn't admitted gets only our own announcement. One that
    /// reconnects in a loop gets the whole table a few times per interval, and
    /// after that the same (#3070).
    pub(super) async fn collect_gossip_reply(&self, remote: EndpointId) -> OutboundGossip {
        if self.may_receive_mesh_data(remote).await
            && self.gossip_reply_limiter.allow_full_reply(remote)
        {
            tracing::debug!("Inbound gossip from {}", remote.fmt_short());
            return self.collect_outbound_gossip().await;
        }
        tracing::debug!(
            remote = %remote.fmt_short(),
            "Inbound gossip: not admitted, or full replies used up for this interval; replying with own announcement only"
        );
        self.collect_own_outbound_gossip().await
    }

    async fn answer_gossip(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        outbound: &OutboundGossip,
        send: &mut iroh::endpoint::SendStream,
        recv: &mut iroh::endpoint::RecvStream,
    ) -> Result<()> {
        write_gossip_payload(
            send,
            protocol,
            outbound,
            self.endpoint.id(),
            &self.plugin_keys.own_announced(),
            &self.gossip_encoder,
            remote,
        )
        .await?;
        send.finish()?;

        let _ = recv.read_to_end(0).await;
        Ok(())
    }

    pub(super) async fn handle_gossip_stream(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        mut send: iroh::endpoint::SendStream,
        mut recv: iroh::endpoint::RecvStream,
    ) -> Result<()> {
        let buf = super::pre_admission::read_pre_admission_frame(&mut recv).await?;
        let (turn, inbound, their_plugin_keys) = self
            .decode_direct_gossip(protocol, remote, &buf, false)
            .await?;
        drop(buf);
        let their_announcements = self.resolve_inbound_gossip(remote, inbound).await;
        let negotiated_protocol_generation = match protocol {
            ControlProtocol::ProtoV1 => Some(NODE_PROTOCOL_GENERATION),
        };
        let context = AnnouncedPeerContext::direct(remote, negotiated_protocol_generation);
        self.validate_and_capture_inbound_gossip(protocol, &their_announcements, context)
            .await?;

        let apply = async move {
            // Declared first, so that it's released only once the message is gone.
            let (_turn, their_announcements) = (turn, their_announcements);
            self.apply_announced_peers(
                remote,
                &their_announcements,
                None,
                negotiated_protocol_generation,
                true,
            )
            .await?;
            self.store_plugin_keys_if_admitted(remote, their_plugin_keys)
                .await;
            self.refresh_gossip_path_rtt(remote, None).await;
            self.enqueue_inbound_discovery(&their_announcements).await;
            anyhow::Ok(())
        };
        // Each answer goes out while the message is applied, so that a peer that
        // never takes its answer doesn't keep its message in memory.
        if self.may_receive_mesh_data(remote).await {
            let outbound = self.collect_gossip_reply(remote).await;
            let answer = self.answer_gossip(remote, protocol, &outbound, &mut send, &mut recv);
            let (answered, applied) = tokio::join!(answer, apply);
            return answered.and(applied);
        }
        // Where peers are screened, the answer to a new one waits for its
        // admission. It then has the whole table, so that joining takes one
        // exchange. It doesn't wait until the plugins have heard of the
        // peer: one that stalls would hold up the join.
        let (applied, done) = tokio::sync::oneshot::channel();
        let apply = async {
            apply.await?;
            let _ = applied.send(());
            anyhow::Ok(())
        };
        let answer = async {
            tokio::select! {
                () = self.admitted(remote) => {}
                applied = done => if applied.is_err() {
                    return Ok(());
                }
            }
            let outbound = self.collect_gossip_reply(remote).await;
            self.answer_gossip(remote, protocol, &outbound, &mut send, &mut recv)
                .await
        };
        let (applied, answered) = tokio::join!(apply, answer);
        applied.and(answered)
    }

    /// Lists a peer's plugin keys only while it is an admitted member. Checked
    /// and written under the state lock, as every removal clears them, so a
    /// peer rejected or removed in between is never listed again.
    pub(crate) async fn store_plugin_keys_if_admitted(
        &self,
        id: EndpointId,
        announced: impl Into<Announced>,
    ) {
        let state = self.state.lock().await;
        if state.peers.get(&id).is_some_and(|peer| peer.is_admitted()) {
            self.plugin_keys.set_peer(id, announced);
        }
    }

    pub(super) async fn remove_peer(&self, id: EndpointId, reason: MeshPeerRemovalReason) {
        let mut state = self.state.lock().await;
        // A redial or recovered handshake can fail while the peer reconnects
        // on its own. Checked under the lock that removes the peer, so the
        // connection it installed keeps it in routing.
        if reason.yields_to_live_connection()
            && state
                .connections
                .get(&id)
                .is_some_and(|conn| conn.close_reason().is_none())
        {
            tracing::info!(
                "Keeping peer {}: it reconnected while our own attempt failed",
                id.fmt_short()
            );
            return;
        }
        // A peer we could not reach again is dead to transitive discovery for
        // DEAD_PEER_TTL, as one removed by heartbeat or a confirmed PEER_DOWN
        // is, so gossip that still lists it does not queue a new dial. Its own
        // reconnection clears the entry.
        if reason.yields_to_live_connection() && state.peers.contains_key(&id) {
            state.dead_peers.insert(id, std::time::Instant::now());
        }
        // A peer that leaves stops being listed with plugin keys; what it
        // withdrew stays listed.
        self.plugin_keys.forget_peer(id);
        if let Some(removed) = state.remove_peer(id) {
            let peer = removed.peer;
            let had_connection = removed.had_connection;
            let last_seen_age_ms = super::elapsed_ms_u64(peer.last_seen.elapsed());
            let last_mentioned_age_ms = super::elapsed_ms_u64(peer.last_mentioned.elapsed());
            let bridge_id = peer
                .propagated_latency
                .as_ref()
                .and_then(|latency| latency.observer_id);
            tracing::info!(
                "Peer removed: {} (total: {})",
                id.fmt_short(),
                removed.remaining_count
            );
            let count = removed.admitted_count;
            drop(state);
            self.capture_peer_lifecycle_event(PeerLifecycleCaptureEvent {
                event: "peer_removed",
                peer: id,
                reason: reason.reason_code(),
                reporter: None,
                last_seen_age_ms: Some(last_seen_age_ms),
                last_mentioned_age_ms: Some(last_mentioned_age_ms),
                had_connection: Some(had_connection),
                bridge_id,
            });
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::GossipPeerRemoved(reason),
                mesh_peer_operational_context(id, peer.selected_path)
                    .numeric_summary("direct_peers", count as u64),
            );
            let _ = self.peer_change_tx.send(count);
            self.emit_plugin_mesh_event(
                crate::plugin::proto::mesh_event::Kind::PeerDown,
                Some(&peer),
                String::new(),
            )
            .await;
        }
    }

    #[cfg(test)]
    pub(super) async fn add_peer(
        &self,
        id: EndpointId,
        addr: EndpointAddr,
        ann: &PeerAnnouncement,
        negotiated_protocol_generation: Option<u32>,
    ) {
        if let Err(reason) = self
            .validate_direct_peer_requirements(id, ann, negotiated_protocol_generation)
            .await
        {
            self.record_mesh_requirement_rejection(
                super::requirements::MeshRequirementRejectionSource::Gossip,
                Some(id),
                reason.clone(),
            )
            .await;
            tracing::warn!(
                "Rejecting peer {} before promotion: {}",
                id.fmt_short(),
                reason.code()
            );
            let mut state = self.state.lock().await;
            state.requirement_rejected_peers.insert(id);
            self.unlist_refused_peer(&mut state, id);
            return;
        }
        self.add_peer_after_direct_requirements_validated(
            id,
            addr,
            ann,
            negotiated_protocol_generation,
        )
        .await;
    }

    pub(crate) async fn add_peer_after_direct_requirements_validated(
        &self,
        id: EndpointId,
        addr: EndpointAddr,
        ann: &PeerAnnouncement,
        _negotiated_protocol_generation: Option<u32>,
    ) -> bool {
        // Reject ingest from peers below the supported version floor. They
        // are not added to local state, do not appear in /api/status, and
        // are not re-broadcast. A peer that updates and re-announces will
        // be accepted on the next exchange.
        if !version_allowed_for_rebroadcast(ann.version.as_deref()) {
            tracing::debug!(
                "Refusing direct peer {} below version floor (advertised {:?})",
                id.fmt_short(),
                ann.version
            );
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::GossipIncompatibleVersionRejected,
                mesh_peer_operational_context(id, self.authenticated_peer_path(id).await),
            );
            self.remove_disallowed_peer(id).await;
            return false;
        }
        // Held until the peer is listed: a revocation that comes in between
        // would check the peers before this one is there.
        let mut state = self.state.lock().await;
        let owner_summary = self
            .peer_owner_summary(id, ann.owner_attestation.as_ref())
            .await;
        if !policy_accepts_peer(self.trust_policy, &owner_summary) {
            self.refuse_peer(state, id, &owner_summary).await;
            self.capture_peer_rejected(id, &addr, ann, &owner_summary, "direct", None);
            return false;
        }
        state.policy_rejected_peers.remove(&id);
        state.requirement_rejected_peers.remove(&id);
        if id == self.endpoint.id() {
            return false;
        }
        let now = std::time::Instant::now();
        // If this peer was previously dead, clear it — add_peer is only called
        // after a successful gossip exchange, which is proof of life.
        let recovered = state.dead_peers.remove(&id).is_some();
        state.departed_peers.remove(&id);
        if recovered {
            super::emit_mesh_info(format!(
                "🔄 Peer {} back from the dead (successful gossip)",
                id.fmt_short()
            ));
        }
        if state.peers.contains_key(&id) {
            self.upsert_existing_direct_peer(state, id, addr, ann, owner_summary, now)
                .await;
        } else {
            self.insert_new_direct_peer(state, id, addr, ann, owner_summary)
                .await;
        }
        true
    }

    #[cfg(test)]
    pub(super) async fn update_transitive_peer(
        &self,
        id: EndpointId,
        addr: &EndpointAddr,
        ann: &PeerAnnouncement,
        bridge_id: EndpointId,
    ) {
        self.apply_transitive_peer(id, addr, ann, bridge_id, false)
            .await;
    }

    /// Update a peer learned transitively through gossip (not directly connected).
    /// Updates assigned/hosted state so models_being_served() includes their models.
    /// Refreshes `last_mentioned` (not `last_seen`) so the peer survives pruning
    /// and gossip propagation as long as a bridge peer keeps mentioning it, but
    /// PeerDown silencing uses only `last_seen` (direct proof-of-life).
    /// Does NOT trigger peer_change events for new transitive peers
    /// (avoids re-election storms at scale).
    async fn apply_transitive_peer(
        &self,
        id: EndpointId,
        addr: &EndpointAddr,
        ann: &PeerAnnouncement,
        bridge_id: EndpointId,
        discover_peers: bool,
    ) {
        // Snapshot direct provenance before filters inspect relayed data; the
        // removal helper rechecks it under lock before deleting anything.
        let has_fresh_direct_admission = self.state.lock().await.has_fresh_direct_admission(&id);
        // Refuse transitive ingest from peers below the supported version
        // floor. Keeps the local table free of pre-floor gossip filler;
        // /api/status, the UI, and routing all stop seeing them.
        let version_filtered = !version_allowed_for_rebroadcast(ann.version.as_deref());
        // Refuse transitive ingest of idle clients — clients that aren't
        // asking for any model, aren't serving anything, and aren't hosting
        // anything. They contribute nothing the mesh can use:
        //   - not routable to (no model to serve)
        //   - not findable (clients-don't-dial-clients by design)
        //   - no demand signal (empty requested_models)
        //   - not relaying for us (no connection — purely transitive)
        // The moment any of those become non-empty, this filter stops firing
        // and the peer is admitted normally. Direct connections (`add_peer`)
        // are never affected — a client that actually contacts us still
        // gets in.
        let filtered = version_filtered || peer_is_idle_transitive_client(ann);
        if filtered {
            if !has_fresh_direct_admission {
                self.reject_transitive_peer(id).await;
            }
            return;
        }
        let owner_summary = self
            .peer_owner_summary(id, ann.owner_attestation.as_ref())
            .await;
        if !policy_accepts_peer(self.trust_policy, &owner_summary) {
            if !has_fresh_direct_admission && self.reject_transitive_peer(id).await {
                self.capture_peer_rejected(
                    id,
                    addr,
                    ann,
                    &owner_summary,
                    "transitive",
                    Some(bridge_id),
                );
            }
            return;
        }
        let my_role = self.role.lock().await.clone();
        let update = {
            // Commit the queue update with the accepted announcement, before
            // a plugin notification can let a later announcement overtake it.
            let mut state = self.state.lock().await;
            let mut pending = self.peer_discovery.lock().await;
            let update = state.apply_accepted_transitive_peer(
                self.endpoint.id(),
                id,
                addr,
                ann,
                TransitiveMention {
                    bridge_id,
                    owner_summary,
                    now_unix_ms: crate::mesh::current_time_unix_ms(),
                },
            );
            if !matches!(update, TransitivePeerUpdate::Ignored)
                && let Some(peer) = state.peers.get(&id)
            {
                if self.should_skip_discovered_peer(&my_role, id, &peer.role) {
                    pending.withdraw(id);
                } else {
                    pending.upsert(
                        addr,
                        discover_peers && !state.connections.contains_key(&id),
                        None,
                    );
                }
            }
            update
        };
        match update {
            TransitivePeerUpdate::Ignored => {}
            TransitivePeerUpdate::Added(peer) => {
                self.capture_peer_observation(
                    "peer_transitive_add",
                    &peer,
                    "transitive",
                    Some(bridge_id),
                );
                self.emit_plugin_mesh_event(
                    crate::plugin::proto::mesh_event::Kind::PeerUp,
                    Some(&peer),
                    String::new(),
                )
                .await;
            }
            TransitivePeerUpdate::Updated {
                peer,
                changed,
                admitted_count,
            } => {
                let event = if admitted_count.is_some() {
                    "peer_transitive_update"
                } else {
                    "peer_transitive_seen"
                };
                self.capture_peer_observation(event, &peer, "transitive", Some(bridge_id));
                if let Some(count) = admitted_count {
                    let _ = self.peer_change_tx.send(count);
                }
                if changed {
                    self.emit_plugin_mesh_event(
                        crate::plugin::proto::mesh_event::Kind::PeerUpdated,
                        Some(&peer),
                        String::new(),
                    )
                    .await;
                }
            }
        }
    }

    /// Reject a transitive peer unless fresh direct proof already owns its record.
    /// Returns false when direct proof protects an existing peer.
    async fn reject_transitive_peer(&self, id: EndpointId) -> bool {
        let mut state = self.state.lock().await;
        if state.has_fresh_direct_admission(&id) {
            return false;
        }
        self.peer_discovery.lock().await.withdraw(id);
        self.unlist_refused_peer(&mut state, id);
        true
    }

    pub(super) async fn collect_announcements(&self) -> Vec<PeerAnnouncement> {
        let stale_cutoff =
            std::time::Instant::now() - std::time::Duration::from_secs(PEER_STALE_SECS);
        let local = self.snapshot_local_announcement_data().await;
        let RebroadcastAnnouncements {
            mut announcements,
            filtered_old_version,
        } = self.collect_rebroadcast_announcements(stale_cutoff).await;
        if filtered_old_version > 0 {
            tracing::debug!(
                filtered = filtered_old_version,
                "gossip: omitting {} peer(s) below v{}.{}.0 from outbound rebroadcast",
                filtered_old_version,
                MIN_REBROADCAST_VERSION_MAJOR,
                MIN_REBROADCAST_VERSION_MINOR,
            );
        }
        announcements.push(self.build_local_announcement(local));
        announcements
    }
}

#[cfg(test)]
mod tests {
    // The announcement builders moved to `super::super::announcements`; the
    // tests here still construct the types they take.
    use crate::mesh::{ModelDemand, NodeRole};

    include!("tests/gossip.rs");
}
