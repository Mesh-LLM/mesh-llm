//! Peer table transitions; the host publishes their resulting observations and events.

use crate::announcements::{
    apply_transitive_ann, peer_meaningfully_changed, update_existing_direct_peer,
};
use crate::peer_state::{
    DEAD_PEER_TTL, DEPARTED_PEER_TRANSITIVE_BLOCK_TTL, PEER_DOWN_REPORTER_COOLDOWN_SECS,
    PEER_STALE_SECS, PeerAnnouncement, PeerInfo,
};
use crate::state::MembershipState;
use iroh::{EndpointAddr, EndpointId};
use mesh_llm_identity::{OwnershipSummary, SignedNodeOwnership};
use std::time::{Duration, Instant};

pub struct DirectPeerUpdate {
    pub peer: PeerInfo,
    pub changed: bool,
    pub publish_count: bool,
    pub admitted_count: usize,
}

/// Who relayed a transitive announcement, the owner it vouches for, and when
/// it arrived.
pub struct TransitiveMention {
    pub bridge_id: EndpointId,
    pub owner_summary: OwnershipSummary,
    pub now_unix_ms: u64,
}

pub enum TransitivePeerUpdate {
    Ignored,
    Added(PeerInfo),
    Updated {
        peer: PeerInfo,
        changed: bool,
        admitted_count: Option<usize>,
    },
}

/// Whether a bridge may rewrite what this node already learned directly.
///
/// A bridge speaks for itself; it does not speak for a peer that has already
/// spoken for itself. `insert_new_direct_peer` and `update_existing_direct_peer`
/// mark an endpoint admitted, and while that direct proof-of-life is still
/// fresh the peer's own announcements are the only authority for its routing
/// state. Relaying a different description under a live admission lets any
/// admitted gossip peer republish someone else's models, role, capacity,
/// policy and payment offers, and routing then consumes them under the
/// victim's still-live admission (issue #2213). Once direct proof-of-life
/// goes stale the bridge is the only remaining source, so it regains
/// authority and a peer that really did move keeps converging.
fn bridge_may_rewrite_peer_record(peer: &PeerInfo) -> bool {
    !peer.is_admitted() || peer.last_seen.elapsed() >= Duration::from_secs(PEER_STALE_SECS)
}

/// Whether a peer issues inference receipts is the peer's own word. A
/// bridge that says so for another peer would make this node send that peer
/// turns that require receipts, and count the receipts it does not send as
/// strikes against it. So a relayed descriptor never says it; the peer's
/// own announcement does once it arrives.
fn forget_relayed_receipts(peer: &mut PeerInfo) {
    for descriptor in &mut peer.served_model_descriptors {
        descriptor.receipts = false;
    }
}

impl MembershipState {
    pub fn admitted_peer_count(&self) -> usize {
        self.peers
            .values()
            .filter(|peer| peer.is_admitted())
            .count()
    }

    /// Whether `id` still has fresh proof of direct admission.
    pub fn has_fresh_direct_admission(&self, id: &EndpointId) -> bool {
        self.peers
            .get(id)
            .is_some_and(|peer| !bridge_may_rewrite_peer_record(peer))
    }

    /// Stop holding (and so relaying) any signed record for `id`.
    pub fn forget_signed_records(&mut self, id: &EndpointId) {
        // A failed heartbeat can unlist the peer and keep its connection.
        // Older replies on that connection still have to lose.
        if let Some(snapshot) = self.direct_snapshots.get(id)
            && !snapshot.is_installed(self.connections.get(id))
        {
            self.direct_snapshots.remove(id);
        }
        self.node_records.remove(id);
        self.cache_affinity_records.remove(id);
    }

    fn unlist(&mut self, id: EndpointId) -> Option<PeerInfo> {
        let peer = self.peers.remove(&id)?;
        if let Some(certificate) = &peer.owner_attestation {
            self.departed_certificates
                .insert(id, (Instant::now(), certificate.clone()));
        }
        Some(peer)
    }

    /// The certificate `id` is listed with, or had when it left.
    pub fn latest_certificate(&self, id: &EndpointId) -> Option<&SignedNodeOwnership> {
        match self.peers.get(id) {
            Some(peer) => peer.owner_attestation.as_ref(),
            None => Some(&self.departed_certificates.get(id)?.1),
        }
    }

    /// Remove only the announcement, retaining connection and rejection state.
    pub fn remove_disallowed_peer(&mut self, id: EndpointId) -> Option<usize> {
        self.forget_signed_records(&id);
        self.unlist(id)?;
        Some(self.admitted_peer_count())
    }

    pub fn upsert_existing_direct_peer(
        &mut self,
        id: EndpointId,
        addr: EndpointAddr,
        ann: &PeerAnnouncement,
        owner_summary: OwnershipSummary,
        now: Instant,
    ) -> Option<DirectPeerUpdate> {
        self.policy_rejected_peers.remove(&id);
        let existing = self.peers.get_mut(&id)?;
        let newly_admitted = !existing.admitted;
        let renewed = existing.owner_attestation != ann.owner_attestation;
        let (peer, changed, role_changed, serving_changed) =
            update_existing_direct_peer(existing, addr, ann, owner_summary, now);
        Some(DirectPeerUpdate {
            peer,
            changed,
            publish_count: newly_admitted || renewed || role_changed || serving_changed,
            admitted_count: self.admitted_peer_count(),
        })
    }

    pub fn insert_new_direct_peer(
        &mut self,
        id: EndpointId,
        addr: EndpointAddr,
        ann: &PeerAnnouncement,
        owner_summary: OwnershipSummary,
    ) -> (PeerInfo, usize) {
        self.policy_rejected_peers.remove(&id);
        let mut peer = PeerInfo::from_announcement(id, addr, ann, owner_summary);
        peer.admitted = true;
        self.peers.insert(id, peer.clone());
        (peer, self.admitted_peer_count())
    }

    /// Apply a transitive announcement after version, idle-client and ownership checks.
    /// A bridge refreshes mention age, never direct proof-of-life or admission,
    /// and never rewrites a record that fresh direct proof-of-life still backs.
    pub fn apply_accepted_transitive_peer(
        &mut self,
        local_id: EndpointId,
        id: EndpointId,
        addr: &EndpointAddr,
        ann: &PeerAnnouncement,
        mention: TransitiveMention,
    ) -> TransitivePeerUpdate {
        let TransitiveMention {
            bridge_id,
            owner_summary,
            now_unix_ms,
        } = mention;
        if id == local_id
            || self
                .dead_peers
                .get(&id)
                .is_some_and(|t| t.elapsed() < DEAD_PEER_TTL)
            || self
                .departed_peers
                .get(&id)
                .is_some_and(|t| t.elapsed() < DEPARTED_PEER_TRANSITIVE_BLOCK_TTL)
        {
            return TransitivePeerUpdate::Ignored;
        }
        if let Some(existing) = self.peers.get_mut(&id) {
            let old_peer = existing.clone();
            let serving_changed = if bridge_may_rewrite_peer_record(existing) {
                existing.owner_summary = owner_summary;
                let serving_changed =
                    apply_transitive_ann(existing, addr, ann, bridge_id, now_unix_ms);
                forget_relayed_receipts(existing);
                serving_changed
            } else {
                // Direct state wins. A relay of a live direct peer buys only
                // the mention-age refresh below.
                false
            };
            existing.last_mentioned = Instant::now();
            let peer = existing.clone();
            let changed = peer_meaningfully_changed(&old_peer, &peer);
            TransitivePeerUpdate::Updated {
                peer,
                changed,
                admitted_count: serving_changed.then(|| self.admitted_peer_count()),
            }
        } else {
            let mut peer = PeerInfo::from_announcement(id, addr.clone(), ann, owner_summary);
            // Capability provenance must be direct: a bridge cannot grant eligibility.
            peer.local_gguf_content_id_supported = false;
            peer.decode_batch_policy_supported = false;
            peer.plugin_origin_signature_supported = false;
            peer.private_routing_supported = false;
            peer.persistent_lane_marker_supported = false;
            forget_relayed_receipts(&mut peer);
            peer.stage_protocol_generation_supported = false;
            // A peer's requested models and model interests are for its
            // direct peers to see.
            peer.requested_models.clear();
            peer.explicit_model_interests.clear();
            peer.admitted = false;
            peer.last_seen = Instant::now() - Duration::from_secs(PEER_STALE_SECS * 2);
            self.peers.insert(id, peer.clone());
            TransitivePeerUpdate::Added(peer)
        }
    }
}

pub struct RemovedPeer {
    pub peer: PeerInfo,
    pub had_connection: bool,
    pub admitted_count: usize,
    pub remaining_count: usize,
}

impl MembershipState {
    /// Clear admission rejection history even when the peer was already removed.
    /// Connections and dead-peer quarantine have independent recovery lifetimes.
    pub fn remove_peer(&mut self, id: EndpointId) -> Option<RemovedPeer> {
        self.policy_rejected_peers.remove(&id);
        let had_connection = self.connections.contains_key(&id);
        self.requirement_rejected_peers.remove(&id);
        self.forget_signed_records(&id);
        let peer = self.unlist(id)?;
        Some(RemovedPeer {
            peer,
            had_connection,
            admitted_count: self.admitted_peer_count(),
            remaining_count: self.peers.len(),
        })
    }

    /// Forget every failed redial, unless a connection is live. Call this when
    /// a connection comes up, before tracking it.
    ///
    /// The first connection back means this node was most likely offline
    /// itself, so its redials failed for that reason. That first peer lists the
    /// rest of the mesh, which this node would otherwise ignore until
    /// `DEAD_PEER_TTL` runs out. `departed_peers` stays, so gossip does not
    /// bring back a peer whose departure was confirmed.
    pub fn forget_dead_peers_if_offline(&mut self) {
        let online = self
            .connections
            .values()
            .any(|conn| conn.close_reason().is_none());
        if !online {
            self.dead_peers.clear();
        }
    }

    pub fn stale_peers(&self, cutoff: Instant) -> Vec<EndpointId> {
        self.peers
            .iter()
            .filter(|(_, peer)| peer.last_seen < cutoff && peer.last_mentioned < cutoff)
            .map(|(id, _)| *id)
            .collect()
    }

    /// Expire quarantine and reporter/direct-path cooldowns without touching peers.
    pub fn retain_live_heartbeat_state(
        &mut self,
        direct_path_cooldown: Duration,
    ) -> Vec<EndpointId> {
        let expired: Vec<_> = self
            .dead_peers
            .iter()
            .filter_map(|(id, ts)| (ts.elapsed() >= DEAD_PEER_TTL).then_some(*id))
            .collect();
        self.dead_peers.retain(|_, ts| ts.elapsed() < DEAD_PEER_TTL);
        self.departed_peers
            .retain(|_, ts| ts.elapsed() < DEPARTED_PEER_TRANSITIVE_BLOCK_TTL);
        // Every open connection has long picked the certificate up by then.
        self.departed_certificates
            .retain(|_, (left, _)| left.elapsed() < DEAD_PEER_TTL);
        self.peer_down_rejections
            .retain(|_, ts| ts.elapsed().as_secs() < PEER_DOWN_REPORTER_COOLDOWN_SECS);
        self.direct_path_request_last_at
            .retain(|_, ts| ts.elapsed() < direct_path_cooldown);
        let peers = &self.peers;
        self.retired_connections
            .retain(|_, conn| conn.upgrade().is_some());
        // Resolution precedes the first listing. Keep the sequence and the
        // records it protects while that connection is still installed.
        self.direct_snapshots.retain(|id, snapshot| {
            peers.contains_key(id) || snapshot.is_installed(self.connections.get(id))
        });
        let keep =
            |id: &EndpointId| peers.contains_key(id) || self.direct_snapshots.contains_key(id);
        self.node_records.retain(keep);
        self.cache_affinity_records.retain(keep);
        expired
    }
}

#[cfg(test)]
mod tests;
