use super::*;

pub(crate) use mesh_llm_membership::peer_state::{
    ClaimedLogHead, DEAD_PEER_TTL, PEER_DOWN_REPORTER_COOLDOWN_SECS, PEER_STALE_SECS,
    model_identity_score, policy_accepts_peer,
};
pub use mesh_llm_membership::peer_state::{
    DirectLatencyObservation, DisplayLatency, DisplayLatencySource, MeshCatalogEntry,
    PeerAnnouncement, PeerInfo, PropagatedLatencyObservation,
};

/// A fresh heartbeat does not establish the age of a cached benchmark.
pub(crate) fn current_gpu_bandwidth(peer: &PeerInfo) -> Option<&str> {
    let rates = peer.gpu_mem_bandwidth_gbps.as_ref()?;
    crate::system::benchmark::measurement_is_current(
        rates.measured_at_unix_secs?,
        current_time_unix_ms() / 1_000,
    )
    .then_some(rates.csv.as_str())
}

/// Inside a private request, keep only the peers its scope admits.
fn retain_private_scoped(peers: &mut Vec<PeerInfo>) {
    if let Some(scope) = super::private_scope::current_private_scope() {
        peers.retain(|peer| scope.admits_peer(peer));
    }
}

pub(crate) fn peer_info_to_mesh_peer(peer: &PeerInfo) -> crate::plugin::proto::MeshPeer {
    crate::plugin::proto::MeshPeer {
        peer_id: endpoint_id_hex(peer.id),
        version: peer.version.clone().unwrap_or_default(),
        capabilities: Vec::new(),
        role: node_role_label(&peer.role),
        vram_bytes: peer.vram_bytes,
        models: peer.models.clone(),
        serving_models: peer.serving_models.clone(),
        available_models: Vec::new(),
        requested_models: peer.requested_models.clone(),
        rtt_ms: peer.current_direct_rtt_ms(),
        model_source: peer.model_source.clone().unwrap_or_default(),
        hosted_models: peer.hosted_models.clone(),
        hosted_models_known: Some(peer.hosted_models_known),
    }
}

pub(crate) fn load_or_refresh_owner_attestation(
    owner_keypair: &crate::crypto::OwnerKeypair,
    endpoint_id: EndpointId,
    node_label: Option<String>,
    hostname_hint: Option<String>,
) -> Result<SignedNodeOwnership> {
    // Always sign a fresh attestation on startup when the owner key is available.
    // This ensures that key rotation is always reflected immediately and no stale
    // certificate can persist across restarts.
    let path = mesh_llm_membership::node_ownership_path()?;
    let ownership = sign_node_ownership(
        owner_keypair,
        endpoint_id.as_bytes(),
        current_time_unix_ms() + DEFAULT_NODE_CERT_LIFETIME_SECS * 1000,
        node_label,
        hostname_hint,
    )?;
    save_node_ownership(&path, &ownership)?;
    Ok(ownership)
}

/// A fresh attestation for the node `current` covers, signed once `current`
/// enters its renewal window, with the same label and hostname hint. Peers
/// check the expiry on every gossip exchange, so a node that outlives its
/// certificate is dropped by those enforcing an owner policy.
pub(crate) fn renewed_owner_attestation(
    owner_keypair: &crate::crypto::OwnerKeypair,
    endpoint_id: EndpointId,
    current: &SignedNodeOwnership,
    now_unix_ms: u64,
) -> Result<Option<SignedNodeOwnership>> {
    if !certificate_needs_renewal(current, DEFAULT_NODE_CERT_RENEW_WINDOW_SECS, now_unix_ms) {
        return Ok(None);
    }
    let renewed = sign_node_ownership(
        owner_keypair,
        endpoint_id.as_bytes(),
        now_unix_ms + DEFAULT_NODE_CERT_LIFETIME_SECS * 1000,
        current.claim.node_label.clone(),
        current.claim.hostname_hint.clone(),
    )?;
    Ok(Some(renewed))
}

pub(crate) fn model_descriptor_score(descriptor: &ServedModelDescriptor) -> u8 {
    let identity = &descriptor.identity;
    let capability_bonus = u8::from(descriptor.capabilities.multimodal)
        + u8::from(descriptor.capabilities.audio != crate::models::CapabilityLevel::None)
        + u8::from(descriptor.capabilities.vision != crate::models::CapabilityLevel::None)
        + u8::from(descriptor.capabilities.reasoning != crate::models::CapabilityLevel::None)
        + u8::from(descriptor.capabilities.tool_use != crate::models::CapabilityLevel::None);
    let metadata_bonus = u8::from(descriptor.metadata.is_some());
    model_identity_score(identity) + capability_bonus + metadata_bonus
}

pub(crate) fn upsert_mesh_catalog_descriptor(
    descriptors: &mut HashMap<String, ServedModelDescriptor>,
    descriptor: ServedModelDescriptor,
) {
    if descriptor.identity.model_name.is_empty() {
        return;
    }
    let mut keys = vec![descriptor.identity.model_name.clone()];
    if let Some(public_id) = public_model_id_from_identity(&descriptor.identity) {
        keys.push(public_id);
    }
    keys.sort();
    keys.dedup();
    for key in keys {
        match descriptors.get(&key) {
            Some(existing)
                if model_descriptor_score(existing) >= model_descriptor_score(&descriptor) => {}
            _ => {
                descriptors.insert(key, descriptor.clone());
            }
        }
    }
}

/// Role a node plays in the mesh (moved to `mesh-llm-membership`).
pub use mesh_llm_membership::NodeRole;

#[derive(Debug)]
pub struct OwnerRuntimeConfig {
    pub keypair: Option<crate::crypto::OwnerKeypair>,
    pub control_bind: Option<std::net::SocketAddr>,
    pub control_advertise_addr: Option<std::net::SocketAddr>,
    pub node_label: Option<String>,
    pub trust_store: TrustStore,
    /// The file `trust_store` was loaded from, read again while the node runs.
    pub trust_store_source: Option<super::TrustStoreSource>,
    pub trust_policy: TrustPolicy,
    pub activity: mesh_llm_config::RuntimeActivityConfig,
    pub drain_timeout_secs: u64,
    pub drain_timeout_max_secs: u64,
    pub public_mesh: bool,
    /// `runtime.peer_model_downloads`, off when `--no-peer-model-downloads` is set.
    pub peer_model_downloads: bool,
}

impl OwnerRuntimeConfig {
    /// Peers may fetch on a node started without runtime config.
    pub(crate) fn peer_stage_source_fetch(
        config: Option<&Self>,
    ) -> crate::inference::skippy::StageSourceFetch {
        crate::inference::skippy::StageSourceFetch::for_peers(
            config.is_none_or(|config| config.peer_model_downloads),
        )
    }
}

pub(crate) struct ControlListenerLifecycle {
    pub(crate) endpoint: Endpoint,
    pub(crate) token: String,
    pub(crate) shutdown_requested: Arc<std::sync::atomic::AtomicBool>,
    pub(crate) shutdown: Arc<tokio::sync::Notify>,
    pub(crate) task: tokio::task::JoinHandle<()>,
}

/// Host-owned serving-routing projections over the neutral membership
/// `PeerInfo`.
///
/// Resolving a peer's advertised raw model ids to the mesh's public model ids
/// needs `skippy_model_ref` and the host model catalog, so these stay in the
/// host as free functions over `&PeerInfo` instead of methods on the
/// membership type.
pub(crate) fn routable_models(peer: &PeerInfo) -> Vec<String> {
    let raw = if peer.hosted_models_known {
        &peer.hosted_models
    } else {
        &peer.serving_models
    };
    let mut models = raw
        .iter()
        .map(|model| public_model_id_for_routable_model(peer, model))
        .collect::<Vec<_>>();
    models.sort();
    models.dedup();
    models
}

pub(crate) fn routes_model(peer: &PeerInfo, model: &str) -> bool {
    let raw = if peer.hosted_models_known {
        &peer.hosted_models
    } else {
        &peer.serving_models
    };
    raw.iter().any(|candidate| {
        candidate == model || public_model_id_for_routable_model(peer, candidate) == model
    })
}

pub(crate) fn http_routable_models(peer: &PeerInfo) -> Vec<String> {
    if peer.accepts_http_inference() {
        routable_models(peer)
    } else {
        Vec::new()
    }
}

pub(crate) fn routes_http_model(peer: &PeerInfo, model: &str) -> bool {
    peer.accepts_http_inference() && routes_model(peer, model)
}

pub(crate) fn public_model_id_for_routable_model(peer: &PeerInfo, model: &str) -> String {
    peer.served_model_descriptors
        .iter()
        .find(|descriptor| descriptor.identity.model_name == model)
        .and_then(|descriptor| public_model_id_from_identity(&descriptor.identity))
        .unwrap_or_else(|| canonical_demand_model_ref(model))
}

pub(crate) fn advertised_context_length(peer: &PeerInfo, model: &str) -> Option<u32> {
    advertised_context_length_for_runtime_model(peer, model).or_else(|| {
        peer.served_model_descriptors
            .iter()
            .filter(|descriptor| {
                let runtime_name = descriptor.identity.model_name.as_str();
                runtime_name != model
                    && public_model_id_for_routable_model(peer, runtime_name) == model
            })
            .find_map(|descriptor| {
                advertised_context_length_for_runtime_model(peer, &descriptor.identity.model_name)
            })
    })
}

fn advertised_context_length_for_runtime_model(peer: &PeerInfo, model: &str) -> Option<u32> {
    peer.served_model_runtime
        .iter()
        .find(|runtime| runtime.model_name == model)
        .and_then(ModelRuntimeDescriptor::advertised_context_length)
}

/// Returns `true` if the given peer has completed gossip validation and is
/// a full mesh member. Inbound unadmitted peers may be in `state.connections`
/// before `state.peers` — they are quarantined until gossip succeeds.
#[cfg(test)]
pub(crate) fn is_peer_admitted(peers: &HashMap<EndpointId, PeerInfo>, id: &EndpointId) -> bool {
    peers.get(id).is_some_and(PeerInfo::is_admitted)
}

/// The single definition of "we have evidence this peer is actually
/// reachable right now" (issue #1756).
///
/// Announcement content is *not* evidence of reachability: a bridge peer can
/// keep rebroadcasting a departed peer's last-known model list long after the
/// peer is gone, so a peer whose only "proof" is its own announcement can look
/// indefinitely healthy. We therefore require at least one observation that can
/// only come from a real exchange: a live connection, a measured RTT, or a
/// direct-latency observation.
///
/// Without a live connection the only acceptable evidence is a latency
/// observation recent enough to still mean something. The stored
/// [`PeerInfo::rtt_ms`] is deliberately *not* used on its own: it is the best
/// RTT ever seen and is never aged or cleared, so a peer that vanished while
/// holding a good sample would otherwise stay `serving` and routing-eligible
/// until the stale sweep finally removed it (observed on a real 2-node mesh:
/// a departed peer kept reporting `serving` for minutes). Ageing on
/// `display_rtt.observed_at` closes that window — the same staleness bound the
/// heartbeat sweep uses.
///
/// Requiring an observation rather than mere presence is also what keeps
/// genuinely live peers eligible. [`update_peer_rtt`] refreshes
/// `display_rtt.observed_at` on *every* non-zero sample, including the branch
/// that keeps an older, better `rtt_ms`, so a peer still exchanging traffic
/// always has a fresh observation; and it refuses to record a zero-millisecond
/// sample, so relay- or loopback-only peers legitimately have no `rtt_ms` at
/// all. A live connection remains sufficient on its own, because a reconnect
/// in progress or a tunnel teardown can briefly drop the connection entry while
/// the peer is still the right target.
///
/// This is deliberately one function so the two consumers cannot drift: the
/// routing eligibility gate below, and `derive_peer_state` in
/// `runtime_data::collector` (mirrored under `#[cfg(test)]` in `api`), which
/// decides whether a peer is reported as `serving`.
pub fn peer_has_observed_liveness(peer: &PeerInfo, has_connection: bool) -> bool {
    has_connection
        || peer.display_rtt.as_ref().is_some_and(|observation| {
            observation.observed_at.elapsed() < std::time::Duration::from_secs(PEER_STALE_SECS)
        })
}

/// Returns `true` if `peer` is eligible to receive routed requests: admitted
/// through gossip AND showing signs of life per [`peer_has_observed_liveness`].
///
/// Issue #1756: a peer re-learned only through stale transitive gossip must
/// not be routed to. This is the single definition consulted by
/// `hosts_for_model`, `any_host`, and `routing_table`; it intentionally does
/// not touch the pure announcement-formatting helpers on `PeerInfo`
/// (`routable_models`, `routes_model`, `http_routable_models`,
/// `routes_http_model`), which are also used to describe what a peer once
/// advertised.
pub(crate) fn is_routing_eligible(peer: &PeerInfo, state: &MembershipState) -> bool {
    peer.is_admitted() && state.peer_has_observed_liveness(peer)
}

/// Returns `true` if the given stream type is permitted before a peer has
/// been admitted through gossip, under the node's trust policy.
///
/// With a non-enforcing trust policy (`Off` or `PreferOwned`), three streams
/// bypass the quarantine gate:
/// - `STREAM_GOSSIP (0x01)`: the admission handshake itself.
/// - `STREAM_ROUTE_REQUEST (0x05)`: passive/client request-only path — caller
///   is NEVER promoted to `state.peers`.
/// - `STREAM_TUNNEL_HTTP (0x04)`: passive SDK inference path for callers that
///   have an invite token but should not need a local `/v1` HTTP listener.
///
/// When a trust policy enforces ownership (`RequireOwned` or `Allowlist`), only
/// `STREAM_GOSSIP` bypasses the gate. Otherwise a leaked invite token is a
/// bearer credential for inference: a caller rejected by the trust gate (e.g.
/// `UntrustedOwner` under `Allowlist`) could still route requests via the
/// passive paths without ever being admitted. If a node enforces who may join,
/// the same enforcement must cover who may consume. `PreferOwned` remains
/// advisory and therefore preserves the passive-client behavior of `Off`.
///
/// Every other stream — including raw tunnel (0x02) — always requires the
/// remote to have completed gossip first.
pub(crate) fn stream_allowed_before_admission(stream_type: u8, trust_policy: TrustPolicy) -> bool {
    if stream_type == STREAM_GOSSIP {
        return true;
    }
    if matches!(
        trust_policy,
        TrustPolicy::RequireOwned | TrustPolicy::Allowlist
    ) {
        return false;
    }
    stream_type == STREAM_ROUTE_REQUEST || stream_type == STREAM_TUNNEL_HTTP
}

pub(crate) fn ingest_tunnel_map(
    remote: EndpointId,
    frame: &crate::proto::node::TunnelMap,
    remote_tunnel_maps: &mut HashMap<EndpointId, HashMap<EndpointId, u16>>,
) -> Result<()> {
    if frame.owner_peer_id.as_slice() != remote.as_bytes() {
        anyhow::bail!(
            "TunnelMap owner_peer_id mismatch: frame claims owner {}, but connected peer is {}",
            hex::encode(&frame.owner_peer_id),
            remote.fmt_short()
        );
    }

    let mut tunnel_map: HashMap<EndpointId, u16> = HashMap::new();
    for entry in &frame.entries {
        if entry.target_peer_id.len() != 32 {
            anyhow::bail!(
                "TunnelMap entry has invalid target_peer_id length: {} (expected 32)",
                entry.target_peer_id.len()
            );
        }
        if entry.tunnel_port > u16::MAX as u32 {
            anyhow::bail!(
                "TunnelMap entry has out-of-range tunnel_port: {} (max {})",
                entry.tunnel_port,
                u16::MAX
            );
        }
        let arr: [u8; 32] = entry.target_peer_id.as_slice().try_into().unwrap();
        let eid = EndpointId::from(
            iroh::PublicKey::from_bytes(&arr)
                .map_err(|e| anyhow::anyhow!("Invalid target_peer_id bytes: {e}"))?,
        );
        tunnel_map.insert(eid, entry.tunnel_port as u16);
    }

    remote_tunnel_maps.insert(remote, tunnel_map);
    Ok(())
}

/// Validates the sender-identity rule for a validated `PeerLeaving` frame.
/// Returns `Ok(leaving_id)` if `frame.peer_id == remote` (sender is announcing its own departure).
/// Returns `Err(ForgedSender)` if `frame.peer_id != remote` — no peer should be removed.
pub(crate) fn resolve_peer_leaving(
    remote: EndpointId,
    frame: &crate::proto::node::PeerLeaving,
) -> Result<EndpointId, ControlFrameError> {
    if frame.peer_id.as_slice() != remote.as_bytes() {
        return Err(ControlFrameError::ForgedSender);
    }
    let arr: [u8; 32] =
        frame
            .peer_id
            .as_slice()
            .try_into()
            .map_err(|_| ControlFrameError::InvalidEndpointId {
                got: frame.peer_id.len(),
            })?;
    let pk =
        iroh::PublicKey::from_bytes(&arr).map_err(|_| ControlFrameError::InvalidEndpointId {
            got: frame.peer_id.len(),
        })?;
    Ok(EndpointId::from(pk))
}
/// Hosts that can serve one model right now, as seen from this node.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelPlacements {
    /// This node serves the model and is accepting work.
    pub local: bool,
    /// Routable, unpaused, unblocked peers that advertise the model.
    pub remote: Vec<EndpointId>,
}

impl ModelPlacements {
    /// Number of hosts, never below one so a model without a visible placement
    /// (fresh gossip, local target table not yet caught up) still gets a draw.
    pub fn count(&self) -> usize {
        (usize::from(self.local) + self.remote.len()).max(1)
    }
}

impl Node {
    pub async fn mesh_catalog(&self) -> Vec<String> {
        // Snapshot each lock independently to avoid holding multiple locks.
        let my_available = self.available_models.lock().await.clone();
        let my_requested = self.requested_models.lock().await.clone();
        let my_serving_models = self.serving_models.lock().await.clone();
        let peer_data: Vec<_> = {
            let state = self.state.lock().await;
            state
                .peers
                .values()
                .map(|p| {
                    (
                        p.available_models.clone(),
                        p.requested_models.clone(),
                        p.serving_models.clone(),
                    )
                })
                .collect()
        };
        let mut all = std::collections::HashSet::new();
        for m in &my_available {
            all.insert(m.clone());
        }
        for m in &my_requested {
            all.insert(m.clone());
        }
        for m in &my_serving_models {
            all.insert(m.clone());
        }
        for (avail, req, serving_models) in &peer_data {
            for m in avail {
                all.insert(m.clone());
            }
            for m in req {
                all.insert(m.clone());
            }
            for m in serving_models {
                all.insert(m.clone());
            }
        }
        let mut result: Vec<String> = all.into_iter().collect();
        result.sort();
        result
    }

    pub async fn mesh_catalog_entries(&self) -> Vec<MeshCatalogEntry> {
        let names = self.mesh_catalog().await;
        let my_available = self.available_models.lock().await.clone();
        let my_served_descriptors = self.served_model_descriptors.lock().await.clone();
        let peer_descriptors: Vec<_> = {
            let state = self.state.lock().await;
            state
                .peers
                .values()
                .map(|p| p.served_model_descriptors.clone())
                .collect()
        };

        let mut by_name: HashMap<String, ServedModelDescriptor> = HashMap::new();
        for descriptor in infer_available_model_descriptors(&my_available)
            .into_iter()
            .chain(my_served_descriptors)
        {
            upsert_mesh_catalog_descriptor(&mut by_name, descriptor);
        }
        for served in peer_descriptors {
            for descriptor in served {
                upsert_mesh_catalog_descriptor(&mut by_name, descriptor);
            }
        }

        names
            .into_iter()
            .map(|model_name| MeshCatalogEntry {
                descriptor: by_name.get(&model_name).cloned(),
                model_name,
            })
            .collect()
    }

    /// Get all models currently reachable via the mesh HTTP/API ingress.
    ///
    /// This is intentionally stricter than "loaded in VRAM somewhere": split
    /// workers may contribute compute for a model but cannot accept chat
    /// requests directly.
    pub async fn models_being_served(&self) -> Vec<String> {
        let my_hosted_models = self.hosted_models.lock().await.clone();
        let mut peer_data: Vec<_> = {
            let state = self.state.lock().await;
            state.peers.values().cloned().collect()
        };
        self.filter_current_peer_evidence(&mut peer_data).await;
        retain_private_scoped(&mut peer_data);
        self.filter_model_requirements(&mut peer_data).await;
        let mut served = std::collections::HashSet::new();
        for s in &my_hosted_models {
            served.insert(s.clone());
        }
        for peer in &peer_data {
            for m in http_routable_models(peer) {
                served.insert(m.clone());
            }
        }
        let mut result: Vec<String> = served.into_iter().collect();
        result.sort();
        result
    }

    /// Where each of `models` can be served right now: this node (when it is a
    /// serving host whose local admission is not paused or withdrawn) plus the
    /// routable, unpaused, unblocked peers that advertise the model. Automatic
    /// routing weights a model's share by the capacity of these placements, so
    /// a model on twenty hosts is drawn about twenty times as often as the
    /// same-speed model on one host, instead of each *name* getting an equal
    /// draw. Deprioritized peers stay placements: they still accept work.
    pub async fn placements_for_models(
        &self,
        models: &[String],
    ) -> std::collections::BTreeMap<String, ModelPlacements> {
        use crate::proto::node::InferenceAdmissionState;
        let local_serves = if matches!(*self.role.lock().await, NodeRole::Client) {
            Vec::new()
        } else {
            let advertisement = self
                .activity_policy_guard
                .advertisement_decision(self.public_mesh);
            if advertisement.withdraw_model_availability
                || matches!(
                    advertisement.admission_state,
                    Some(
                        InferenceAdmissionState::RemotePaused | InferenceAdmissionState::AllPaused
                    )
                )
            {
                Vec::new()
            } else {
                self.hosted_models.lock().await.clone()
            }
        };
        let peers = self.routable_peers().await;
        let state = self.state.lock().await;
        let serving: Vec<&PeerInfo> = peers
            .iter()
            .filter(|p| is_routing_eligible(p, &state))
            .filter(|p| {
                !matches!(
                    p.inference_admission_state,
                    Some(
                        InferenceAdmissionState::RemotePaused | InferenceAdmissionState::AllPaused
                    )
                )
            })
            .collect();
        let now_ms = crate::network::peer_blocks::now_ms();
        models
            .iter()
            .map(|model| {
                let mut remote: Vec<EndpointId> = serving
                    .iter()
                    .filter(|p| routes_http_model(p, model))
                    .map(|p| p.id)
                    .collect();
                self.peer_blocks.retain_unblocked(&mut remote, now_ms);
                let placements = ModelPlacements {
                    local: local_serves.iter().any(|m| m == model),
                    remote,
                };
                (model.clone(), placements)
            })
            .collect()
    }

    /// Most recent direct RTT to `peer`, when this node has measured one.
    pub async fn peer_rtt_ms(&self, peer: &EndpointId) -> Option<u32> {
        self.state
            .lock()
            .await
            .peers
            .get(peer)
            .and_then(|p| p.current_direct_rtt_ms())
    }

    /// Peers that accept inference only as spillover capacity.
    pub(crate) async fn deprioritized_peer_ids(&self) -> std::collections::HashSet<EndpointId> {
        use crate::proto::node::InferenceAdmissionState;
        self.state
            .lock()
            .await
            .peers
            .values()
            .filter(|peer| {
                peer.is_admitted()
                    && peer.inference_admission_state
                        == Some(InferenceAdmissionState::AcceptingDeprioritized)
            })
            .map(|peer| peer.id)
            .collect()
    }

    /// All host IDs serving a model, with a healthy hash-preferred host first.
    /// Paused peers are excluded; deprioritized peers remain spillover capacity.
    pub async fn hosts_for_model(&self, model: &str) -> Vec<EndpointId> {
        let peers = self.routable_peers().await;
        let state = self.state.lock().await;
        let mut hosts: Vec<(EndpointId, bool)> = peers
            .iter()
            .filter(|p| is_routing_eligible(p, &state))
            .filter(|p| routes_http_model(p, model))
            .filter_map(|p| {
                use crate::proto::node::InferenceAdmissionState;
                match p.inference_admission_state {
                    Some(
                        InferenceAdmissionState::RemotePaused | InferenceAdmissionState::AllPaused,
                    ) => None,
                    Some(InferenceAdmissionState::AcceptingDeprioritized) => Some((p.id, true)),
                    _ => Some((p.id, false)),
                }
            })
            .collect();
        hosts.sort_by_key(|(id, _)| *id);
        let mut healthy = Vec::new();
        let mut deprioritized = Vec::new();
        for (id, is_deprioritized) in hosts {
            if is_deprioritized {
                deprioritized.push(id);
            } else {
                healthy.push(id);
            }
        }
        // Rendezvous-order each health class independently. This keeps one
        // origin sticky to one replica for KV reuse, spreads different origins,
        // and when a replica becomes busy removes only that replica from the
        // healthy ordering instead of rotating every remaining peer.
        let origin = self.endpoint.id();
        let affinity_score = |peer: &EndpointId| {
            origin
                .as_bytes()
                .iter()
                .chain(peer.as_bytes())
                .fold(0xcbf29ce484222325u64, |hash, &byte| {
                    hash.wrapping_mul(0x100000001b3) ^ u64::from(byte)
                })
        };
        healthy.sort_by_key(|peer| std::cmp::Reverse(affinity_score(peer)));
        deprioritized.sort_by_key(|peer| std::cmp::Reverse(affinity_score(peer)));
        healthy.extend(deprioritized);
        // The operator's local blocks apply to every routing path that reads
        // this list; see `network::peer_blocks`.
        self.peer_blocks
            .retain_unblocked(&mut healthy, crate::network::peer_blocks::now_ms());
        healthy
    }

    /// Find ANY host in the mesh (fallback when no model match). Peers the
    /// operator blocked are never returned.
    pub async fn any_host(&self) -> Option<PeerInfo> {
        let peers = self.routable_peers().await;
        let state = self.state.lock().await;
        peers.into_iter().find(|peer| {
            is_routing_eligible(peer, &state) && !http_routable_models(peer).is_empty()
        })
    }

    /// Build the current routing table from this node's view of the mesh.
    pub async fn routing_table(&self) -> RoutingTable {
        let my_hosted_models = self.hosted_models.lock().await.clone();
        let my_role = self.role.lock().await.clone();
        let mut peer_data: Vec<_> = {
            let state = self.state.lock().await;
            state
                .peers
                .values()
                .filter(|peer| is_routing_eligible(peer, &state))
                .cloned()
                .collect()
        };
        self.filter_current_peer_evidence(&mut peer_data).await;
        self.filter_model_requirements(&mut peer_data).await;
        let mut hosts = Vec::new();

        // Include self if we're serving through the local API proxy
        if !matches!(my_role, NodeRole::Client) {
            for model in my_hosted_models {
                hosts.push(RouteEntry {
                    model,
                    node_id: format!("{}", self.endpoint.id().fmt_short()),
                    endpoint_id: self.endpoint.id(),
                    vram_gb: self.vram_bytes as f64 / 1e9,
                });
            }
        }

        // Include peers that are serving through their local API proxies
        for peer in &peer_data {
            for model in http_routable_models(peer) {
                hosts.push(RouteEntry {
                    model,
                    node_id: format!("{}", peer.id.fmt_short()),
                    endpoint_id: peer.id,
                    vram_gb: peer.vram_bytes as f64 / 1e9,
                });
            }
        }

        let mesh_id = self.mesh_id().await;
        RoutingTable { hosts, mesh_id }
    }

    /// Accelerator-resident capacity used for mesh stage placement.
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Local model-fit budget, including supported CPU offload memory.
    pub fn local_runtime_capacity_bytes(&self) -> u64 {
        self.local_runtime_capacity_bytes
    }

    pub async fn peers(&self) -> Vec<PeerInfo> {
        self.state
            .lock()
            .await
            .peers
            .values()
            .filter(|peer| peer.is_admitted())
            .cloned()
            .collect()
    }

    /// Admitted peers with accepted peer evidence, minus the ones the operator
    /// stopped routing to. Every path that picks a peer to send a request to
    /// reads this, not `peers()`.
    pub(crate) async fn routable_peers(&self) -> Vec<PeerInfo> {
        let now_ms = crate::network::peer_blocks::now_ms();
        let mut peers = self.peers().await;
        self.filter_current_peer_evidence(&mut peers).await;
        peers.retain(|peer| !self.peer_blocks.is_blocked(&peer.id, now_ms));
        retain_private_scoped(&mut peers);
        self.filter_model_requirements(&mut peers).await;
        peers
    }

    pub(crate) async fn connection_to_peer(&self, peer_id: EndpointId) -> Result<Connection> {
        let state = self.state.lock().await;
        match state.connections.get(&peer_id).cloned() {
            Some(conn) if state.peers.get(&peer_id).is_some_and(PeerInfo::is_admitted) => Ok(conn),
            Some(conn) => {
                drop(state);
                if let Err(error) = self
                    .complete_cached_connection_gossip_single_flight(peer_id, conn, false)
                    .await
                {
                    anyhow::bail!(
                        "Failed to complete gossip with {} before opening mesh stream: {error}",
                        peer_id.fmt_short()
                    );
                }
                let state = self.state.lock().await;
                state
                    .connections
                    .get(&peer_id)
                    .cloned()
                    .filter(|_| state.peers.get(&peer_id).is_some_and(PeerInfo::is_admitted))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "No admitted connection for {} after gossip",
                            peer_id.fmt_short()
                        )
                    })
            }
            None => {
                let addr = state.peers.get(&peer_id).map(|p| p.addr.clone());
                drop(state);
                let Some(addr) = addr else {
                    anyhow::bail!("No connection or address for {}", peer_id.fmt_short());
                };
                let owner = match self.reserve_pending_connection(peer_id).await {
                    PendingConnectionReservation::Owner(owner) => owner,
                    PendingConnectionReservation::Waiter(waiter) => {
                        self.await_pending_connection(waiter).await?;
                        let state = self.state.lock().await;
                        return state
                            .connections
                            .get(&peer_id)
                            .cloned()
                            .filter(|_| {
                                state.peers.get(&peer_id).is_some_and(PeerInfo::is_admitted)
                            })
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "No admitted connection for {} after pending handshake",
                                    peer_id.fmt_short()
                                )
                            });
                    }
                };
                let conn = match tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    connect_mesh(&self.endpoint, addr),
                )
                .await
                {
                    Ok(Ok(conn)) => conn,
                    Ok(Err(error)) => {
                        let error = anyhow::anyhow!(
                            "Failed to connect to {}: {error}",
                            peer_id.fmt_short()
                        );
                        self.finish_pending_connection(
                            owner,
                            PendingConnectionOutcome::Failed(error.to_string()),
                        )
                        .await;
                        return Err(error);
                    }
                    Err(_) => {
                        let error =
                            anyhow::anyhow!("Timeout connecting to {}", peer_id.fmt_short());
                        self.finish_pending_connection(
                            owner,
                            PendingConnectionOutcome::Failed(error.to_string()),
                        )
                        .await;
                        return Err(error);
                    }
                };
                let admitted = async {
                    self.initiate_gossip_inner(conn.clone(), peer_id, false)
                        .await?;
                    self.store_admitted_connection(peer_id, &conn).await
                };
                if let Err(error) = admitted.await {
                    conn.close(0u32.into(), b"on-demand-gossip-failed");
                    self.finish_pending_connection(
                        owner,
                        PendingConnectionOutcome::Failed(error.to_string()),
                    )
                    .await;
                    anyhow::bail!(
                        "Failed to complete gossip with {} before opening mesh stream: {error}",
                        peer_id.fmt_short()
                    );
                }
                let node_for_dispatch = self.clone();
                let conn_for_dispatch = conn.clone();
                tokio::spawn(async move {
                    node_for_dispatch
                        .dispatch_streams(conn_for_dispatch, peer_id)
                        .await;
                });
                self.finish_pending_connection(owner, PendingConnectionOutcome::Admitted)
                    .await;
                Ok(conn)
            }
        }
    }

    /// Fails when the peer lost its admission since it gossiped, for example
    /// because its owner was revoked.
    pub(super) async fn store_admitted_connection(
        &self,
        peer_id: EndpointId,
        conn: &Connection,
    ) -> Result<()> {
        let mut state = self.state.lock().await;
        anyhow::ensure!(
            state.peers.get(&peer_id).is_some_and(PeerInfo::is_admitted),
            "the peer is not admitted"
        );
        state.connections.insert(peer_id, conn.clone());
        state
            .redial_backoff
            .connected(peer_id, std::time::Instant::now());
        Ok(())
    }

    pub(crate) async fn split_stage_path_snapshot(
        &self,
        peer_id: EndpointId,
    ) -> SplitStagePathSnapshot {
        let fallback = self.peer_stage_path_fallback(peer_id).await;
        match self.stage_connection_to_peer(peer_id).await {
            Ok(conn) => {
                split_stage_path_snapshot_from_connection(&conn).with_peer_path_fallback(fallback)
            }
            Err(error) => {
                tracing::debug!(
                    peer = %peer_id.fmt_short(),
                    error = %error,
                    "split stage path probe could not open stage connection"
                );
                SplitStagePathSnapshot::unknown().with_peer_path_fallback(fallback)
            }
        }
    }

    pub(crate) async fn peer_stage_path_fallback(
        &self,
        peer_id: EndpointId,
    ) -> Option<SelectedPathObservation> {
        let state = self.state.lock().await;
        state
            .peers
            .get(&peer_id)
            .and_then(PeerInfo::split_stage_path_fallback)
    }

    pub(crate) async fn open_mesh_subprotocol_stream(
        &self,
        peer_id: EndpointId,
        name: &str,
        major: u32,
    ) -> Result<(iroh::endpoint::SendStream, iroh::endpoint::RecvStream)> {
        use prost::Message as _;

        let conn = self.connection_to_peer(peer_id).await?;
        let (mut send, recv) = conn.open_bi().await?;
        send.write_all(&[STREAM_SUBPROTOCOL]).await?;
        let open = crate::proto::node::MeshSubprotocolOpen {
            r#gen: NODE_PROTOCOL_GENERATION,
            name: name.to_string(),
            major,
        };
        open.validate_frame()
            .map_err(|error| anyhow::anyhow!("invalid mesh subprotocol open: {error}"))?;
        write_len_prefixed(&mut send, &open.encode_to_vec()).await?;
        Ok((send, recv))
    }

    pub(crate) async fn open_skippy_stage_mesh_stream(
        &self,
        peer_id: EndpointId,
        stream_kind: u8,
    ) -> Result<(iroh::endpoint::SendStream, iroh::endpoint::RecvStream)> {
        let (mut send, recv) = self
            .open_mesh_subprotocol_stream(
                peer_id,
                skippy_protocol::STAGE_SUBPROTOCOL_NAME,
                skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
            )
            .await?;
        send.write_all(&[stream_kind]).await?;
        Ok((send, recv))
    }

    pub(crate) async fn stage_connection_to_peer(&self, peer_id: EndpointId) -> Result<Connection> {
        let addr = {
            let state = self.state.lock().await;
            state.peers.get(&peer_id).map(|p| p.addr.clone())
        };
        let Some(addr) = addr else {
            anyhow::bail!("No address for stage peer {}", peer_id.fmt_short());
        };
        let conn = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            self.endpoint
                .connect(addr, skippy_protocol::STAGE_ALPN_V2)
                .await
        })
        .await
        .map_err(|_| anyhow::anyhow!("Timeout connecting to stage peer {}", peer_id.fmt_short()))?
        .map_err(|e| {
            anyhow::anyhow!(
                "Failed to connect to stage peer {}: {e}",
                peer_id.fmt_short()
            )
        })?;
        Ok(conn)
    }
}
impl Node {
    pub(crate) async fn handle_peer_down_stream(
        &self,
        remote: EndpointId,
        mut recv: iroh::endpoint::RecvStream,
    ) {
        if !self.relays_peer(remote).await {
            tracing::debug!(
                "PeerDown from {} ignored: peer is not relayed under active verifier",
                remote.fmt_short()
            );
            return;
        }
        let Some(dead_id) = self.decode_peer_down_frame(&mut recv).await else {
            return;
        };
        let report = self.peer_down_report(remote, dead_id).await;
        self.apply_peer_down_report(remote, dead_id, report).await;
    }

    pub(crate) async fn decode_peer_down_frame(
        &self,
        recv: &mut iroh::endpoint::RecvStream,
    ) -> Option<EndpointId> {
        let frame = self.read_peer_down_frame(recv).await?;
        peer_down_endpoint_id(&frame)
    }

    pub(crate) async fn read_peer_down_frame(
        &self,
        recv: &mut iroh::endpoint::RecvStream,
    ) -> Option<crate::proto::node::PeerDown> {
        let proto_buf = match read_len_prefixed(recv).await {
            Ok(buf) => buf,
            Err(e) => {
                tracing::warn!("PeerDown: failed to read proto body — rejecting: {e}");
                return None;
            }
        };
        self.decode_peer_down_proto(&proto_buf)
    }

    pub(crate) fn decode_peer_down_proto(
        &self,
        proto_buf: &[u8],
    ) -> Option<crate::proto::node::PeerDown> {
        let frame = match crate::proto::node::PeerDown::decode(proto_buf) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!("PeerDown: invalid protobuf — rejecting: {e}");
                return None;
            }
        };
        if let Err(e) = frame.validate_frame() {
            tracing::warn!("PeerDown: frame validation failed — rejecting: {e}");
            return None;
        }
        Some(frame)
    }

    pub(crate) async fn peer_down_report(
        &self,
        remote: EndpointId,
        dead_id: EndpointId,
    ) -> PeerDownReport {
        let state = self.state.lock().await;
        let conn_opt = state.connections.get(&dead_id).cloned();
        let peer = state.peers.get(&dead_id);
        let known_target = peer.is_some() || conn_opt.is_some();
        let peer_addr = peer.map(|p| p.addr.clone());
        let recently_seen = peer
            .map(|p| p.last_seen.elapsed().as_secs() < PEER_STALE_SECS)
            .unwrap_or(false);
        let reporter_cooled = state
            .peer_down_rejections
            .get(&(remote, dead_id))
            .is_some_and(|t| t.elapsed().as_secs() < PEER_DOWN_REPORTER_COOLDOWN_SECS);
        PeerDownReport {
            conn_opt,
            peer_addr,
            recently_seen,
            reporter_cooled,
            known_target,
        }
    }

    pub(crate) async fn apply_peer_down_report(
        &self,
        remote: EndpointId,
        dead_id: EndpointId,
        report: PeerDownReport,
    ) {
        match peer_down_report_disposition(
            report.reporter_cooled,
            report.recently_seen,
            report.known_target,
        ) {
            PeerDownReportDisposition::SuppressReporterCooldown => tracing::debug!(
                "PeerDown: {} reported {} dead but reporter is in cooldown, ignoring",
                remote.fmt_short(),
                dead_id.fmt_short()
            ),
            PeerDownReportDisposition::RejectRecentlySeen => {
                self.reject_recent_peer_down_report(remote, dead_id).await;
            }
            PeerDownReportDisposition::IgnoreUnknownTarget => tracing::debug!(
                "PeerDown: {} reported {} dead, a peer this node does not know, ignoring",
                remote.fmt_short(),
                dead_id.fmt_short()
            ),
            PeerDownReportDisposition::ProbeReachability => {
                self.probe_and_apply_peer_down(remote, dead_id, report)
                    .await;
            }
        }
    }

    pub(crate) async fn reject_recent_peer_down_report(
        &self,
        remote: EndpointId,
        dead_id: EndpointId,
    ) {
        emit_mesh_info(format!(
            "ℹ️  Peer {} reported dead by {} but seen recently (direct alive), ignoring",
            dead_id.fmt_short(),
            remote.fmt_short()
        ));
        self.record_peer_down_rejection(remote, dead_id).await;
    }

    pub(crate) async fn probe_and_apply_peer_down(
        &self,
        remote: EndpointId,
        dead_id: EndpointId,
        report: PeerDownReport,
    ) {
        let probed = report.conn_opt.as_ref().map(Connection::stable_id);
        let should_remove = self
            .peer_down_probe_should_remove(dead_id, report.conn_opt, report.peer_addr)
            .await;
        if let Some(id) = resolve_peer_down(self.endpoint.id(), dead_id, should_remove) {
            self.remove_confirmed_peer_down(remote, id, probed).await;
        } else if dead_id != self.endpoint.id() {
            emit_mesh_info(format!(
                "ℹ️  Peer {} reported dead by {} but still reachable, ignoring",
                dead_id.fmt_short(),
                remote.fmt_short()
            ));
            self.record_peer_down_rejection(remote, dead_id).await;
        }
    }

    pub(crate) async fn peer_down_probe_should_remove(
        &self,
        dead_id: EndpointId,
        conn_opt: Option<Connection>,
        peer_addr: Option<EndpointAddr>,
    ) -> bool {
        if let Some(conn) = conn_opt {
            // Opening a stream only asks the local QUIC state, and dropping it
            // unused sends the peer an empty stream. Gossip instead, as a
            // heartbeat does: an answer also counts as direct proof of life.
            // One slow exchange is not a death while the connection is open;
            // QUIC closes it on its own when the peer is really gone.
            let health = self
                .gossip_existing_heartbeat_connection(dead_id, conn.clone())
                .await;
            return health == super::heartbeat::GossipHealth::Failed
                && conn.close_reason().is_some();
        }
        let Some(addr) = peer_addr else {
            return true;
        };
        match tokio::time::timeout(
            std::time::Duration::from_secs(8),
            connect_mesh(&self.endpoint, addr),
        )
        .await
        {
            Ok(Ok(new_conn)) => {
                self.keep_reachable_peer_down_connection(dead_id, new_conn)
                    .await;
                false
            }
            _ => true,
        }
    }

    pub(crate) async fn keep_reachable_peer_down_connection(
        &self,
        dead_id: EndpointId,
        new_conn: Connection,
    ) {
        emit_mesh_info(format!(
            "ℹ️  Peer {} reported dead but we reached them, keeping",
            dead_id.fmt_short()
        ));
        let mut state = self.state.lock().await;
        if state.connections.contains_key(&dead_id) {
            return;
        }
        // Another report's probe may have just marked the peer dead. It is not,
        // and a record left behind would block the next redial.
        state.dead_peers.remove(&dead_id);
        state.departed_peers.remove(&dead_id);
        state.connections.insert(dead_id, new_conn.clone());
        state
            .redial_backoff
            .connected(dead_id, std::time::Instant::now());
        drop(state);
        let node = self.clone();
        tokio::spawn(async move {
            node.dispatch_streams(new_conn, dead_id).await;
        });
    }

    /// Removes a peer whose probe failed. `probed` is the connection the probe
    /// started from: a peer that connected again meanwhile is alive, and what
    /// the probe found says nothing about its new connection.
    pub(crate) async fn remove_confirmed_peer_down(
        &self,
        remote: EndpointId,
        id: EndpointId,
        probed: Option<usize>,
    ) {
        let mut state = self.state.lock().await;
        let connected_again = state
            .connections
            .get(&id)
            .is_some_and(|current| Some(current.stable_id()) != probed);
        if connected_again {
            drop(state);
            emit_mesh_info(format!(
                "ℹ️  Peer {} reported dead by {} but connected again, keeping",
                id.fmt_short(),
                remote.fmt_short()
            ));
            self.record_peer_down_rejection(remote, id).await;
            return;
        }
        emit_mesh_warning(format!(
            "⚠️  Peer {} reported dead by {}, confirmed, removing",
            id.fmt_short(),
            remote.fmt_short()
        ));
        state.dead_peers.insert(id, std::time::Instant::now());
        state.departed_peers.insert(id, std::time::Instant::now());
        state.connections.remove(&id);
        drop(state);
        self.remove_peer(id, MeshPeerRemovalReason::PeerDownProbeFailed)
            .await;
    }

    pub(crate) async fn record_peer_down_rejection(&self, remote: EndpointId, dead_id: EndpointId) {
        self.state
            .lock()
            .await
            .peer_down_rejections
            .insert((remote, dead_id), std::time::Instant::now());
    }
}
impl Node {
    pub(crate) async fn handle_tunnel_map_stream(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        mut recv: iroh::endpoint::RecvStream,
    ) -> Result<()> {
        let buf = read_len_prefixed(&mut recv).await?;
        let _ = protocol;
        let frame =
            decode_tunnel_map(&buf).map_err(|e| anyhow::anyhow!("TunnelMap decode error: {e}"))?;

        frame
            .validate_frame()
            .map_err(|e| anyhow::anyhow!("TunnelMap validation failed: {e}"))?;

        let entry_count = frame.entries.len();
        {
            let mut state = self.state.lock().await;
            ingest_tunnel_map(remote, &frame, &mut state.remote_tunnel_maps)?;
        }

        tracing::info!(
            "Received tunnel map from {} ({} entries)",
            remote.fmt_short(),
            entry_count
        );

        Ok(())
    }
}
