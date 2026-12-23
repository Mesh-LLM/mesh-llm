use super::*;
use mesh_llm_membership::adopted_membership::RequirementAwareMeshState;

/// Merge the startup-discovered public address into an advertisement set.
///
/// An [`PublicAddr::Observed`] address carries the NAT-mapped port
/// (#1300), so it *replaces* every IP candidate on the same address —
/// advertising both leaves a dead candidate that sorts first in the
/// `BTreeSet`. A [`PublicAddr::LocallyEnumerated`] address only fills a
/// gap: the port was never verified externally, so it must not displace an
/// existing public candidate.
pub(crate) fn merge_public_addr_into_advertisement(
    addr: &mut EndpointAddr,
    pub_addr: &stun::PublicAddr,
) {
    match *pub_addr {
        stun::PublicAddr::Observed(observed) | stun::PublicAddr::Forwarded(observed) => {
            addr.addrs.retain(|candidate| match candidate {
                TransportAddr::Ip(socket) => socket.ip() != observed.ip(),
                _ => true,
            });
            addr.addrs.insert(TransportAddr::Ip(observed));
        }
        stun::PublicAddr::LocallyEnumerated(enumerated) => {
            if !endpoint_addr_has_public_ipv4(addr) {
                addr.addrs.insert(TransportAddr::Ip(enumerated));
            }
        }
        stun::PublicAddr::RejectPublicIpv4 => addr.addrs.retain(|candidate| match candidate {
            TransportAddr::Ip(socket) => !is_public_ipv4_candidate(socket),
            _ => true,
        }),
    }
}

pub(crate) fn direct_admission_attestation_hash(
    release_attestation: Option<&crate::ReleaseBuildAttestation>,
) -> String {
    release_attestation
        .map(|attestation| {
            attestation
                .canonical_hash_hex()
                .unwrap_or_else(|_| "invalid-release-attestation".to_string())
        })
        .unwrap_or_else(|| "missing-release-attestation".to_string())
}

pub(crate) fn signed_policy_matches_owner(
    signed_policy: &crate::SignedMeshGenesisPolicy,
    policy: &crate::MeshGenesisPolicy,
    owner: &crate::crypto::OwnerKeypair,
) -> bool {
    signed_policy.policy == *policy
        && signed_policy.origin_sign_public_key.as_slice() == owner.verifying_key().as_bytes()
}

pub(crate) fn sign_requirement_bootstrap_token(
    addr: &EndpointAddr,
    policy: &crate::MeshGenesisPolicy,
    signed_policy: Option<&crate::SignedMeshGenesisPolicy>,
    owner: &crate::crypto::OwnerKeypair,
) -> Result<(crate::SignedMeshGenesisPolicy, crate::SignedBootstrapToken)> {
    let signed_policy = if let Some(signed) =
        signed_policy.filter(|signed| signed_policy_matches_owner(signed, policy, owner))
    {
        signed.clone()
    } else {
        crate::SignedMeshGenesisPolicy::sign(policy.clone(), owner)
            .map_err(|reason| anyhow::anyhow!("failed to sign genesis policy: {reason:?}"))?
    };
    let token = crate::SignedBootstrapToken::sign(
        vec![serde_json::to_vec(addr).expect("serializable endpoint addr")],
        &signed_policy,
        Some(current_time_unix_ms() + SIGNED_BOOTSTRAP_TOKEN_LIFETIME_MS),
        owner,
    )
    .map_err(|reason| anyhow::anyhow!("failed to sign bootstrap token: {reason:?}"))?;
    Ok((signed_policy, token))
}

pub(crate) fn encode_signed_bootstrap_token(token: &crate::SignedBootstrapToken) -> String {
    let json = serde_json::to_vec(token).expect("serializable bootstrap token");
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(json)
}

pub(crate) fn signed_bootstrap_token_matches_invite_context(
    token: &crate::SignedBootstrapToken,
    addr: &EndpointAddr,
    mesh_id: &str,
    policy_hash: &str,
    policy: &crate::MeshGenesisPolicy,
) -> bool {
    if token.mesh_id != mesh_id
        || token.policy_hash != policy_hash
        || token.genesis_policy != *policy
    {
        return false;
    }
    match decode_signed_bootstrap_addrs(token) {
        Ok(addrs) => addrs.iter().any(|cached_addr| cached_addr == addr),
        Err(_) => false,
    }
}

impl Node {
    pub async fn initialize_mesh_identity_as_originator(
        &self,
        name: Option<&str>,
        nostr_pubkey: Option<&str>,
    ) -> Result<String> {
        if self.local_mesh_requirements.is_unrestricted() {
            // SDK memberships have independent identities and no genesis
            // requirements. The process's persisted policy belongs to its
            // primary node, not to these additional meshes.
            if !self.is_membership
                && self
                    .load_persisted_signed_genesis_policy()?
                    .is_some_and(|signed| signed.policy.requirements.require_signed_gossip)
            {
                anyhow::bail!(
                    "persisted mesh genesis policy requires signed gossip; keep --require-signed-gossip enabled or use a new node identity to create a different mesh"
                );
            }
            let mesh_id = generate_mesh_id(name, nostr_pubkey)?;
            self.set_mesh_id_force(mesh_id.clone()).await;
            return Ok(mesh_id);
        }

        let signed_policy = self.load_or_create_signed_genesis_policy()?;
        let policy_hash = signed_policy
            .policy
            .canonical_hash_hex()
            .map_err(|reason| anyhow::anyhow!("invalid local mesh policy hash: {reason:?}"))?;
        let mesh_id = signed_policy
            .policy
            .policy_derived_mesh_id()
            .map_err(|reason| anyhow::anyhow!("invalid policy-derived mesh ID: {reason:?}"))?;
        self.install_requirement_aware_mesh_state(
            mesh_id.clone(),
            policy_hash,
            signed_policy.policy.clone(),
            Some(signed_policy),
            None,
        )
        .await?;
        Ok(mesh_id)
    }

    pub async fn invite_token(&self) -> String {
        let mut addr = self.endpoint_addr_for_advertisement();
        // Inject the public address discovered at startup, preferring the
        // externally observed tuple. An observed address carries the NAT-mapped
        // port, so it *replaces* any enumerated candidate for the same purpose
        // (advertising both leaves a dead candidate that sorts first in the
        // BTreeSet, #1300); an enumerated one only fills a gap.
        if let Some(pub_addr) = self.public_addr.as_ref() {
            merge_public_addr_into_advertisement(&mut addr, pub_addr);
        }
        addr = filter_endpoint_addr_for_bind_ip(
            addr,
            self.quic_bind.ip,
            self.relay_policy.uses_raw_stun(),
        );
        let requirement_state = self.requirement_mesh_state.lock().await.clone();
        let cached_token = requirement_state
            .as_ref()
            .and_then(|state| state.bootstrap_token.clone());

        if let Some(state) = requirement_state {
            return self
                .requirement_aware_invite_token(
                    &addr,
                    state.mesh_id,
                    state.policy_hash,
                    state.policy,
                    state.signed_policy,
                    cached_token,
                )
                .await;
        }

        let cached_token = self.bootstrap_token.lock().await.clone();
        if let Some(token) = self.valid_cached_bootstrap_token(cached_token).await {
            return encode_signed_bootstrap_token(&token);
        }
        encode_endpoint_addr_token(&addr)
    }

    pub(crate) async fn requirement_aware_invite_token(
        &self,
        addr: &EndpointAddr,
        mesh_id: String,
        policy_hash: String,
        policy: crate::MeshGenesisPolicy,
        signed_policy: Option<crate::SignedMeshGenesisPolicy>,
        cached_token: Option<crate::SignedBootstrapToken>,
    ) -> String {
        if let Some(token) = self
            .matching_cached_invite_token(
                cached_token.clone(),
                addr,
                &mesh_id,
                &policy_hash,
                &policy,
            )
            .await
        {
            return encode_signed_bootstrap_token(&token);
        }

        if let Some(invite_token) = self
            .sign_requirement_invite_token(
                addr,
                &mesh_id,
                &policy_hash,
                &policy,
                signed_policy.as_ref(),
            )
            .await
        {
            return invite_token;
        }

        if let Some(token) = self.valid_cached_bootstrap_token(cached_token).await {
            return encode_signed_bootstrap_token(&token);
        }

        tracing::warn!(
            "requirement-aware mesh has no valid signed bootstrap token; refusing to emit legacy invite token"
        );
        String::new()
    }

    pub(crate) async fn matching_cached_invite_token(
        &self,
        cached_token: Option<crate::SignedBootstrapToken>,
        addr: &EndpointAddr,
        mesh_id: &str,
        policy_hash: &str,
        policy: &crate::MeshGenesisPolicy,
    ) -> Option<crate::SignedBootstrapToken> {
        let token = self.valid_cached_bootstrap_token(cached_token).await?;
        signed_bootstrap_token_matches_invite_context(&token, addr, mesh_id, policy_hash, policy)
            .then_some(token)
    }

    pub(crate) async fn sign_requirement_invite_token(
        &self,
        addr: &EndpointAddr,
        mesh_id: &str,
        policy_hash: &str,
        policy: &crate::MeshGenesisPolicy,
        signed_policy: Option<&crate::SignedMeshGenesisPolicy>,
    ) -> Option<String> {
        let owner = self.requirement_origin_owner(policy, signed_policy)?;
        match sign_requirement_bootstrap_token(addr, policy, signed_policy, owner) {
            Ok((signed_policy, token)) => {
                debug_assert_eq!(mesh_id, token.mesh_id);
                debug_assert_eq!(policy_hash, token.policy_hash);
                if !self
                    .publish_requirement_mesh_state(RequirementAwareMeshState {
                        mesh_id: mesh_id.to_string(),
                        policy_hash: policy_hash.to_string(),
                        policy: policy.clone(),
                        signed_policy: Some(signed_policy),
                        bootstrap_token: Some(token.clone()),
                    })
                    .await
                {
                    return None;
                }
                Some(encode_signed_bootstrap_token(&token))
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "failed to sign requirement-aware bootstrap token; refusing to emit legacy invite token"
                );
                None
            }
        }
    }

    pub(crate) async fn valid_cached_bootstrap_token(
        &self,
        cached_token: Option<crate::SignedBootstrapToken>,
    ) -> Option<crate::SignedBootstrapToken> {
        if let Some(token) = cached_token {
            if token.verify_at(current_time_unix_ms()).is_ok() {
                return Some(token);
            }
            let mut requirement_state = self.requirement_mesh_state.lock().await;
            if let Some(mut state) = requirement_state.clone() {
                state.bootstrap_token = None;
                *requirement_state = Some(state);
            } else {
                *self.bootstrap_token.lock().await = None;
            }
        }
        None
    }

    pub(crate) fn requirement_origin_owner(
        &self,
        policy: &crate::MeshGenesisPolicy,
        signed_policy: Option<&crate::SignedMeshGenesisPolicy>,
    ) -> Option<&crate::crypto::OwnerKeypair> {
        self.owner_keypair.as_ref().filter(|owner| {
            signed_policy.is_some_and(|signed| signed_policy_matches_owner(signed, policy, owner))
                || policy.origin_owner_id == owner.owner_id()
        })
    }

    pub(crate) fn endpoint_addr_for_advertisement(&self) -> EndpointAddr {
        let mut addr = self.endpoint.addr();
        if self.quic_bind.ip.is_some() {
            addr = filter_endpoint_addr_for_bind_ip(
                addr,
                self.quic_bind.ip,
                self.relay_policy.uses_raw_stun(),
            );
        }
        addr
    }

    /// The local node's reachable [`EndpointAddr`], filtered to the bound LAN
    /// interface in the same way the invite token is. Used by mDNS reverse-dial
    /// so a host can advertise (and peers can learn) a direct address to dial
    /// back on the working direction.
    pub fn advertised_endpoint_addr(&self) -> EndpointAddr {
        self.endpoint_addr_for_advertisement()
    }

    /// Dial a peer by its [`EndpointAddr`] directly (no token decode).
    ///
    /// Used by mDNS reverse-dial: when a relay-less direct connection cannot be
    /// established in one direction (multi-homed initiator), the other side
    /// dials back on the direction that works.
    pub async fn dial_peer_addr(&self, addr: EndpointAddr) -> Result<()> {
        self.clear_tombstones_before_dial(addr.id).await;
        self.connect_to_peer(addr).await
    }

    /// Permit an explicit dial to `id` by clearing the short tombstone only.
    /// The departure record is cleared by successful direct admission, not by
    /// the attempt, so a failed dial cannot reopen the ghost-resurrection
    /// window (issue #1756 review).
    ///
    /// Without any live connection, the redials that recorded the other peers
    /// as dead most likely failed because this node was offline. Clear those
    /// tombstones too: otherwise the first peer to answer again lists the rest
    /// of the mesh, and this node ignores it until `DEAD_PEER_TTL` runs out.
    async fn clear_tombstones_before_dial(&self, id: EndpointId) {
        let mut state = self.state.lock().await;
        let online = state
            .connections
            .values()
            .any(|conn| conn.close_reason().is_none());
        if online {
            state.dead_peers.remove(&id);
        } else {
            state.dead_peers.clear();
        }
    }

    /// The set of peer endpoint IDs we currently hold a connection to.
    ///
    /// Used by mDNS reverse-dial to avoid redialing already-connected peers.
    pub async fn connected_peer_ids(&self) -> std::collections::HashSet<EndpointId> {
        self.state
            .lock()
            .await
            .connections
            .keys()
            .copied()
            .collect()
    }

    /// LAN IPv4 socket addresses of all known peers (from gossip/tokens),
    /// regardless of connection state. Used by the LAN beacon to unicast a
    /// dial-back hint directly to peers when multicast is unavailable.
    pub async fn known_peer_lan_ipv4(&self) -> Vec<std::net::SocketAddrV4> {
        let state = self.state.lock().await;
        let mut out = Vec::new();
        for peer in state.peers.values() {
            out.extend(mesh_llm_membership::lan_ipv4_candidates(&peer.addr));
        }
        out
    }

    /// Decode an invite token into an [`EndpointAddr`] without connecting.
    /// Returns `Err` if the token is not valid base64 or not valid JSON.
    pub fn decode_invite_token(invite_token: &str) -> Result<EndpointAddr> {
        match parse_invite_token(invite_token)
            .map_err(|reason| anyhow::anyhow!("invite token rejected: {}", reason.code()))?
        {
            InviteTokenMaterial::Legacy(addr) => Ok(addr),
            InviteTokenMaterial::Signed(token) => {
                token.verify().map_err(|reason| {
                    anyhow::anyhow!("invite token rejected: {}", reason.code())
                })?;
                decode_signed_bootstrap_addrs(&token)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| {
                        anyhow::anyhow!("bootstrap token does not contain any endpoint addresses")
                    })
            }
        }
    }

    #[cfg(test)]
    pub async fn sync_from_peer_for_tests(&self, remote: &Self) {
        let remote_id = remote.endpoint.id();
        let their_announcements = remote.collect_announcements().await;
        for ann in &their_announcements {
            if ann.addr.id == self.endpoint.id() {
                continue;
            }
            if ann.addr.id == remote_id {
                if let Some(ref their_id) = ann.mesh_id {
                    self.set_mesh_id(their_id.clone()).await;
                }
                self.merge_remote_demand(&ann.model_demand);
                self.add_peer(
                    remote_id,
                    ann.addr.clone(),
                    ann,
                    Some(NODE_PROTOCOL_GENERATION),
                )
                .await;
            } else {
                self.update_transitive_peer(ann.addr.id, &ann.addr, ann, remote_id)
                    .await;
            }
        }
    }

    pub(crate) async fn build_mesh_event(
        &self,
        kind: crate::plugin::proto::mesh_event::Kind,
        peer: Option<crate::plugin::proto::MeshPeer>,
        detail_json: String,
    ) -> crate::plugin::proto::MeshEvent {
        crate::plugin::proto::MeshEvent {
            kind: kind as i32,
            peer,
            local_peer_id: endpoint_id_hex(self.endpoint.id()),
            mesh_id: self.mesh_id().await.unwrap_or_default(),
            detail_json,
        }
    }

    /// Enable accepting inbound connections. Call before join() or when ready to participate.
    /// Until this is called, the accept loop blocks waiting.
    pub fn start_accepting(&self) {
        self.accepting
            .1
            .store(true, std::sync::atomic::Ordering::Release);
        self.accepting.0.notify_waiters();
        let node = self.clone();
        tokio::spawn(async move {
            let plugin_manager = node.plugin_manager.lock().await.clone();
            if let Some(plugin_manager) = plugin_manager {
                let _ = plugin_manager
                    .broadcast_mesh_event(
                        node.build_mesh_event(
                            crate::plugin::proto::mesh_event::Kind::LocalAccepting,
                            None,
                            String::new(),
                        )
                        .await,
                    )
                    .await;
            }
        });
    }

    async fn prepare_join_target(&self, invite_token: &str) -> Result<EndpointAddr> {
        let addr = match parse_invite_token(invite_token)
            .map_err(|reason| anyhow::anyhow!("join rejected: {}", reason.code()))?
        {
            InviteTokenMaterial::Signed(token) => {
                let token_is_expired = matches!(
                    token.verify(),
                    Err(MeshRequirementRejectReason::BootstrapTokenExpired)
                );
                let addrs = match self.validate_bootstrap_token(&token).await {
                    Ok(addrs) => addrs,
                    Err(reason) => {
                        self.record_mesh_requirement_rejection(
                            MeshRequirementRejectionSource::Join,
                            None,
                            reason.clone(),
                        )
                        .await;
                        return Err(anyhow::anyhow!("join rejected: {}", reason.code()));
                    }
                };
                let addr = addrs.into_iter().next().ok_or_else(|| {
                    anyhow::anyhow!("bootstrap token does not contain any endpoint addresses")
                })?;
                self.reject_join_to_own_identity(&addr).await?;
                if token_is_expired {
                    if !self
                        .restore_adopted_mesh_membership(&[invite_token.to_owned()])
                        .await
                    {
                        anyhow::bail!("join rejected: could not restore adopted mesh membership");
                    }
                    tracing::info!("join_token_expired_using_persisted_membership");
                } else {
                    self.install_requirement_aware_mesh_state(
                        token.mesh_id.clone(),
                        token.policy_hash.clone(),
                        token.genesis_policy.clone(),
                        None,
                        Some(*token),
                    )
                    .await?;
                }
                addr
            }
            InviteTokenMaterial::Legacy(addr) => {
                // #634: a legacy invite carries no signed policy, so joining
                // with one would leave configured requirements unenforced.
                anyhow::ensure!(
                    self.local_mesh_requirements.is_unrestricted(),
                    "join rejected: this node has mesh requirements configured, so it needs a signed invite token from a requirement-aware mesh, not a legacy invite"
                );
                self.reject_join_to_own_identity(&addr).await?;
                addr
            }
        };
        Ok(addr)
    }

    pub async fn join(&self, invite_token: &str) -> Result<()> {
        let addr = self.prepare_join_target(invite_token).await?;
        // Explicit join should always attempt connection.
        self.clear_tombstones_before_dial(addr.id).await;
        self.remember_join_target(addr.clone()).await;
        self.connect_to_peer(addr).await
    }

    /// A join token that names our own endpoint id means either a second
    /// node process on this machine is loading the same node key (#1699), or
    /// the token is simply this node's own invite token — e.g. one join file
    /// pushed to every node in the mesh. iroh refuses self-connections, so
    /// both cases must fail loudly; the messages differ because only the
    /// first is a real error (issue #2352, papercut 2): with no other local
    /// instance running, the token is this node's own and nothing is wrong,
    /// so report it at info level.
    async fn reject_join_to_own_identity(&self, addr: &EndpointAddr) -> Result<()> {
        if addr.id != self.endpoint.id() {
            return Ok(());
        }
        let short_id = self.endpoint.id().fmt_short();
        let root = crate::runtime::instance::runtime_root()?;
        let other_local_instance =
            crate::runtime::instance::scan_local_instances(&root, std::process::id())
                .await?
                .iter()
                .any(|snapshot| !snapshot.is_self);
        if other_local_instance {
            let message = format!(
                "join rejected: the invite token names this node's own id ({short_id}) — \
                 another process on this machine is almost certainly serving with \
                 the same node key. Give this node its own key with \
                 MESH_LLM_NODE_KEY_PATH, or set MESH_LLM_EPHEMERAL_KEY for a \
                 throwaway identity"
            );
            tracing::error!("{message}");
            emit_mesh_info(format!("⛔ {message}"));
            anyhow::bail!("{message}");
        }
        let message = format!(
            "join skipped: the invite token names this node's own id ({short_id}) — \
             this is this node's own invite token; a node cannot join itself. \
             Remove or replace the join token if this node should join another mesh"
        );
        tracing::info!("{message}");
        emit_mesh_info(format!("ℹ️ {message}"));
        anyhow::bail!("{message}")
    }

    /// Whether an invite token names this node's own identity.
    ///
    /// The 60 s rejoin pass uses this to stop retrying a join file that
    /// holds this node's own token instead of joining it and erroring
    /// forever (issue #2352, papercut 2). Unparseable or unverifiable
    /// tokens are not classified as own: they stay on the normal join path,
    /// where their real error is reported.
    pub(crate) fn invite_token_names_own_identity(&self, invite_token: &str) -> bool {
        let Ok(material) = parse_invite_token(invite_token) else {
            return false;
        };
        match material {
            InviteTokenMaterial::Legacy(addr) => addr.id == self.endpoint.id(),
            InviteTokenMaterial::Signed(token) => {
                token.verify().is_ok()
                    && decode_signed_bootstrap_addrs(&token)
                        .is_ok_and(|addrs| addrs.iter().any(|addr| addr.id == self.endpoint.id()))
            }
        }
    }

    /// Record a join target address so the LAN beacon can unicast a dial-back
    /// hint to it even before a direct connection forms.
    ///
    /// If a target with the same endpoint id is already recorded, its address
    /// is replaced with the newer one. A peer that restarts or rebinds to a new
    /// QUIC port advertises a fresh `EndpointAddr` under the same id, and the
    /// beacon must dial that rather than keep unicasting to the stale socket.
    pub(crate) async fn remember_join_target(&self, addr: EndpointAddr) {
        let mut targets = self.join_targets.lock().await;
        if let Some(existing) = targets.iter_mut().find(|t| t.id == addr.id) {
            *existing = addr;
        } else {
            targets.push(addr);
        }
    }

    /// LAN IPv4 socket addresses of recorded join targets (from invite tokens),
    /// used by the LAN beacon for dial-back unicast before peers are connected.
    pub async fn join_target_lan_ipv4(&self) -> Vec<std::net::SocketAddrV4> {
        let targets = self.join_targets.lock().await;
        let mut out = Vec::new();
        for addr in targets.iter() {
            out.extend(mesh_llm_membership::lan_ipv4_candidates(addr));
        }
        out
    }

    /// Like [`join`], but retries once after a delay on transient (connect/timeout)
    /// errors.  Decode errors (invalid base64/JSON) fail immediately.
    pub async fn join_with_retry(&self, invite_token: &str) -> Result<()> {
        let addr = self.prepare_join_target(invite_token).await?;

        // Three attempts with increasing backoff.  Relay-only joins need
        // WebSocket setup + QUIC handshake at high RTT — two attempts at
        // 15s were not enough.  Three at 30s with 5s/10s gaps give ~105s
        // total budget which covers all but the worst relay conditions.
        let backoffs = [5, 10];
        self.clear_tombstones_before_dial(addr.id).await;
        self.remember_join_target(addr.clone()).await;
        let mut last_err = match self.connect_to_peer(addr.clone()).await {
            Ok(()) => return Ok(()),
            Err(e) => e,
        };
        for (attempt, delay_secs) in backoffs.iter().enumerate() {
            tracing::info!(
                "Join attempt {} failed ({last_err:#}), retrying in {delay_secs}s...",
                attempt + 1
            );
            tokio::time::sleep(std::time::Duration::from_secs(*delay_secs)).await;
            self.clear_tombstones_before_dial(addr.id).await;
            match self.connect_to_peer(addr.clone()).await {
                Ok(()) => return Ok(()),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }
}
