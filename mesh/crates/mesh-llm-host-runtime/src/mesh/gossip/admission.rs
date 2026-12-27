//! Authenticate the direct gossip sender before payload or liveness mutations.

use super::{
    AnnouncedPeerContext, EndpointAddr, EndpointId, Node, PeerAnnouncement, PeerInfo, Result,
    policy_accepts_peer,
};
use crate::crypto::OwnershipSummary;
use crate::mesh::plugin_keys::Announced;
use crate::protocol::{
    ControlProtocol, InboundGossip, NODE_PROTOCOL_GENERATION, decode_gossip_frame_and_plugin_keys,
};
use iroh::endpoint::Connection;
use tokio::sync::OwnedSemaphorePermit;

/// Returns the single announcement the authenticated remote made for itself.
///
/// The frame must carry exactly one entry for the direct sender. `apply_announced_peers`
/// validates the direct announcement once and then applies every entry as already
/// validated, so a duplicate self-entry could be admitted without re-running the direct
/// mesh requirements. Rejecting duplicates up front keeps the validated entry and the
/// applied entry the same object.
fn direct_announcement(
    announcements: &[(EndpointAddr, PeerAnnouncement)],
    remote: EndpointId,
) -> Result<&PeerAnnouncement> {
    let mut direct = announcements
        .iter()
        .filter_map(|(addr, ann)| (addr.id == remote).then_some(ann));
    let announcement = direct.next().ok_or_else(|| {
        anyhow::anyhow!(
            "gossip payload from {} omitted its direct announcement",
            remote.fmt_short()
        )
    })?;
    if direct.next().is_some() {
        anyhow::bail!(
            "gossip payload from {} contains multiple direct announcements",
            remote.fmt_short()
        );
    }
    Ok(announcement)
}

impl Node {
    /// Decodes a gossip message and checks its sender. For a peer that isn't
    /// admitted this waits for a turn first, and the caller keeps the permit
    /// until the message and what it made of it are gone.
    pub(super) async fn decode_direct_gossip(
        &self,
        protocol: ControlProtocol,
        remote: EndpointId,
        buf: &[u8],
        answer: bool,
    ) -> Result<(Option<OwnedSemaphorePermit>, InboundGossip, Announced)> {
        let admitted = {
            let state = self.state.lock().await;
            state
                .peers
                .get(&remote)
                .is_some_and(|peer| peer.is_admitted())
        };
        let turn = if admitted {
            None
        } else {
            Some(self.unadmitted_decodes.claim(buf.len(), answer).await?)
        };
        let (inbound, plugin_keys) = decode_gossip_frame_and_plugin_keys(protocol, remote, buf)?;
        self.validate_direct_announcement_before_payload_apply(
            &inbound.announcements,
            AnnouncedPeerContext::direct(remote, Some(NODE_PROTOCOL_GENERATION)),
        )
        .await?;
        Ok((turn, inbound, plugin_keys))
    }

    /// Whether this mesh decides who joins. A connected peer then gets mesh
    /// data only once it is admitted.
    async fn screens_peers(&self) -> bool {
        !policy_accepts_peer(self.trust_policy, &OwnershipSummary::default())
            || !self.local_mesh_requirements.is_unrestricted()
            || self.requirement_mesh_state.lock().await.is_some()
    }

    pub(in crate::mesh) async fn may_receive_mesh_data(&self, id: EndpointId) -> bool {
        !self.screens_peers().await
            || self
                .state
                .lock()
                .await
                .peers
                .get(&id)
                .is_some_and(PeerInfo::is_admitted)
    }

    /// The connections that mesh data without a named recipient goes to: none
    /// once this node has left.
    pub(in crate::mesh) async fn mesh_data_connections(&self) -> Vec<(EndpointId, Connection)> {
        let screens_peers = self.screens_peers().await;
        let state = self.state.lock().await;
        if state.left {
            return Vec::new();
        }
        state
            .connections
            .iter()
            .filter(|(id, _)| {
                !screens_peers || state.peers.get(*id).is_some_and(PeerInfo::is_admitted)
            })
            .map(|(id, connection)| (*id, connection.clone()))
            .collect()
    }

    pub(super) async fn validate_direct_announcement_before_payload_apply(
        &self,
        their_announcements: &[(EndpointAddr, PeerAnnouncement)],
        context: AnnouncedPeerContext,
    ) -> Result<()> {
        let direct_announcement = direct_announcement(their_announcements, context.remote)?;
        self.check_mesh_peer(context.remote, direct_announcement.mesh_id.as_deref())
            .await?;
        if let Err(reason) = self
            .validate_direct_peer_requirements(
                context.remote,
                direct_announcement,
                context.negotiated_protocol_generation,
            )
            .await
        {
            self.record_mesh_requirement_rejection(
                crate::mesh::requirements::MeshRequirementRejectionSource::Gossip,
                Some(context.remote),
                reason.clone(),
            )
            .await;
            self.state
                .lock()
                .await
                .requirement_rejected_peers
                .insert(context.remote);
            anyhow::bail!(
                "peer {} rejected by mesh requirements: {}",
                context.remote.fmt_short(),
                reason.code()
            );
        }
        self.validate_direct_owner_before_payload_apply(their_announcements, context)
            .await
    }

    pub(super) async fn validate_direct_owner_before_payload_apply(
        &self,
        their_announcements: &[(EndpointAddr, PeerAnnouncement)],
        context: AnnouncedPeerContext,
    ) -> Result<()> {
        let direct_announcement = direct_announcement(their_announcements, context.remote)?;
        let owner_summary = self
            .peer_owner_summary(
                context.remote,
                direct_announcement.owner_attestation.as_ref(),
            )
            .await;
        if self
            .reject_direct_peer_for_policy(context.remote, &owner_summary)
            .await
        {
            self.capture_peer_rejected(
                context.remote,
                &direct_announcement.addr,
                direct_announcement,
                &owner_summary,
                "direct",
                None,
            );
            anyhow::bail!(
                "peer {} rejected by owner policy: {:?}",
                context.remote.fmt_short(),
                owner_summary.status
            );
        }
        Ok(())
    }
}
