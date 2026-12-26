use super::super::*;

impl Node {
    /// Handle the stage ALPN, returning whether this connection was consumed.
    /// Full-model attachments close stage connections instead of dispatching them.
    pub(crate) async fn handle_stage_alpn(
        &self,
        alpn: &[u8],
        conn: Connection,
        remote: EndpointId,
    ) -> bool {
        if alpn != skippy_protocol::STAGE_ALPN_V2 {
            return false;
        }
        if self.full_model_only {
            conn.close(0u32.into(), b"full-model-only attachment");
            return true;
        }
        tracing::info!(
            "Inbound skippy stage connection from {}",
            remote.fmt_short()
        );
        record_mesh_operational_event_with_context(
            MeshOperationalEvent::QuicInboundAccepted(MeshQuicInboundOutcome::Accepted),
            mesh_peer_operational_context(remote, selected_path_observation(&conn))
                .numeric_summary(
                    "protocol_gen",
                    u64::from(skippy_protocol::STAGE_PROTOCOL_GENERATION),
                ),
        );
        tokio::select! {
            () = self.dispatch_stage_streams(conn.clone(), remote) => {}
            () = self.refused_by_owner_policy(remote) => {
                tracing::warn!(
                    "Closing skippy stage connection from {}: refused by the owner policy",
                    remote.fmt_short()
                );
                conn.close(0u32.into(), b"owner-policy");
            }
        }
        true
    }
}
