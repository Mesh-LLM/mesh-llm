use super::*;
use crate::logging::OperationalAuditContext;

mod control;
mod stage;

impl Node {
    pub(crate) async fn handle_incoming(
        &self,
        incoming: iroh::endpoint::Incoming,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) -> Result<()> {
        let started = std::time::Instant::now();
        let mut accepting = incoming.accept().inspect_err(|_| {
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::QuicHandlerFailed(
                    MeshHandlerFailureBoundary::AcceptSetup.failure_class(),
                ),
                OperationalAuditContext::new().duration_ms(elapsed_ms_u64(started.elapsed())),
            );
        })?;
        let alpn = accepting.alpn().await.inspect_err(|_| {
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::QuicHandlerFailed(
                    MeshHandlerFailureBoundary::AlpnRead.failure_class(),
                ),
                OperationalAuditContext::new().duration_ms(elapsed_ms_u64(started.elapsed())),
            );
        })?;
        let conn = accepting.await.inspect_err(|_| {
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::QuicHandlerFailed(
                    MeshHandlerFailureBoundary::Handshake.failure_class(),
                ),
                OperationalAuditContext::new().duration_ms(elapsed_ms_u64(started.elapsed())),
            );
        })?;
        let remote = conn.remote_id();
        // The connection owns the permit, even when dispatch returns early
        // or recovery continues after the transport has closed.
        let closed = conn.weak_handle();
        tokio::spawn(async move {
            closed.closed().await;
            drop(permit);
        });
        let (passive_http, activity) = tokio::sync::watch::channel(0);
        self.spawn_admission_deadline(&conn, remote, activity);
        if self.handle_stage_alpn(&alpn, conn.clone(), remote).await {
            return Ok(());
        }
        if self.local_endpoints.contains(remote) {
            // Another mesh this node serves: peering would merge the meshes.
            conn.close(0u32.into(), b"same-node-mesh");
            anyhow::bail!(
                "refused {}: another mesh this node serves",
                remote.fmt_short()
            );
        }
        tracing::info!("Inbound connection from {}", remote.fmt_short());

        // Store connection for stream dispatch (tunneling, route requests, etc.)
        // Don't add to peer list yet — only gossip exchange promotes to peer.
        let (was_dead, admitted) = self.remember_incoming_connection(remote, &conn).await;
        let inbound_outcome = if was_dead {
            MeshQuicInboundOutcome::Readmitted
        } else {
            MeshQuicInboundOutcome::Accepted
        };
        record_mesh_operational_event_with_context(
            MeshOperationalEvent::QuicInboundAccepted(inbound_outcome),
            mesh_peer_operational_context(remote, selected_path_observation(&conn))
                .numeric_summary("protocol_gen", u64::from(NODE_PROTOCOL_GENERATION)),
        );
        self.capture_connection_event(ConnectionCaptureEvent {
            event: "peer_connection_accepted",
            remote,
            direction: "inbound",
            phase: "accept",
            protocol: Some(connection_protocol(&conn)),
            path_type: None,
            rtt_ms: None,
            admitted_peer: Some(admitted),
            reason: was_dead.then_some("previously_dead"),
        });
        self.capture_selected_connection_path(remote, &conn, "inbound_connection_accept_path");

        // If this peer was previously dead, immediately gossip to restore their
        // assigned/routable state in our peer list. Without this, models served by the
        // reconnecting peer stay invisible until the next heartbeat (up to 60s).
        // Where peers are screened, its own first gossip restores it instead.
        if was_dead && self.may_receive_mesh_data(remote).await {
            self.spawn_reconnect_gossip(conn.clone(), remote);
        }

        self._dispatch_streams(conn, remote, Some(passive_http))
            .await;
        Ok(())
    }

    pub(crate) fn spawn_admission_deadline(
        &self,
        conn: &Connection,
        remote: EndpointId,
        mut activity: tokio::sync::watch::Receiver<usize>,
    ) {
        let node = self.clone();
        let weak = conn.weak_handle();
        let deadline = super::super::pre_admission::INBOUND_ADMISSION_DEADLINE;
        #[cfg(test)]
        let deadline = self.test_admission_deadline.unwrap_or(deadline);
        tokio::spawn(async move {
            loop {
                let idle = *activity.borrow_and_update() == 0;
                tokio::select! {
                    _ = weak.closed() => return,
                    Ok(()) = activity.changed() => continue,
                    _ = tokio::time::sleep(deadline), if idle => {}
                }
                let state = node.state.lock().await;
                if state.peers.get(&remote).is_some_and(PeerInfo::is_admitted) {
                    return;
                }
                // A request may have begun (and even finished) while waiting for
                // the mesh lock. Keep the watch read guard through close so a new
                // request and expiration cannot both win.
                let latest = activity.borrow();
                if latest.has_changed() || *latest != 0 {
                    continue;
                }
                if let Some(conn) = weak.upgrade() {
                    tracing::warn!(
                        "Closing idle connection from {} after {:?} without admission",
                        remote.fmt_short(),
                        deadline
                    );
                    conn.close(0u32.into(), b"admission-timeout");
                }
                return;
            }
        });
    }

    pub(crate) async fn handle_control_incoming(
        &self,
        incoming: iroh::endpoint::Incoming,
    ) -> Result<()> {
        let started = std::time::Instant::now();
        let mut accepting = incoming.accept().inspect_err(|_| {
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::ControlHandlerFailed(
                    MeshHandlerFailureBoundary::AcceptSetup.failure_class(),
                ),
                OperationalAuditContext::new().duration_ms(elapsed_ms_u64(started.elapsed())),
            );
        })?;
        let alpn = accepting.alpn().await.inspect_err(|_| {
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::ControlHandlerFailed(
                    MeshHandlerFailureBoundary::AlpnRead.failure_class(),
                ),
                OperationalAuditContext::new().duration_ms(elapsed_ms_u64(started.elapsed())),
            );
        })?;
        if alpn.as_slice() != ALPN_CONTROL_V2 {
            record_mesh_operational_event(MeshOperationalEvent::ControlAlpnRejected);
            anyhow::bail!("unsupported control-plane ALPN");
        }
        let conn = accepting.await.inspect_err(|_| {
            record_mesh_operational_event_with_context(
                MeshOperationalEvent::ControlHandlerFailed(
                    MeshHandlerFailureBoundary::Handshake.failure_class(),
                ),
                OperationalAuditContext::new().duration_ms(elapsed_ms_u64(started.elapsed())),
            );
        })?;
        let remote = conn.remote_id();
        record_mesh_operational_event_with_context(
            MeshOperationalEvent::ControlConnectionAccepted,
            mesh_peer_operational_context(remote, selected_path_observation(&conn))
                .numeric_summary("protocol_gen", u64::from(NODE_PROTOCOL_GENERATION)),
        );
        self.dispatch_control_streams(conn, remote).await;
        Ok(())
    }

    /// The next stream that says what it carries. Fails only once the
    /// connection is closed: a stream dropped before its type byte says
    /// nothing about the connection, which may be carrying other streams.
    pub(crate) async fn accept_mesh_stream(
        &self,
        conn: &Connection,
        protocol: ControlProtocol,
    ) -> Result<AcceptedMeshStream, ()> {
        let remote = conn.remote_id();
        loop {
            let (send, mut recv) = conn.accept_bi().await.map_err(|error| {
                tracing::info!("Connection to {} closed: {error}", remote.fmt_short());
                self.capture_connection_event(ConnectionCaptureEvent {
                    event: "peer_connection_closed",
                    remote,
                    direction: "unknown",
                    phase: "accept_bi",
                    protocol: Some(protocol),
                    path_type: None,
                    rtt_ms: None,
                    admitted_peer: None,
                    reason: Some("accept_bi_error"),
                });
            })?;
            let mut type_buf = [0u8; 1];
            if !matches!(
                tokio::time::timeout(
                    MESH_STREAM_TYPE_READ_TIMEOUT,
                    recv.read_exact(&mut type_buf),
                )
                .await,
                Ok(Ok(_))
            ) {
                let _ = recv.stop(0u32.into());
                continue;
            }
            return Ok(AcceptedMeshStream {
                remote,
                send,
                recv,
                stream_type: type_buf[0],
            });
        }
    }

    /// Enforce stream permissions and peer admission before dispatching mesh traffic.
    /// Full-model attachments admit only gossip before membership verification
    /// and never accept model-control or plugin streams.
    pub(crate) async fn admitted_mesh_stream(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        stream_type: u8,
        mut send: iroh::endpoint::SendStream,
        mut recv: iroh::endpoint::RecvStream,
    ) -> Option<MeshBiStream> {
        let capture_streams = self.swarm_capture_enabled();
        if self.full_model_only && !super::full_model_attachment_stream(stream_type) {
            self.capture_stream_rejected(remote, stream_type, protocol, "full_model_only");
            let _ = recv.stop(0u32.into());
            let _ = send.reset(0u32.into());
            return None;
        }
        if stream_allowed_before_admission(stream_type, self.trust_policy)
            && (!self.full_model_only || stream_type == STREAM_GOSSIP)
        {
            if capture_streams {
                self.capture_stream_observation(remote, stream_type, protocol, true);
            }
            return Some((send, recv));
        }
        let admitted = {
            let state = self.state.lock().await;
            state.peers.get(&remote).is_some_and(PeerInfo::is_admitted)
        };
        if capture_streams {
            self.capture_stream_observation(remote, stream_type, protocol, admitted);
        }
        if admitted {
            Some((send, recv))
        } else {
            self.capture_stream_rejected(remote, stream_type, protocol, "unadmitted_peer");
            tracing::warn!(
                "Quarantine: stream {:#04x} from unadmitted peer {} rejected — peer must complete gossip first",
                stream_type,
                remote.fmt_short()
            );
            if self.full_model_only {
                let _ = recv.stop(0u32.into());
                let _ = send.reset(0u32.into());
            }
            drop((send, recv));
            None
        }
    }
}
