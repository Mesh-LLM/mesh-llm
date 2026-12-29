use super::*;

impl Node {
    /// Dispatch bi-streams on a connection by type byte
    pub(crate) fn dispatch_streams(
        &self,
        conn: Connection,
        remote: EndpointId,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>> {
        Box::pin(self._dispatch_streams(conn, remote, None))
    }

    pub(crate) async fn dispatch_mesh_stream(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        stream_type: u8,
        send: iroh::endpoint::SendStream,
        recv: iroh::endpoint::RecvStream,
        slot: Option<tokio::sync::OwnedSemaphorePermit>,
    ) -> bool {
        if stream_type == STREAM_TUNNEL {
            return self.forward_tunnel_stream(send, recv).await;
        }

        self.spawn_non_tunnel_mesh_stream(remote, protocol, stream_type, send, recv, slot);
        true
    }

    pub(crate) async fn forward_tunnel_stream(
        &self,
        send: iroh::endpoint::SendStream,
        recv: iroh::endpoint::RecvStream,
    ) -> bool {
        if self.tunnel_tx.send((send, recv)).await.is_err() {
            tracing::warn!("Tunnel receiver dropped");
            return false;
        }
        true
    }

    async fn forward_tunnel_http_stream(
        &self,
        caller: crate::mesh::pre_admission::HttpCaller,
        send: iroh::endpoint::SendStream,
        recv: iroh::endpoint::RecvStream,
    ) -> bool {
        if self
            .tunnel_http_tx
            .send((caller, send, recv))
            .await
            .is_err()
        {
            tracing::warn!("HTTP tunnel receiver dropped");
            return false;
        }
        true
    }

    pub(crate) async fn _dispatch_streams(
        &self,
        conn: Connection,
        remote: EndpointId,
        passive_http: Option<tokio::sync::watch::Sender<usize>>,
    ) {
        let protocol = connection_protocol(&conn);
        let dispatcher_stable_id = conn.stable_id();
        let pre_admission_slots = super::super::pre_admission::PreAdmissionSlots::new();
        let admitted_stream = self.close_when_refused(&conn, remote);
        loop {
            let accepted = match self.accept_mesh_stream(&conn, protocol).await {
                Ok(accepted) => accepted,
                Err(()) => {
                    self.recover_closed_connection(remote, dispatcher_stable_id)
                        .await;
                    break;
                }
            };
            let Some((send, recv)) = self
                .admitted_mesh_stream(
                    accepted.remote,
                    protocol,
                    accepted.stream_type,
                    accepted.send,
                    accepted.recv,
                )
                .await
            else {
                continue;
            };
            // An enforced owner policy lets only gossip in before admission.
            if accepted.stream_type != STREAM_GOSSIP {
                admitted_stream.notify_one();
            }
            if accepted.stream_type == STREAM_TUNNEL_HTTP {
                let caller = crate::mesh::pre_admission::HttpCaller {
                    remote: accepted.remote,
                    activity: passive_http.clone(),
                };
                if !self.forward_tunnel_http_stream(caller, send, recv).await {
                    break;
                }
                continue;
            }
            if accepted.stream_type == STREAM_PEER_LEAVING {
                self.spawn_peer_leaving_stream(accepted.remote, recv, dispatcher_stable_id);
                continue;
            }
            let slot = match pre_admission_slots.claim(accepted.stream_type) {
                super::super::pre_admission::SlotClaim::Unlimited => None,
                super::super::pre_admission::SlotClaim::Granted(permit) => Some(permit),
                super::super::pre_admission::SlotClaim::Full => {
                    tracing::warn!(
                        "Refusing stream {:#04x} from {}: too many handlers of this kind on one connection",
                        accepted.stream_type,
                        accepted.remote.fmt_short()
                    );
                    let (mut send, mut recv) = (send, recv);
                    let _ = recv.stop(0u32.into());
                    let _ = send.reset(0u32.into());
                    continue;
                }
            };
            if !self
                .dispatch_mesh_stream(
                    accepted.remote,
                    protocol,
                    accepted.stream_type,
                    send,
                    recv,
                    slot,
                )
                .await
            {
                break;
            }
        }
    }

    pub(crate) async fn authenticated_peer_path(
        &self,
        remote: EndpointId,
    ) -> Option<SelectedPathObservation> {
        let conn = self.state.lock().await.connections.get(&remote).cloned()?;
        (conn.remote_id() == remote)
            .then(|| selected_path_observation(&conn))
            .flatten()
    }

    pub(crate) async fn remove_connection_if_stable_id(
        &self,
        peer_id: EndpointId,
        conn: &Connection,
    ) -> Option<Connection> {
        let stable_id = conn.stable_id();
        let mut state = self.state.lock().await;
        if state
            .connections
            .get(&peer_id)
            .is_some_and(|current| current.stable_id() == stable_id)
        {
            state.connections.remove(&peer_id)
        } else {
            None
        }
    }
}
