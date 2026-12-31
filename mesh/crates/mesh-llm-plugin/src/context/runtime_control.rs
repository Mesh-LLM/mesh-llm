use super::{
    PendingHostResponseGuard, PluginContext, insert_pending_host_response, next_host_request_id,
};
use crate::proto;
use anyhow::{Result, bail};
use tokio::sync::oneshot;

/// How long [`PluginContext::request_runtime_control`] waits for the host. A
/// configuration apply can outlast a model-intent write, so this is generous;
/// it only catches a host that never replies.
const RUNTIME_CONTROL_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

impl PluginContext<'_> {
    /// Ask the host to perform a privileged operation on this node's behalf:
    /// read or apply the configuration, rescan the model inventory, submit a
    /// model lifecycle intent, or control the disk prompt cache. See
    /// [`crate::host_capabilities::RUNTIME_CONTROL`].
    ///
    /// The host binds the request to the plugin it installed, not to a caller
    /// inside it, so the plugin owns its own authorization; the host keeps the
    /// invariants (configuration validation and revision CAS, credential
    /// redaction, command-approval diffing). Fails at once, without sending
    /// anything, if the host does not list `runtime_control.v1`, and refuses a
    /// plugin whose own manifest does not declare it. Otherwise fails if the
    /// host has not answered within 60 seconds.
    pub async fn request_runtime_control(
        &mut self,
        request: proto::RuntimeControlRequest,
    ) -> Result<proto::RuntimeControlResponse> {
        self.request_runtime_control_within(request, RUNTIME_CONTROL_REQUEST_TIMEOUT)
            .await
    }

    async fn request_runtime_control_within(
        &mut self,
        request: proto::RuntimeControlRequest,
        timeout: std::time::Duration,
    ) -> Result<proto::RuntimeControlResponse> {
        if !self.host_supports(crate::host_capabilities::RUNTIME_CONTROL) {
            bail!(
                "runtime control is unsupported by this host: it does not list the `{}` capability",
                crate::host_capabilities::RUNTIME_CONTROL
            );
        }
        let request_id = next_host_request_id();
        let (tx, rx) = oneshot::channel();
        insert_pending_host_response(&self.pending_host_responses, request_id, tx);
        let mut pending_guard =
            PendingHostResponseGuard::new(request_id, self.pending_host_responses.clone());

        let Ok(response) = tokio::time::timeout(timeout, async {
            self.send_payload(
                proto::envelope::Payload::RuntimeControlRequest(request),
                request_id,
            )
            .await?;
            rx.await?
        })
        .await
        else {
            bail!("runtime control request: the host did not answer within {timeout:?}");
        };
        let response = response?;
        pending_guard.disarm();
        match response.payload {
            Some(proto::envelope::Payload::RuntimeControlResponse(response)) => Ok(response),
            Some(proto::envelope::Payload::ErrorResponse(error)) => bail!(error.message),
            _ => bail!("Host returned an unexpected runtime control response"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{remove_pending_host_response, tests::context};
    use super::*;
    #[tokio::test]
    async fn a_runtime_control_request_to_an_older_host_fails_at_once() {
        let (mut context, mut outbound_rx, pending) = context(&[]);
        let error = context
            .request_runtime_control(proto::RuntimeControlRequest::default())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("unsupported by this host"),
            "{error}"
        );
        assert!(outbound_rx.try_recv().is_err(), "nothing was sent");
        assert!(pending.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn runtime_control_deadline_includes_the_outbound_queue() {
        let (mut context, mut outbound, pending) =
            context(&[crate::host_capabilities::RUNTIME_CONTROL]);
        while context.outbound_tx.capacity() > 0 {
            context
                .outbound_tx
                .try_send(proto::Envelope::default())
                .unwrap();
        }
        let error = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            context.request_runtime_control_within(
                proto::RuntimeControlRequest::default(),
                std::time::Duration::from_millis(20),
            ),
        )
        .await
        .expect("queueing must be bounded")
        .unwrap_err();
        assert!(error.to_string().contains("did not answer"), "{error}");
        assert!(pending.lock().unwrap().is_empty());
        while let Ok(frame) = outbound.try_recv() {
            assert!(frame.payload.is_none());
        }
    }

    #[tokio::test]
    async fn a_runtime_control_request_the_host_never_answers_times_out() {
        let (mut context, mut outbound_rx, pending) =
            context(&[crate::host_capabilities::RUNTIME_CONTROL]);
        let error = context
            .request_runtime_control_within(
                proto::RuntimeControlRequest::default(),
                std::time::Duration::from_millis(20),
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("did not answer"), "{error}");
        let sent = outbound_rx.try_recv().expect("the request was sent");
        assert!(matches!(
            sent.payload,
            Some(proto::envelope::Payload::RuntimeControlRequest(_))
        ));
        assert!(
            pending.lock().unwrap().is_empty(),
            "a timed-out request leaves nothing pending"
        );
    }

    #[tokio::test]
    async fn a_runtime_control_request_returns_the_host_answer() {
        let (mut context, mut outbound_rx, pending) =
            context(&[crate::host_capabilities::RUNTIME_CONTROL]);
        let host = tokio::spawn(async move {
            let request = outbound_rx.recv().await.unwrap();
            assert!(matches!(
                request.payload,
                Some(proto::envelope::Payload::RuntimeControlRequest(_))
            ));
            let sender = remove_pending_host_response(&pending, request.request_id).unwrap();
            sender
                .send(Ok(proto::Envelope {
                    request_id: request.request_id,
                    payload: Some(proto::envelope::Payload::RuntimeControlResponse(
                        proto::RuntimeControlResponse {
                            status: 409,
                            body_json: r#"{"error":"revision changed"}"#.into(),
                        },
                    )),
                    ..Default::default()
                }))
                .unwrap();
        });
        let response = context
            .request_runtime_control(proto::RuntimeControlRequest::default())
            .await
            .unwrap();
        assert_eq!(response.status, 409);
        assert!(response.body_json.contains("revision changed"));
        host.await.unwrap();
    }
}
