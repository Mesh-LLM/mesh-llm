//! Authenticated, bounded forwarding for local provider requests.
use super::*;
use crate::plugin::{BoundCallContext, CALL_DEADLINE};
use mesh_llm_plugin::operation_approval::{self, BoundOperationRequestV2};
use mesh_llm_plugin::operation_binding::{BoundOperationRequest, BoundOperationResponse};

pub(super) fn forward(
    caller: String,
    request_id: u64,
    request: proto::RpcRequest,
    peer: super::PluginRequestPeer,
    mesh_tx: mpsc::Sender<PluginMeshEvent>,
    outbound: mpsc::Sender<proto::Envelope>,
    capacity: Arc<tokio::sync::Semaphore>,
) {
    let Ok(permit) = capacity.try_acquire_owned() else {
        // Reject synchronously rather than spawning an unbounded refusal task.
        let response = BoundOperationResponse::NotDispatched {
            reason: "caller capacity exhausted".into(),
        };
        let _ = outbound.try_send(proto::Envelope {
            protocol_version: PROTOCOL_VERSION,
            plugin_id: caller,
            request_id,
            payload: Some(proto::envelope::Payload::RpcResponse(proto::RpcResponse {
                result_json: serde_json::to_string(&response).expect("serializable response"),
            })),
        });
        return;
    };
    tokio::spawn(async move {
        let _permit = permit;
        let response = dispatch(&caller, request, peer, mesh_tx).await;
        let payload = proto::envelope::Payload::RpcResponse(proto::RpcResponse {
            result_json: serde_json::to_string(&response).expect("serializable binding response"),
        });
        let _ = tokio::time::timeout(
            Duration::from_secs(1),
            outbound.send(proto::Envelope {
                protocol_version: PROTOCOL_VERSION,
                plugin_id: caller,
                request_id,
                payload: Some(payload),
            }),
        )
        .await;
    });
}

async fn dispatch(
    caller: &str,
    request: proto::RpcRequest,
    peer: super::PluginRequestPeer,
    mesh_tx: mpsc::Sender<PluginMeshEvent>,
) -> BoundOperationResponse {
    let denied = |reason: &str| BoundOperationResponse::NotDispatched {
        reason: reason.into(),
    };
    if !peer.authenticated
        || !peer
            .runtime
            .lock()
            .await
            .as_ref()
            .is_some_and(|runtime| runtime.generation == peer.generation)
    {
        return denied("authenticated current connection required");
    }
    if request.params_json.len() > 131_072 {
        return denied("binding request exceeds bound");
    }
    // The deadline starts before the request is queued, so a late dispatch
    // cannot outlive this caller's wait below.
    let Some((request, context)) = parse(&request) else {
        return denied("invalid binding request");
    };
    let (response_tx, response_rx) = oneshot::channel();
    // try_send bounds admission without occupying the connection reader.
    if mesh_tx
        .try_send(PluginMeshEvent::BoundOperation {
            plugin_id: caller.into(),
            generation: peer.generation,
            request,
            context,
            response_tx,
        })
        .is_err()
    {
        return denied("host queue unavailable");
    }
    // Longer than the host's own deadline, so this side gives up second.
    match tokio::time::timeout(CALL_DEADLINE + Duration::from_secs(2), response_rx).await {
        Ok(Ok(response)) => response,
        _ => BoundOperationResponse::Uncertain {
            reason: "host response unavailable".into(),
        },
    }
}

/// The bound call and what it carries, from either method.
fn parse(request: &proto::RpcRequest) -> Option<(BoundOperationRequest, BoundCallContext)> {
    let mut context = BoundCallContext::starting_now();
    if request.method != operation_approval::METHOD {
        return Some((serde_json::from_str(&request.params_json).ok()?, context));
    }
    let wrapped: BoundOperationRequestV2 = serde_json::from_str(&request.params_json).ok()?;
    context.request_id = wrapped.request_id;
    context.exchange_id = wrapped.exchange_id;
    Some((wrapped.request, context))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_method_reads_only_its_own_shape() {
        let plain = r#"{"binding":"wallet","handle":null}"#;
        let wrapped = r#"{"request":{"binding":"wallet","handle":null},"request_id":"r1","exchange_id":"x1"}"#;
        let call = |method: &str, params: &str| {
            parse(&proto::RpcRequest {
                method: method.into(),
                params_json: params.into(),
                invocation_id: None,
            })
        };
        let v1 = mesh_llm_plugin::operation_binding::METHOD;
        let (request, context) = call(v1, plain).unwrap();
        assert_eq!(request.binding, "wallet");
        assert_eq!((context.request_id, context.exchange_id), (None, None));
        let (request, context) = call(operation_approval::METHOD, wrapped).unwrap();
        assert_eq!(request.binding, "wallet");
        assert_eq!(context.request_id.as_deref(), Some("r1"));
        assert_eq!(context.exchange_id.as_deref(), Some("x1"));
        assert!(!context.expired());
        assert!(call(v1, wrapped).is_none());
        assert!(call(operation_approval::METHOD, plain).is_none());
    }
}
