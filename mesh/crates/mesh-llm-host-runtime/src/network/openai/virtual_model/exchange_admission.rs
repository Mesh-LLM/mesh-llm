//! Admission of the final JSON invocation before the virtual backend runs.
use super::*;
use crate::network::openai::response::prepared_dispatch::{PreparedSubdispatch, admit};

pub(super) fn prepare_invocation(
    request: serde_json::Value,
    candidates: Vec<VirtualModelCandidate>,
    response_adapter: proxy::ResponseAdapter,
) -> Result<(String, bool), String> {
    let requests_stream = request
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let invocation = VirtualModelInvocation {
        request,
        candidates,
        response_adapter: format!("{response_adapter:?}"),
    };
    serde_json::to_string(&invocation)
        .map(|encoded| (encoded, requests_stream))
        .map_err(|error| format!("failed to encode virtual model request: {error}"))
}

pub(super) async fn admit_invocation(
    node: &mesh::Node,
    mut stream: ClientStream,
    dispatch: PreparedSubdispatch<'_>,
    route_observer: OpenAiRouteObserver<'_>,
    caller_is_peer: bool,
) -> Result<ClientStream, Box<proxy::RouteDispatchOutcome>> {
    if crate::network::openai::response::prepared_dispatch::outputs_images(node, dispatch.model)
        .await
    {
        let _ = stream.require_image_safety(
            crate::network::openai::client_stream::ImageResponseSafetyPlan {
                guard_plugins: Vec::new(),
            },
        );
        let written = proxy::send_error_observed(
            stream,
            503,
            crate::network::openai::response::prepared_dispatch::IMAGE_SAFETY_UNSUPPORTED_DISPATCH,
            route_observer,
        )
        .await;
        return Err(Box::new(if written.is_err() {
            proxy::RouteDispatchOutcome::Dropped("virtual_model_response_write_failed")
        } else {
            proxy::RouteDispatchOutcome::Responded(503)
        }));
    }
    if let Some(result) = admit(node, dispatch).await {
        let _ = stream.add_response_metadata(result.headers.clone());
        if let Some(status) = result.error_status() {
            let message = result.deny_message(
                caller_is_peer,
                "OpenAI plugin policy rejected virtual model dispatch",
            );
            let written =
                proxy::send_plugin_denial_observed(stream, status, message, route_observer).await;
            return Err(Box::new(if written.is_err() {
                proxy::RouteDispatchOutcome::Dropped("virtual_model_response_write_failed")
            } else {
                proxy::RouteDispatchOutcome::admission_rejected(status)
            }));
        }
    }
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::selected_attempt_test_support::{PolicyDeny, denying_policy_manager};
    use serde_json::Value;
    use tokio::io::AsyncReadExt;

    async fn rejection(
        status: Option<u16>,
        reason: Option<&str>,
        caller_is_peer: bool,
    ) -> (String, Value) {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .unwrap();
        let deny = PolicyDeny {
            status,
            reason: reason.map(str::to_owned),
            ..Default::default()
        };
        node.set_plugin_manager(denying_policy_manager(deny).await)
            .await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let client = tokio::spawn(async move {
            let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).await.unwrap();
            response
        });
        let (downstream, _) = listener.accept().await.unwrap();
        let dispatch = PreparedSubdispatch {
            observation_id: None,
            exchange_id: "deny-test".into(),
            request_id: "deny-request".into(),
            bytes: br#"{"request":{"model":"virtual-model","messages":[]}}"#,
            client_path: "/v1/chat/completions",
            encoding: "plugin_invocation_json",
            model: "virtual-model",
            provider: "virtual_model",
            target: "author-plugin",
            attempt: 1,
        };
        let outcome = admit_invocation(
            &node,
            downstream.into(),
            dispatch,
            OpenAiRouteObserver::default(),
            caller_is_peer,
        )
        .await;
        assert!(outcome.is_err(), "the dispatch is refused");
        let response = tokio::time::timeout(std::time::Duration::from_secs(20), client)
            .await
            .expect("an answer")
            .unwrap();
        let (head, body) = response.split_once("\r\n\r\n").expect("a body");
        let result = (
            head.to_owned(),
            serde_json::from_str(body).expect("a JSON body"),
        );
        node.endpoint.close().await;
        result
    }

    #[tokio::test]
    async fn a_virtual_model_deny_says_why_in_both_statuses() {
        for (status, line) in [(None, "HTTP/1.1 403"), (Some(402), "HTTP/1.1 402")] {
            for (reason, message) in [
                (Some("over your ceiling"), "over your ceiling"),
                (None, "OpenAI plugin policy rejected virtual model dispatch"),
            ] {
                let (head, body) = rejection(status, reason, false).await;
                assert!(head.starts_with(line), "got: {head}");
                assert_eq!(body["error"]["message"], message);
                assert_eq!(body["error"]["type"], "permission_error");
                assert_eq!(body["error"]["code"], "plugin_policy_denied");
            }
        }
    }

    #[tokio::test]
    async fn a_virtual_model_deny_keeps_the_reason_from_a_peer_with_no_session() {
        let (_, body) = rejection(None, Some("over your ceiling"), true).await;
        assert_eq!(
            body["error"]["message"],
            "OpenAI plugin policy rejected virtual model dispatch"
        );
    }
}
