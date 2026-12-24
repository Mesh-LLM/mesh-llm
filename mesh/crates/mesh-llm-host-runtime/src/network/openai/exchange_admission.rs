//! Selected-route plugin admission immediately before each backend attempt.
use super::workload_routing::unambiguous_descriptor_for_request;
use super::{client_stream::ClientStream, transport};
use crate::inference::election::InferenceTarget;
use crate::mesh;
use mesh_llm_plugin::openai_exchange::ReceiptAuditStatus;
use serde_json::json;
use tokio::io::AsyncWriteExt;

pub(super) enum SelectedRouteTarget<'a> {
    Url(&'a str),
    /// A mesh election target. A remote peer additionally publishes its
    /// endpoint id as `target_peer_id`, the gateway-side counterpart of the
    /// serving-side `requested_by_node_id` (same lowercase-hex encoding), so a
    /// plugin can address the selected peer without parsing the `target` label.
    Mesh(&'a InferenceTarget),
}

/// What the `backend_selected` admission hook decided for one candidate.
pub(super) enum SelectedRouteAdmission {
    Proceed {
        receipt_audit_attempt_id: Option<uuid::Uuid>,
    },
    /// A plugin denied this candidate and the caller has another to try. Nothing
    /// was written to the client and the denial's headers were not attached.
    NextCandidate,
    /// The client was already sent the rejection.
    Rejected(transport::RouteDispatchOutcome),
}

/// Admission for a route with no further candidate: any deny is final.
pub(super) async fn admit_selected_route(
    node: &mesh::Node,
    stream: &mut ClientStream,
    request: &transport::BufferedHttpRequest,
    model: Option<&str>,
    provider: &str,
    target: SelectedRouteTarget<'_>,
    attempt: usize,
) -> Option<transport::RouteDispatchOutcome> {
    match admit_selected_candidate(
        node, stream, request, model, provider, target, attempt, false,
    )
    .await
    {
        SelectedRouteAdmission::Rejected(outcome) => Some(outcome),
        SelectedRouteAdmission::Proceed { .. } | SelectedRouteAdmission::NextCandidate => None,
    }
}

/// Admission for one candidate of several. A plain plugin deny (not combined
/// with a required-hook failure) yields [`SelectedRouteAdmission::NextCandidate`]
/// when `more_candidates` is set; the final candidate's deny is sent as usual.
#[allow(clippy::too_many_arguments)]
pub(super) async fn admit_selected_candidate(
    node: &mesh::Node,
    stream: &mut ClientStream,
    request: &transport::BufferedHttpRequest,
    model: Option<&str>,
    provider: &str,
    target: SelectedRouteTarget<'_>,
    attempt: usize,
    more_candidates: bool,
) -> SelectedRouteAdmission {
    let proceed = SelectedRouteAdmission::Proceed {
        receipt_audit_attempt_id: None,
    };
    let Some(manager) = node.plugin_manager().await else {
        return proceed;
    };
    if !manager.has_exchange_hooks().await {
        return proceed;
    }
    let model_descriptor = match (&target, model) {
        (SelectedRouteTarget::Mesh(target), Some(model)) => {
            selected_model_descriptor(node, target, model, &request.client_path).await
        }
        _ => None,
    };
    let mut event = match selected_route_event(
        request,
        model,
        provider,
        target,
        model_descriptor
            .as_ref()
            .map(|descriptor| &descriptor.identity),
        attempt,
    ) {
        Ok(Some(event)) => event,
        Ok(None) => return proceed,
        Err(error) => {
            tracing::warn!(%error, "cannot observe effective OpenAI request entity");
            stream.record_exchange_outcome("internal_hook_failure");
            return SelectedRouteAdmission::Rejected(
                deny_selected_route(
                    stream,
                    503,
                    "OpenAI plugin admission rejected the selected route",
                )
                .await,
            );
        }
    };
    if event.get("target_peer_id").is_some()
        && let Some(descriptor) = &model_descriptor
    {
        let channels: std::collections::BTreeSet<_> = descriptor
            .requires
            .iter()
            .map(|requirement| requirement.channel.as_str())
            .collect();
        event["required_model_channels"] = json!(channels);
    }
    apply_selected_route_policy(&manager, request, stream, event, more_candidates).await
}

/// The identity of `model` on the selected target, as this node knows it: its
/// own descriptor for a local target, the peer's gossiped descriptor for a
/// remote one. A peer descriptor never carries `weights_digest` (gossip strips
/// it; see `protocol/convert.rs`), so a remote target yields at most its
/// canonical ref here. Matches `model` under every name routing accepts for
/// it (the descriptor's `model_name`, then its public model ID) and only the
/// descriptor that serves the endpoint at `path`; with none or several
/// candidates it reports nothing. For a local target the weights digest is
/// kept only if it belongs to the selected runtime instance.
async fn selected_model_descriptor(
    node: &mesh::Node,
    target: &InferenceTarget,
    model: &str,
    path: &str,
) -> Option<mesh::ServedModelDescriptor> {
    let descriptors = match target {
        InferenceTarget::Local(_) => node.served_model_descriptors().await,
        InferenceTarget::Remote(peer_id) => {
            node.peers()
                .await
                .into_iter()
                .find(|peer| peer.id == *peer_id)?
                .served_model_descriptors
        }
        InferenceTarget::None => return None,
    };
    let mut descriptor = unambiguous_descriptor_for_request(model, path, &descriptors)?.clone();
    if let InferenceTarget::Local(port) = target {
        node.scope_weights_digest_to_port(&mut descriptor.identity, *port)
            .await;
    }
    Some(descriptor)
}

#[cfg(test)]
pub(super) async fn selected_model_identity(
    node: &mesh::Node,
    target: &InferenceTarget,
    model: &str,
    path: &str,
) -> Option<mesh::ServedModelIdentity> {
    selected_model_descriptor(node, target, model, path)
        .await
        .map(|descriptor| descriptor.identity)
}

async fn apply_selected_route_policy(
    manager: &crate::plugin::PluginManager,
    request: &transport::BufferedHttpRequest,
    stream: &mut ClientStream,
    event: serde_json::Value,
    more_candidates: bool,
) -> SelectedRouteAdmission {
    let receipt_audit_attempt_id = event["receipt_audit_attempt_id"]
        .as_str()
        .and_then(|id| uuid::Uuid::parse_str(id).ok());
    let peer = event["target_peer_id"].as_str().map(str::to_owned);
    let result = match &request.exchange_observation_id {
        Some(id) => {
            manager
                .selected_exchange_phase_for_candidate(id, event, more_candidates)
                .await
        }
        None => manager.exchange_phase(event).await,
    };
    if more_candidates && result.is_candidate_deny() {
        return SelectedRouteAdmission::NextCandidate;
    }
    add_selected_route_metadata(stream, result.headers.clone());
    // A refused peer was never sent the request, so it served nothing.
    let served_by = peer.as_deref().filter(|_| result.error_status().is_none());
    set_exchange_headers(
        stream,
        &request.request_id.as_uuid().to_string(),
        &request.exchange_id(),
        served_by,
    );
    match result.error_status() {
        Some(status) => {
            let message = result.deny_message(
                crate::network::openai::routing_scope::is_peer_caller(&request.raw),
                "OpenAI plugin admission rejected the selected route",
            );
            SelectedRouteAdmission::Rejected(deny_selected_route(stream, status, message).await)
        }
        None => SelectedRouteAdmission::Proceed {
            receipt_audit_attempt_id,
        },
    }
}

/// Names the exchange a response belongs to and, for a peer, who served it,
/// to the caller. The request log records the exchange id, so the id the caller
/// holds finds its request.
pub(in crate::network::openai) fn set_exchange_headers(
    stream: &mut ClientStream,
    request_id: &str,
    exchange_id: &str,
    peer: Option<&str>,
) {
    // A continuation's head has already been sent.
    if crate::network::openai::response::stream_resume::continuation().is_some() {
        return;
    }
    let mut headers = vec![("X-Exchange-Id", exchange_id.to_owned())];
    headers.extend(peer.map(|peer| ("x-mesh-served-by", peer.to_owned())));
    let named = stream.set_host_response_headers(headers);
    if named && let Some(state) = crate::logging_runtime_state() {
        state.record_sent_exchange_id(request_id, exchange_id);
    }
}

fn selected_route_event(
    request: &transport::BufferedHttpRequest,
    model: Option<&str>,
    provider: &str,
    target: SelectedRouteTarget<'_>,
    model_identity: Option<&mesh::ServedModelIdentity>,
    attempt: usize,
) -> anyhow::Result<Option<serde_json::Value>> {
    let Some(endpoint) = exchange_endpoint(&request.client_path) else {
        return Ok(None);
    };
    let body = request.effective_http_entity()?;
    let mut event = crate::plugin::request_event(
        request.exchange_id(),
        endpoint,
        &request.method,
        &request.client_path,
        &body,
        Default::default(),
        false,
    );
    event["request_id"] = json!(request.request_id.as_uuid().to_string());
    event["phase"] = json!("backend_selected");
    event["observation_point"] = json!("backend_dispatch");
    event["model"] = json!(model);
    event["provider"] = json!(provider);
    event["target"] = json!(public_target(&target));
    if let Some(peer) = target_peer_id(&target) {
        event["target_peer_id"] = json!(peer);
        if request.exchange_observation_id.is_some()
            && request.trust.requires_receipts()
            && request.trust.audits_peers()
        {
            if crate::network::receipt_audit::can_watch_with_host_key(&request.raw) {
                event["receipt_audit"] = json!(ReceiptAuditStatus::Pending);
                event["receipt_audit_attempt_id"] = json!(uuid::Uuid::new_v4().to_string());
            } else {
                // Client supplied its own receipt key (or request is not host-watchable):
                // surface explicit `unverified` so plugins never mistake it for an
                // audited or exempted turn.
                event["receipt_audit"] = json!(ReceiptAuditStatus::Unverified);
            }
        }
    }
    if let Some(identity) = model_identity {
        if let Some(canonical_ref) = &identity.canonical_ref {
            event["model_canonical_ref"] = json!(canonical_ref);
        }
        if let Some(weights_digest) = &identity.weights_digest {
            event["weights_digest"] = json!(weights_digest);
        }
    }
    event["attempt"] = json!(attempt);
    event["effective_request_wire_digest"] = event["request_wire_digest"].take();
    event.as_object_mut().unwrap().remove("request_wire_digest");
    Ok(Some(event))
}

/// Add the plugin's response headers. A continuation writes SSE frames under
/// a head the caller already has: a metadata wrapper would read them as a
/// head to complete and hold them back, so it gets none.
fn add_selected_route_metadata(stream: &mut ClientStream, headers: Vec<(String, String)>) {
    if crate::network::openai::response::stream_resume::continuation().is_some() {
        return;
    }
    if let Err(error) = stream.add_response_metadata(headers) {
        tracing::warn!(%error, "plugin response metadata arrived after headers committed");
    }
}

/// Refuse the selected route. A continuation writes into a stream whose
/// 200 head the caller already has, so a second head would corrupt it: the
/// refusal writes nothing and reports the stream incomplete, and the route
/// loop ends that stream.
async fn deny_selected_route(
    stream: &mut ClientStream,
    status: u16,
    message: &str,
) -> transport::RouteDispatchOutcome {
    if crate::network::openai::response::stream_resume::continuation().is_some() {
        return transport::RouteDispatchOutcome::FailedWithStatus {
            status_code: 200,
            reason: "upstream_stream_incomplete",
        };
    }
    send_selected_route_denial(stream, status, message).await
}

async fn send_selected_route_denial(
    stream: &mut ClientStream,
    status: u16,
    message: &str,
) -> transport::RouteDispatchOutcome {
    let denied = matches!(status, 402 | 403);
    let body = json!({"error":{"message":message,
        "type": if denied { "permission_error" } else { "service_unavailable" },
        "code": if denied { "plugin_policy_denied" } else { "plugin_hook_unavailable" }}})
    .to_string();
    let bytes = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}Connection: close\r\n\r\n{body}",
        match status {
            402 => "Payment Required",
            403 => "Forbidden",
            _ => "Service Unavailable",
        },
        body.len(),
        stream.response_headers()
    );
    match stream.write_all(bytes.as_bytes()).await {
        Ok(()) => transport::RouteDispatchOutcome::admission_rejected(status),
        Err(_) => transport::RouteDispatchOutcome::Dropped("response_write_failed"),
    }
}

/// Lowercase hex of the selected remote peer's endpoint id; absent for a local
/// backend, a URL backend, or a bare label.
fn target_peer_id(target: &SelectedRouteTarget<'_>) -> Option<String> {
    match target {
        SelectedRouteTarget::Mesh(InferenceTarget::Remote(peer)) => {
            Some(hex::encode(peer.as_bytes()))
        }
        _ => None,
    }
}

fn public_target(target: &SelectedRouteTarget<'_>) -> String {
    let target = match target {
        SelectedRouteTarget::Mesh(target) => return format!("{target:?}"),
        SelectedRouteTarget::Url(url) => *url,
    };
    let Ok(url) = reqwest::Url::parse(target) else {
        return "<invalid-url>".to_owned();
    };
    url.origin().ascii_serialization()
}

fn exchange_endpoint(path: &str) -> Option<&'static str> {
    match path.split('?').next() {
        Some("/v1/chat/completions") => Some("chat_completions"),
        Some("/v1/completions") => Some("completions"),
        Some("/v1/responses") => Some("responses"),
        Some("/v1/responses/compact") => Some("responses_compact"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A connected pair: the route's client stream and the caller's end.
    async fn client_pair() -> (ClientStream, tokio::net::TcpStream) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let caller = tokio::net::TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (server, _) = listener.accept().await.unwrap();
        (ClientStream::from(server), caller)
    }

    async fn caller_bytes(stream: ClientStream, mut caller: tokio::net::TcpStream) -> Vec<u8> {
        use tokio::io::AsyncReadExt;
        drop(stream);
        let mut bytes = Vec::new();
        caller.read_to_end(&mut bytes).await.unwrap();
        bytes
    }

    fn begin_continuation() {
        use crate::network::openai::response::stream_resume;
        stream_resume::begin_continuation(stream_resume::StreamContinuation {
            id: None,
            created: None,
            model: None,
            prior_completion_tokens: 2,
            delivered_content: "1\n".into(),
        });
    }

    #[tokio::test]
    async fn the_last_route_names_the_exchange_and_who_served() {
        let head = b"HTTP/1.1 200 OK\r\nx-mesh-served-by: upstream\r\nContent-Length: 0\r\n\r\n";
        for (last, served_by) in [(Some("bb"), "bb"), (None, "upstream")] {
            let (mut stream, caller) = client_pair().await;
            set_exchange_headers(&mut stream, "request", "one", Some("aa"));
            set_exchange_headers(&mut stream, "request", "two", last);
            if last.is_none() {
                set_exchange_headers(&mut stream, "request", "two", Some("aa"));
                stream.drop_host_response_header("x-mesh-served-by");
            }
            stream.write_all(head).await.unwrap();
            // The head is committed: a later route renames nothing.
            set_exchange_headers(&mut stream, "request", "three", Some("cc"));
            stream.flush().await.unwrap();
            let sent = String::from_utf8(caller_bytes(stream, caller).await).unwrap();
            assert!(sent.contains("X-Exchange-Id: two\r\n"), "{sent}");
            assert_eq!(sent.matches("x-mesh-served-by").count(), 1, "{sent}");
            assert!(
                sent.contains(&format!("x-mesh-served-by: {served_by}\r\n")),
                "{sent}"
            );
            assert!(!sent.contains("one") && !sent.contains("three"), "{sent}");
        }
    }

    #[tokio::test]
    async fn a_refused_peer_is_not_named_as_the_server() {
        use crate::plugin::selected_attempt_test_support::{PolicyDeny, denying_policy_manager};
        let manager = denying_policy_manager(PolicyDeny::default()).await;
        let (mut reader, mut writer) = tokio::io::duplex(1024);
        writer.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}").await.unwrap();
        let request = transport::read_http_request(&mut reader).await.unwrap();
        let mut event = selected_route_event(
            &request,
            Some("model"),
            "mesh",
            SelectedRouteTarget::Mesh(&InferenceTarget::Local(1)),
            None,
            1,
        )
        .unwrap()
        .unwrap();
        event["target_peer_id"] = json!("aa");
        let (mut stream, caller) = client_pair().await;
        apply_selected_route_policy(&manager, &request, &mut stream, event, false).await;
        let sent = String::from_utf8(caller_bytes(stream, caller).await).unwrap();
        assert!(sent.starts_with("HTTP/1.1 403"), "{sent}");
        let id = format!("X-Exchange-Id: {}\r\n", request.exchange_id());
        assert!(sent.contains(&id), "{sent}");
        assert!(!sent.contains("x-mesh-served-by"), "{sent}");
    }

    #[tokio::test]
    async fn a_head_is_sent_before_any_body_byte() {
        use tokio::io::AsyncReadExt;

        let head = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n";
        let (mut stream, mut caller) = client_pair().await;
        set_exchange_headers(&mut stream, "request", "one", None);
        stream.write_all(head.as_bytes()).await.unwrap();
        // No flush and no body: the caller already has the whole head.
        let mut sent = Vec::new();
        let wait = std::time::Duration::from_secs(20);
        while !sent.ends_with(b"\r\n\r\n") {
            let mut chunk = [0; 4096];
            let read = tokio::time::timeout(wait, caller.read(&mut chunk));
            let count = read.await.expect("a head").unwrap();
            assert_ne!(count, 0);
            sent.extend_from_slice(&chunk[..count]);
        }
        assert!(
            String::from_utf8(sent)
                .unwrap()
                .contains("X-Exchange-Id: one\r\n")
        );
        stream.write_all(b"ok").await.unwrap();
        assert_eq!(caller_bytes(stream, caller).await, b"ok");
    }

    #[tokio::test]
    async fn a_head_at_the_limit_is_delivered_without_the_exchange_id() {
        // Just inside the limit, then as the relay's own headers leave one
        // that was.
        for size in [64 * 1024 - 16, 64 * 1024 + 52] {
            let start = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nX-Pad: ";
            let head = format!("{start}{}\r\n\r\n", "p".repeat(size - start.len() - 4));
            let (mut stream, caller) = client_pair().await;
            set_exchange_headers(&mut stream, "request", "one", None);
            let read = tokio::spawn(async move {
                let mut caller = caller;
                let mut sent = Vec::new();
                tokio::io::AsyncReadExt::read_to_end(&mut caller, &mut sent)
                    .await
                    .unwrap();
                sent
            });
            stream.write_all(head.as_bytes()).await.unwrap();
            drop(stream);
            assert_eq!(read.await.unwrap(), head.as_bytes(), "{size}");
        }
    }

    #[tokio::test]
    async fn a_continuation_frame_passes_admission_metadata_untouched() {
        use crate::network::openai::response::stream_resume;
        let frame = b"data: {\"choices\":[]}\n\n";
        let (mut stream, caller) = client_pair().await;
        stream_resume::with_stream_resume(async {
            begin_continuation();
            add_selected_route_metadata(&mut stream, vec![("x-plugin".into(), "1".into())]);
            set_exchange_headers(&mut stream, "request", "one", Some("aa"));
            stream.write_all(frame).await.unwrap();
            stream.flush().await.unwrap();
        })
        .await;
        assert_eq!(caller_bytes(stream, caller).await, frame);
    }

    #[tokio::test]
    async fn a_refused_continuation_writes_no_second_response_head() {
        use crate::network::openai::response::stream_resume;
        let (mut stream, caller) = client_pair().await;
        let outcome = stream_resume::with_stream_resume(async {
            begin_continuation();
            deny_selected_route(&mut stream, 403, "denied").await
        })
        .await;
        assert_eq!(
            outcome,
            transport::RouteDispatchOutcome::FailedWithStatus {
                status_code: 200,
                reason: "upstream_stream_incomplete",
            }
        );
        assert!(caller_bytes(stream, caller).await.is_empty());

        // Outside a continuation the caller still gets the refusal.
        let (mut stream, caller) = client_pair().await;
        deny_selected_route(&mut stream, 403, "denied").await;
        assert!(
            caller_bytes(stream, caller)
                .await
                .starts_with(b"HTTP/1.1 403")
        );
    }

    #[tokio::test]
    async fn receipt_audit_selection_needs_a_host_owned_watch() {
        use crate::network::request_trust::RequestTrust;

        let peer = InferenceTarget::Remote(iroh::SecretKey::from_bytes(&[7; 32]).public());
        for (header, expect_pending) in [("", true), ("x-receipt-client-key: external\r\n", false)]
        {
            let (mut reader, mut writer) = tokio::io::duplex(1024);
            let body = r#"{"model":"toy/model"}"#;
            let wire = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{header}Content-Length: {}\r\n\r\n{body}",
                body.len()
            );
            writer.write_all(wire.as_bytes()).await.unwrap();
            let mut request = transport::read_http_request(&mut reader).await.unwrap();
            request.exchange_observation_id = Some("local-observation".into());
            request.trust = RequestTrust::Receipts { audit: true };
            let event = selected_route_event(
                &request,
                Some("toy/model"),
                "mesh",
                SelectedRouteTarget::Mesh(&peer),
                None,
                1,
            )
            .unwrap()
            .unwrap();
            assert_eq!(event["receipt_audit"] == "pending", expect_pending);
            assert_eq!(
                event.get("receipt_audit_attempt_id").is_some(),
                expect_pending
            );
        }
    }

    #[test]
    fn route_metadata_never_exposes_url_credentials() {
        assert_eq!(
            public_target(&SelectedRouteTarget::Url(
                "https://operator:secret@example.com/v1?api_key=secret#private"
            )),
            "https://example.com"
        );
        assert_eq!(
            public_target(&SelectedRouteTarget::Mesh(&InferenceTarget::Local(3131))),
            "Local(3131)"
        );
    }

    /// The `backend_selected` event carries the same exchange id as the
    /// `openai.exchange.v1` events of its dispatch: a node-internal id that no
    /// client header chooses, distinct on each automatic re-pick.
    #[tokio::test]
    async fn selected_event_exchange_id_follows_the_dispatch() {
        let (mut reader, mut writer) = tokio::io::duplex(1024);
        writer.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}").await.unwrap();
        let mut request = transport::read_http_request(&mut reader).await.unwrap();
        let id_of = |request: &transport::BufferedHttpRequest| {
            let event = selected_route_event(
                request,
                Some("model"),
                "mesh",
                SelectedRouteTarget::Mesh(&InferenceTarget::Local(1)),
                None,
                1,
            )
            .unwrap()
            .unwrap();
            event["exchange_id"].as_str().unwrap().to_owned()
        };
        let first = id_of(&request);
        // Same request, same dispatch: every event computes the same id, and
        // it is not the ingress request id.
        assert_eq!(first, id_of(&request));
        assert_eq!(first, request.exchange_id());
        assert_ne!(first, request.request_id.as_uuid().to_string());
        // A re-pick is a new dispatch with its own id.
        request.automatic_repick = 1;
        let second = id_of(&request);
        assert_ne!(second, first);
        assert_eq!(second, request.exchange_id());
        request.automatic_repick = 2;
        assert_ne!(id_of(&request), second);
        // Another request gets another id, and a client-supplied request id
        // does not choose it.
        let (mut reader, mut writer) = tokio::io::duplex(1024);
        writer.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nx-request-id: 00000000-0000-4000-8000-000000000001\r\nContent-Length: 2\r\n\r\n{}").await.unwrap();
        let other = transport::read_http_request(&mut reader).await.unwrap();
        assert_ne!(other.exchange_id(), first);
        assert_ne!(other.exchange_id(), "00000000-0000-4000-8000-000000000001");
    }

    #[tokio::test]
    async fn selected_event_redacts_malformed_urls_and_labels_mesh_targets() {
        let (mut reader, mut writer) = tokio::io::duplex(1024);
        writer.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}").await.unwrap();
        let request = transport::read_http_request(&mut reader).await.unwrap();
        for url in [
            "https://operator:password@example.com:bad/private?api_key=secret#hidden",
            "https://operator:password@[invalid/private?api_key=secret#hidden",
        ] {
            let event = selected_route_event(
                &request,
                Some("model"),
                "plugin",
                SelectedRouteTarget::Url(url),
                None,
                1,
            )
            .unwrap()
            .unwrap();
            assert_eq!(event["phase"], "backend_selected");
            assert_eq!(event["target"], "<invalid-url>");
            let projected = serde_json::to_string(&event).unwrap();
            for sensitive in [
                "operator", "password", "private", "api_key", "secret", "hidden",
            ] {
                assert!(
                    !projected.contains(sensitive),
                    "route event leaked {sensitive}"
                );
            }
        }
        let peer = iroh::SecretKey::from_bytes(&[7; 32]).public();
        for target in [InferenceTarget::Local(3131), InferenceTarget::Remote(peer)] {
            let event = selected_route_event(
                &request,
                None,
                "mesh",
                SelectedRouteTarget::Mesh(&target),
                None,
                2,
            )
            .unwrap()
            .unwrap();
            assert_eq!(event["target"], format!("{target:?}"));
            assert!(event.get("model_canonical_ref").is_none());
            assert!(event.get("weights_digest").is_none());
            // Same encoding as the serving side's `requested_by_node_id`, so one
            // buyer-side key pairs with one seller-side key for the same exchange.
            match target {
                InferenceTarget::Remote(peer) => {
                    assert_eq!(event["target_peer_id"], hex::encode(peer.as_bytes()))
                }
                _ => assert!(event.get("target_peer_id").is_none()),
            }
        }
    }

    #[tokio::test]
    async fn selected_event_names_the_selected_model_where_known() {
        let (mut reader, mut writer) = tokio::io::duplex(1024);
        writer.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}").await.unwrap();
        let request = transport::read_http_request(&mut reader).await.unwrap();
        let target = InferenceTarget::Local(3131);
        let mut identity = mesh::ServedModelIdentity {
            model_name: "model".into(),
            canonical_ref: Some("org/repo@main/model.gguf".into()),
            weights_digest: Some("74a4da8c".into()),
            ..Default::default()
        };
        let event = selected_route_event(
            &request,
            Some("model"),
            "mesh",
            SelectedRouteTarget::Mesh(&target),
            Some(&identity),
            1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(event["model_canonical_ref"], "org/repo@main/model.gguf");
        assert_eq!(event["weights_digest"], "74a4da8c");

        // A peer's gossiped descriptor has no digest: the field is omitted,
        // never filled with a guess.
        identity.weights_digest = None;
        let event = selected_route_event(
            &request,
            Some("model"),
            "mesh",
            SelectedRouteTarget::Mesh(&target),
            Some(&identity),
            1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(event["model_canonical_ref"], "org/repo@main/model.gguf");
        assert!(event.get("weights_digest").is_none());
    }
}

#[cfg(test)]
#[path = "exchange_entity_tests.rs"]
mod entity_tests;
