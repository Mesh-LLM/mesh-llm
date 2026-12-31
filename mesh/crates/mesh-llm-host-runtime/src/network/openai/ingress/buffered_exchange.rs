//! Shared accepted-exchange orchestration for local and tunneled ingress.
use std::io;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mesh_llm_events::audit::AuditEvent;

use super::*;
use crate::network::openai::client_nonce::is_nonce_header;

/// The shortest time between two warnings that the audit log misses entries.
const AUDIT_WARNING_INTERVAL: Duration = Duration::from_secs(60);

static LAST_AUDIT_WARNING: Mutex<Option<Instant>> = Mutex::new(None);

/// Drive one buffered OpenAI-shaped request through every ingress stage in
/// order: control-plane/admission gates, auto-route resolution, mesh routing
/// header enforcement, virtual-model dispatch, and finally `route_request`'s ordinary
/// dispatch. Each stage either hands the stream to the next one or writes a
/// terminal response and returns -- this function owns the single terminal
/// lifecycle event for the request no matter which stage ends it.
///
/// `trust_decided` is what deciding the request's trust policy came to when
/// the request was read (`trust_policy::decide`). A request whose policy
/// this node cannot read is answered before any stage sees it; one on an
/// endpoint its policy does not cover, once the control paths have had it.
#[allow(clippy::cognitive_complexity)]
pub(super) async fn handle_buffered_api_request(
    tcp_stream: ClientStream,
    mut request: proxy::BufferedHttpRequest,
    ctx: ProxyConnectionContext<'_>,
    source_addr: Option<std::net::SocketAddr>,
    ingress_type: crate::runtime::IngressType,
    trust_decided: Result<(), crate::network::request_trust::Unsatisfied>,
) {
    request.parent_exchange_id =
        super::super::nested_inference::consume_parent_exchange(request.request_id);
    let mut lifecycle = attach_ingress_lifecycle(&mut request, source_addr, ingress_type);
    if let Err(rejection) = trust_decided {
        let mut exchange = None;
        return finish_trust_rejection(
            tcp_stream,
            &ctx,
            &request,
            rejection,
            &mut exchange,
            &mut lifecycle,
        )
        .await;
    }

    let tcp_stream =
        match maybe_handle_control_request(tcp_stream, &request, &ctx, lifecycle.route_observer())
            .await
        {
            Ok(outcome) => {
                lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
                return;
            }
            Err(tcp_stream) => tcp_stream,
        };

    if !workload_routing::is_openai_ingress_backend_path(&request.method, &request.client_path) {
        let mut exchange = None;
        return finish_route_not_found(tcp_stream, &ctx, &request, &mut exchange, &mut lifecycle)
            .await;
    }
    // Every inference path below runs under the request's trust policy, so
    // an endpoint the policy does not cover ends here, before invoking
    // exchange plugins or routing.
    if let Some(rejection) = trust_policy::uncovered(&request) {
        let mut exchange = None;
        return finish_trust_rejection(
            tcp_stream,
            &ctx,
            &request,
            rejection,
            &mut exchange,
            &mut lifecycle,
        )
        .await;
    }

    let (tcp_stream, mut exchange) =
        match begin_exchange(tcp_stream, &mut request, &ctx, &mut lifecycle).await {
            Ok(admitted) => admitted,
            Err(()) => return,
        };
    if exchange.is_some() {
        request.mark_raw_lifecycle_owned();
    }

    let callable = callable_models(ctx.route.targets);
    let descriptors = ctx.route.node.all_served_model_descriptors().await;
    if ingress_type != crate::runtime::IngressType::RemoteQuicHttp {
        proxy::rewrite_public_model_alias(&mut request, &callable, &descriptors);
    }

    // Admission applies to inference work after control-path rejection.
    let tcp_stream =
        match admit_buffered_api_request(tcp_stream, &ctx, ingress_type, &lifecycle).await {
            Ok(stream) => stream,
            Err(outcome) => {
                finish_exchange(&mut exchange, outcome).await;
                lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
                return;
            }
        };

    if ingress_type == crate::runtime::IngressType::RemoteQuicHttp {
        let outcome = execution::execute_peer_request(
            tcp_stream,
            &mut request,
            &ctx.route,
            lifecycle.route_observer(),
        )
        .await;
        proxy::release_request_objects(ctx.route.node, &request.request_object_request_ids).await;
        finish_exchange(&mut exchange, outcome).await;
        lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
        return;
    }

    // Retain directive intent before resolution rewrites the concrete body. A
    // request that names no model is routed automatically too, so once a model
    // is chosen for it, it may spill to another model the same way.
    let automatic_single_model = request
        .model_name
        .as_deref()
        .is_none_or(automatic::is_directive);
    let single_model_only = super::super::nested_inference::consume(request.request_id);
    let _selected_specialty_guard =
        super::super::specialist_routing::selected_specialty_guard(request.exchange_seq);
    let decision = match prepare_auto_route_decision_with_mode(
        &mut request,
        &ctx.route,
        &descriptors,
        single_model_only,
    )
    .await
    {
        Ok(decision) => decision,
        Err(rejection) => {
            let outcome = send_auto_route_rejection(
                tcp_stream,
                rejection,
                ctx.route.node,
                &request.request_object_request_ids,
                &request.client_path,
                lifecycle.route_observer(),
            )
            .await;
            finish_exchange(&mut exchange, outcome).await;
            lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
            return;
        }
    };

    let mut routing_model = decision.effective_model.clone();
    let tcp_stream = match enforce_mesh_routing_headers_before_dispatch(
        tcp_stream,
        &request,
        &decision,
        routing_model.as_deref(),
        lifecycle.route_observer(),
    )
    .await
    {
        Ok(stream) => stream,
        Err(outcome) => {
            // A 409 here is a pre-routing rejection (routing headers the
            // dispatch cannot honor); count it like the other pre-routing
            // rejections. 400s are malformed-client errors, not rejections.
            if matches!(outcome, proxy::RouteDispatchOutcome::Responded(409)) {
                super::record_pre_routing_rejection(&ctx.route, routing_model.as_deref(), 409)
                    .await;
            }
            finish_exchange(&mut exchange, outcome).await;
            lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
            return;
        }
    };

    // This dispatch owns the largest route future (plugin execution plus all
    // response adapters). Keep it behind a heap boundary so the inactive
    // virtual-model variant does not inflate every peer-ingress poll frame.
    let tcp_stream = match Box::pin(try_handle_virtual_model_intercept(
        tcp_stream,
        &mut request,
        &ctx,
        &decision,
        lifecycle.route_observer(),
    ))
    .await
    {
        VirtualModelInterceptResult::Handled(outcome) => {
            proxy::record_virtual_model_stream_lifecycle(
                lifecycle.route_observer(),
                routing_model.as_deref().unwrap_or("virtual-model"),
                request.response_adapter,
                outcome,
            );
            finish_exchange(&mut exchange, outcome).await;
            lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
            return;
        }
        VirtualModelInterceptResult::NotVirtual(stream) => stream,
    };

    let outcome = dispatch_resolved_ingress_route(
        tcp_stream,
        &mut request,
        &ctx.route,
        automatic_single_model,
        &mut routing_model,
        decision.required_tokens,
        lifecycle.route_observer(),
    )
    .await;
    audit_model_access(&request, routing_model.as_deref(), outcome);
    proxy::release_request_objects(ctx.route.node, &request.request_object_request_ids).await;
    finish_exchange(&mut exchange, outcome).await;
    lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
}

fn dispatch_resolved_ingress_route(
    tcp_stream: ClientStream,
    request: &mut proxy::BufferedHttpRequest,
    ctx: &IngressRouteContext<'_>,
    automatic_single_model: bool,
    routing_model: &mut Option<String>,
    required_tokens: Option<u32>,
    route_observer: OpenAiRouteObserver<'_>,
) -> impl Future<Output = proxy::RouteDispatchOutcome> {
    use futures_util::future::Either;

    // Construct only the selected route here. Poll it directly so a WebSocket
    // turn need not retain another dispatch frame while relaying responses.
    if automatic_single_model && routing_model.is_some() {
        Either::Left(Box::pin(automatic_dispatch::dispatch(
            tcp_stream,
            request,
            ctx,
            routing_model,
            required_tokens,
            route_observer,
        )))
    } else {
        Either::Right(Box::pin(route_request(
            false,
            tcp_stream,
            request,
            ctx,
            routing_model.as_deref(),
            required_tokens,
            route_observer,
        )))
    }
}

/// Records the routed model's access in the audit log; a tokenize request
/// is not an access.
fn audit_model_access(
    request: &proxy::BufferedHttpRequest,
    routing_model: Option<&str>,
    outcome: proxy::RouteDispatchOutcome,
) {
    if let Some(model) = routing_model
        && !request.is_tokenize_request()
    {
        let mut event =
            audit_events::model_access(None, model, "route", model_access_succeeded(outcome));
        if let Some(cid) = request.correlation_id.as_deref() {
            event = event.with_metadata("request_id", serde_json::Value::String(cid.to_string()));
        }
        record_model_access(event);
    }
}

/// Writes `event` to the audit log. The request was answered already, so a
/// failed write only warns the operator.
fn record_model_access(event: AuditEvent) {
    let Err(error) = emit_audit(event) else {
        return;
    };
    let mut last = LAST_AUDIT_WARNING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    warn_of_failed_audit_write(
        &mut last,
        Instant::now(),
        &error,
        mesh_llm_events::warn_operator,
    );
}

/// Tells the operator of an audit write that failed at `now`, unless a
/// warning went out less than [`AUDIT_WARNING_INTERVAL`] ago. One that
/// `warn` could not deliver does not count.
fn warn_of_failed_audit_write(
    last: &mut Option<Instant>,
    now: Instant,
    error: &io::Error,
    warn: impl FnOnce(String) -> bool,
) {
    if last.is_some_and(|last| now.duration_since(last) < AUDIT_WARNING_INTERVAL) {
        return;
    }
    // the system's own words: the error's text may name the log's path
    let reason = error.raw_os_error().map_or_else(
        || error.kind().to_string(),
        |code| io::Error::from_raw_os_error(code).to_string(),
    );
    if warn(format!(
        "The audit log misses model accesses, because it could not be written: {reason}"
    )) {
        *last = Some(now);
    }
}

/// Answers a request its trust policy stops before any route is chosen, and
/// ends its exchange and lifecycle.
async fn finish_trust_rejection(
    stream: ClientStream,
    ctx: &ProxyConnectionContext<'_>,
    request: &proxy::BufferedHttpRequest,
    rejection: crate::network::request_trust::Unsatisfied,
    exchange: &mut Option<crate::plugin::ExchangeSession>,
    lifecycle: &mut OpenAiLifecycleAttachment,
) {
    let observer = lifecycle.route_observer();
    let outcome =
        trust_routing::reject_unrouted(stream, &ctx.route, request, rejection, observer).await;
    finish_exchange(exchange, outcome).await;
    lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
}

/// Claim the parent at host OpenAI ingress. All downstream dispatch sees
/// only a metadata observer; this scope remains the sole terminal owner.
fn attach_ingress_lifecycle(
    request: &mut proxy::BufferedHttpRequest,
    source_addr: Option<std::net::SocketAddr>,
    ingress_type: crate::runtime::IngressType,
) -> OpenAiLifecycleAttachment {
    let caller_addr = source_addr.map(|addr| addr.to_string());
    let request_metadata =
        crate::logging::RequestSummaryMetadata::from_openai_ingress_path(&request.client_path)
            .with_source(Some(
                if ingress_type == crate::runtime::IngressType::RemoteQuicHttp {
                    "remote_quic_http"
                } else {
                    "direct_http"
                },
            ))
            .with_method(Some(&request.method))
            .with_caller_identity(
                None,
                caller_addr.as_deref(),
                caller_addr.as_ref().map(|_| CallerPathType::LocalHttp),
            );
    let lifecycle = crate::logging_runtime_state()
        .map(|state| state.openai_ingress_attachment(request.request_id, request_metadata))
        .unwrap_or_else(OpenAiLifecycleAttachment::unowned);
    if lifecycle.owns_parent() {
        request.mark_raw_lifecycle_owned();
        if let Some(body) = request.body_bytes.as_deref() {
            lifecycle.capture_request_body(body, request.artifact_request_media_kind());
        }
    }
    lifecycle
}

async fn finish_route_not_found(
    stream: ClientStream,
    ctx: &ProxyConnectionContext<'_>,
    request: &proxy::BufferedHttpRequest,
    exchange: &mut Option<crate::plugin::ExchangeSession>,
    lifecycle: &mut OpenAiLifecycleAttachment,
) {
    proxy::release_request_objects(ctx.route.node, &request.request_object_request_ids).await;
    let outcome = response_outcome(
        404,
        proxy::send_route_not_found_observed(
            stream,
            "route not found on OpenAI ingress",
            lifecycle.route_observer(),
        )
        .await,
    );
    finish_exchange(exchange, outcome).await;
    lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
}

async fn begin_exchange(
    stream: ClientStream,
    request: &mut proxy::BufferedHttpRequest,
    ctx: &ProxyConnectionContext<'_>,
    lifecycle: &mut OpenAiLifecycleAttachment,
) -> Result<(ClientStream, Option<crate::plugin::ExchangeSession>), ()> {
    let endpoint = match request.client_path.split('?').next() {
        Some("/v1/chat/completions") => "chat_completions",
        Some("/v1/completions") => "completions",
        Some("/v1/responses") => "responses",
        Some("/v1/responses/compact") => "responses_compact",
        _ => return Ok((stream, None)),
    };
    let Some(manager) = ctx.route.plugin_manager else {
        return Ok((stream, None));
    };
    if !manager.has_exchange_hooks().await {
        return Ok((stream, None));
    }
    let mut headers = std::collections::BTreeMap::new();
    for line in request.raw.split(|b| *b == b'\n').skip(1) {
        if line == b"\r" || line.is_empty() {
            break;
        }
        if let Ok(line) = std::str::from_utf8(line)
            && let Some((name, value)) = line.split_once(':')
            && mesh_llm_config::safe_exchange_header(name)
            && !is_nonce_header(name)
        {
            headers.insert(name.to_ascii_lowercase(), value.trim().to_owned());
        }
    }
    for (name, value) in request.client_nonce.headers() {
        headers.insert(name.to_owned(), value.to_owned());
    }
    let mut event = crate::plugin::request_event(
        request.request_id.as_uuid().to_string(),
        endpoint,
        &request.method,
        &request.client_path,
        request.body_bytes.as_deref().unwrap_or_default(),
        headers,
        ctx.route.requested_by_node_id.is_some(),
    );
    // `request_event` names the exchange after its argument; the exchange id is
    // the node-internal one, and `request_id` stays the ingress request id.
    event["exchange_id"] = serde_json::json!(request.exchange_id());
    event["node_endpoint_id"] = serde_json::json!(ctx.route.node.id().to_string());
    if let Some(peer) = ctx.route.requested_by_node_id.as_deref() {
        // The QUIC-authenticated mesh peer that sent this request, lowercase
        // hex — the identity a gate plugin keys its own per-peer state on at
        // admission time. Same name and value as the host-served terminal's
        // `serving_provenance.requested_by_node_id`, so one key pairs the two
        // phases. Never an HTTP header: it comes from the tunnel connection's
        // `remote_id()`, so nothing the request carries can set or spoof it.
        event["requested_by_node_id"] = serde_json::json!(peer);
    }
    event["emission_boundary"] = serde_json::json!("socket_write_accept");
    event["dispatch_path"] = serde_json::json!(if ctx.route.requested_by_node_id.is_some() {
        "remote_mesh"
    } else {
        "raw_proxy"
    });
    let (mut session, result) = crate::plugin::ExchangeSession::begin(manager, event).await;
    request.exchange_observation_id = Some(session.observation_id().to_owned());
    let caller_is_peer = crate::network::openai::routing_scope::is_peer_caller(&request.raw);
    if caller_is_peer {
        session.mark_peer_caller();
    }
    let mut stream = stream
        .with_wire_bytes_observer(session.observer())
        .with_response_metadata(result.headers.clone());
    // A refusal from here on can still be matched to this exchange. A later
    // route overwrites the id with that of the dispatch that serves.
    crate::network::openai::exchange_admission::set_exchange_headers(
        &mut stream,
        &request.request_id.as_uuid().to_string(),
        &request.exchange_id(),
    );
    if let Some(status) = result.error_status() {
        let written = proxy::send_plugin_denial_observed(
            stream,
            status,
            result.deny_message(
                caller_is_peer,
                "OpenAI plugin admission rejected the exchange",
            ),
            lifecycle.route_observer(),
        )
        .await;
        proxy::release_request_objects(ctx.route.node, &request.request_object_request_ids).await;
        let outcome = rejection_delivery_outcome(status, written);
        if matches!(outcome, proxy::RouteDispatchOutcome::Dropped(_)) {
            session.observer().execution_outcome("client_cancelled");
        }
        session.finish(exchange_outcome(outcome)).await;
        lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
        return Err(());
    }
    Ok((stream, Some(session)))
}

fn rejection_delivery_outcome(
    status: u16,
    written: std::io::Result<()>,
) -> proxy::RouteDispatchOutcome {
    if written.is_err() {
        proxy::RouteDispatchOutcome::Dropped("plugin_admission_response_write_failed")
    } else {
        proxy::RouteDispatchOutcome::admission_rejected(status)
    }
}

async fn finish_exchange(
    session: &mut Option<crate::plugin::ExchangeSession>,
    outcome: proxy::RouteDispatchOutcome,
) {
    let Some(session) = session else { return };
    if let proxy::RouteDispatchOutcome::RespondedWithUsage { usage, .. } = outcome {
        session.record_usage(serde_json::json!(usage));
    }
    session.finish(exchange_outcome(outcome)).await;
}

fn exchange_outcome(outcome: proxy::RouteDispatchOutcome) -> &'static str {
    match outcome {
        proxy::RouteDispatchOutcome::PolicyDenied { .. } => "policy_denied",
        proxy::RouteDispatchOutcome::RequiredHookFailed => "internal_hook_failure",
        proxy::RouteDispatchOutcome::Responded(200..=299)
        | proxy::RouteDispatchOutcome::RespondedWithUsage {
            status_code: 200..=299,
            ..
        }
        | proxy::RouteDispatchOutcome::RespondedWithDigests {
            status_code: 200..=299,
            ..
        } => "completed",
        proxy::RouteDispatchOutcome::Responded(400..=499)
        | proxy::RouteDispatchOutcome::RespondedWithUsage {
            status_code: 400..=499,
            ..
        }
        | proxy::RouteDispatchOutcome::RespondedWithDigests {
            status_code: 400..=499,
            ..
        } => "request_invalid",
        proxy::RouteDispatchOutcome::Responded(504)
        | proxy::RouteDispatchOutcome::RespondedWithUsage {
            status_code: 504, ..
        }
        | proxy::RouteDispatchOutcome::RespondedWithDigests {
            status_code: 504, ..
        }
        | proxy::RouteDispatchOutcome::FailedWithStatus {
            reason: "timeout", ..
        } => "timed_out",
        proxy::RouteDispatchOutcome::Dropped(_) => "client_cancelled",
        proxy::RouteDispatchOutcome::Failed("timeout") => "timed_out",
        // A stream whose backend sent an error frame after the 200 head
        // (`CommittedStreamFailureCause::BackendError`): the backend failed,
        // the transport did not.
        proxy::RouteDispatchOutcome::FailedWithStatus {
            reason: "upstream_stream_error",
            ..
        } => "backend_error",
        proxy::RouteDispatchOutcome::Failed(_)
        | proxy::RouteDispatchOutcome::FailedWithStatus { .. } => "transport_error",
        _ => "backend_error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An audit log no entry can be written to.
    struct UnwritableAudit;

    impl mesh_llm_events::audit::AuditSink for UnwritableAudit {
        fn emit_audit(&self, _: &AuditEvent) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cannot open /home/someone/audit.log",
            ))
        }

        fn flush(
            &self,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<()>> + Send + '_>>
        {
            Box::pin(async { Ok(()) })
        }
    }

    #[derive(Default)]
    struct AuditWarnings(Mutex<Vec<String>>);

    impl mesh_llm_events::OutputSink for AuditWarnings {
        fn emit_event(&self, event: OutputEvent) -> io::Result<()> {
            // other tests of this process may emit events meanwhile
            if let OutputEvent::Warning { message, .. } = event
                && message.contains("audit log")
            {
                self.0.lock().unwrap().push(message);
            }
            Ok(())
        }
    }

    struct SinksReset;

    impl Drop for SinksReset {
        fn drop(&mut self) {
            mesh_llm_events::audit::clear_audit_sink();
            mesh_llm_events::clear_output_sink();
        }
    }

    #[test]
    #[serial_test::serial]
    fn failed_audit_writes_warn_the_operator_once() {
        let _reset = SinksReset;
        let warnings = std::sync::Arc::new(AuditWarnings::default());
        mesh_llm_events::set_output_sink(warnings.clone());
        *LAST_AUDIT_WARNING.lock().unwrap() = None;
        mesh_llm_events::audit::set_audit_sink(std::sync::Arc::new(UnwritableAudit));

        for _ in 0..3 {
            record_model_access(audit_events::model_access(None, "m", "route", true));
        }

        assert_eq!(
            *warnings.0.lock().unwrap(),
            [
                "The audit log misses model accesses, because it could not be written: permission denied"
            ]
        );
    }

    #[test]
    fn an_audit_write_warning_waits_for_its_interval() {
        let start = Instant::now();
        let error = io::Error::from(io::ErrorKind::StorageFull);
        let mut last = None;
        let mut warn_after = |after: Duration, delivered: bool| {
            let mut warned = false;
            warn_of_failed_audit_write(&mut last, start + after, &error, |_| {
                warned = true;
                delivered
            });
            warned
        };
        // a warning that was not delivered does not start the interval
        assert!(warn_after(Duration::ZERO, false));
        let mut warned = |after| warn_after(after, true);
        assert!(warned(Duration::ZERO));
        assert!(!warned(AUDIT_WARNING_INTERVAL - Duration::from_millis(1)));
        assert!(warned(AUDIT_WARNING_INTERVAL));
        assert!(!warned(AUDIT_WARNING_INTERVAL + Duration::from_millis(1)));
    }

    #[tokio::test]
    async fn failed_admission_error_write_records_one_dropped_core_terminal() {
        use crate::logging::{LoggingService, RawMeshLifecycleOwners, RawMeshRequestLifecycle};
        use std::sync::Arc;
        use tokio::{
            io::AsyncWriteExt,
            net::{TcpListener, TcpStream},
        };
        for denied in [false, true] {
            let service = Arc::new(LoggingService::new_disabled(Default::default()));
            let request_id = skippy_inference_api::generate_request_id();
            let parent = RawMeshRequestLifecycle::register(
                service.clone(),
                Arc::new(RawMeshLifecycleOwners::default()),
                request_id,
            )
            .unwrap();
            let mut lifecycle = OpenAiLifecycleAttachment::new(Some(parent));
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let _client = TcpStream::connect(listener.local_addr().unwrap())
                .await
                .unwrap();
            let (mut stream, _) = listener.accept().await.unwrap();
            stream.shutdown().await.unwrap();
            let status = if denied { 403 } else { 503 };
            let written = proxy::send_error_observed(
                stream.into(),
                status,
                "rejected",
                lifecycle.route_observer(),
            )
            .await;
            assert!(
                written.is_err(),
                "locally shut down socket cannot deliver denial"
            );
            let outcome = rejection_delivery_outcome(status, written);
            assert_eq!(exchange_outcome(outcome), "client_cancelled");
            lifecycle.terminal(terminal_outcome_for_dispatch(outcome));
            drop(lifecycle);
            let records = service.bus_ref().replay_window().records;
            assert_eq!(
                records
                    .iter()
                    .filter(|record| record.entry.payload.contains("\"type\":\"dropped\""))
                    .count(),
                1
            );
            assert!(records.iter().all(|record| {
                !record.entry.payload.contains("\"type\":\"rejected\"")
                    && !record.entry.payload.contains("\"type\":\"failed\"")
            }));
        }
    }
    #[test]
    fn enriched_error_responses_preserve_validation_and_timeout_outcomes() {
        for (status, expected) in [
            (400, "request_invalid"),
            (422, "request_invalid"),
            (500, "backend_error"),
            (504, "timed_out"),
        ] {
            for outcome in [
                proxy::RouteDispatchOutcome::Responded(status),
                proxy::RouteDispatchOutcome::RespondedWithDigests {
                    status_code: status,
                    output_digests: Default::default(),
                },
                proxy::RouteDispatchOutcome::RespondedWithUsage {
                    status_code: status,
                    usage: Default::default(),
                    output_digests: Default::default(),
                },
            ] {
                assert_eq!(exchange_outcome(outcome), expected);
            }
        }
        assert_eq!(
            exchange_outcome(proxy::RouteDispatchOutcome::FailedWithStatus {
                status_code: 504,
                reason: "timeout"
            }),
            "timed_out"
        );
        // A committed stream is never "completed" once it failed, whatever
        // its 200 head said; an explicit backend error keeps its own label.
        assert_eq!(
            exchange_outcome(proxy::RouteDispatchOutcome::FailedWithStatus {
                status_code: 200,
                reason: "upstream_stream_error"
            }),
            "backend_error"
        );
        assert_eq!(
            exchange_outcome(proxy::RouteDispatchOutcome::FailedWithStatus {
                status_code: 200,
                reason: "upstream_stream_incomplete"
            }),
            "transport_error"
        );
    }
}
