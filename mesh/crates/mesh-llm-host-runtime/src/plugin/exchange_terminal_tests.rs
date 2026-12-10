//! Receipt completion gates the final cancellation snapshot.
use super::*;
use crate::network::receipt_audit::{NoAuditReason, PeerAction};
use crate::plugin::{
    config::{PluginHostMode, ResolvedPlugins},
    transport::LocalStream,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test]
async fn drop_terminal_uses_final_receipt_and_late_emission_state() {
    let (mesh_tx, _mesh_rx) = tokio::sync::mpsc::channel(4);
    let manager = PluginManager::start(
        &ResolvedPlugins {
            externals: Vec::new(),
            inactive: Vec::new(),
        },
        PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
    )
    .await
    .unwrap();
    let event = request_event(
        "fixture".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        b"{}",
        Default::default(),
        false,
    );
    let (mut session, _) = ExchangeSession::begin(&manager, event).await;
    let (stream, mut receiver) = tokio::io::duplex(1024);
    let grant = OpenAiExchangeGrant {
        max_body_bytes: 1024,
        max_queue_bytes: 1024,
        ..Default::default()
    };
    session.emission.lock().unwrap().copies =
        crate::plugin::exchange_streams::ResponseCopies::for_test_stream(
            LocalStream::Memory(stream),
            &grant,
            manager.exchange_grant_revision("observer"),
        );
    let emission = session.emission.clone();
    let observer = EmissionObserver(emission);
    assert!(observer.try_chunk(0, b"abc"));
    let (eof_tx, eof_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let peer = tokio::spawn(async move {
        let mut received = Vec::new();
        receiver.read_to_end(&mut received).await.unwrap();
        assert_eq!(received, b"abc");
        eof_tx.send(()).unwrap();
        release_rx.await.unwrap();
        receiver
            .write_all(b"{\"sha256\":\"wrong\",\"byte_count\":3}\n")
            .await
            .unwrap();
        receiver.shutdown().await.unwrap();
    });
    // Transfer exactly as Drop does, with no final commitment available yet.
    session.finished = true;
    let mut owner = session.terminal_owner();
    assert!(owner.terminal_event("client_cancelled")["response_wire_commitment"].is_null());
    drop(session);
    let terminal =
        tokio::spawn(async move { owner.final_terminal_event("client_cancelled").await });
    eof_rx.await.unwrap();
    let mut prefix = commit_wire_bytes(b"abc");
    prefix.incomplete = Some(skippy_inference_api::wire_bytes::WireBytesIncomplete::Cancelled);
    observer.finish(prefix);
    release_tx.send(()).unwrap();
    let terminal = terminal.await.unwrap();
    assert_eq!(terminal["execution_outcome"], "client_cancelled");
    assert_eq!(terminal["response_wire_commitment"]["byte_count"], 3);
    assert_eq!(
        terminal["response_wire_commitment"]["sha256"],
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(terminal["any_response_bytes_emitted"], true);
    assert_eq!(terminal["evidence_unavailable"], true);
    assert_eq!(terminal["evidence_complete"], false);
    assert_eq!(terminal["observer_response_delivery"]["observer"], false);
    peer.await.unwrap();
    manager.shutdown().await;
}

#[tokio::test]
async fn failed_denial_write_terminal_preserves_route_cancellation_without_manual_override() {
    use crate::network::{openai::client_stream::ClientStream, proxy::send_error_observed};
    use tokio::net::{TcpListener, TcpStream};
    for denied in [false, true] {
        let (tx, _rx) = tokio::sync::mpsc::channel(4);
        let manager = PluginManager::start(
            &ResolvedPlugins {
                externals: Vec::new(),
                inactive: Vec::new(),
            },
            PluginHostMode {
                mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
            },
            tx,
        )
        .await
        .unwrap();
        let (mut session, _) = ExchangeSession::begin(
            &manager,
            request_event(
                "failed-denial".into(),
                "chat_completions",
                "POST",
                "/v1/chat/completions",
                b"{}",
                Default::default(),
                false,
            ),
        )
        .await;
        {
            let mut emission = session.emission.lock().unwrap();
            emission.denied = denied;
            emission.required_failure = !denied;
        }
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (mut writer, _) = listener.accept().await.unwrap();
        writer.shutdown().await.unwrap();
        let stream = ClientStream::from(writer).with_wire_bytes_observer(session.observer());
        let written = send_error_observed(
            stream,
            if denied { 403 } else { 503 },
            "rejected",
            crate::logging::OpenAiLifecycleAttachment::unowned().route_observer(),
        )
        .await;
        assert!(written.is_err());
        let event = session.final_terminal_event("client_cancelled").await;
        assert_eq!(event["execution_outcome"], "client_cancelled");
        assert_eq!(event["admission_denied"], denied);
        assert_eq!(event["required_admission_failure"], !denied);
        assert_eq!(event["response_wire_commitment"]["byte_count"], 0);
        assert_eq!(
            event["response_wire_commitment"]["sha256"],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert!(!event["response_wire_commitment"]["incomplete"].is_null());
        assert_eq!(event["any_response_bytes_emitted"], false);
        session.finish("client_cancelled").await;
        manager.shutdown().await;
    }
}

async fn empty_manager() -> PluginManager {
    let (tx, _rx) = tokio::sync::mpsc::channel(4);
    PluginManager::start(
        &ResolvedPlugins {
            externals: Vec::new(),
            inactive: Vec::new(),
        },
        PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        tx,
    )
    .await
    .unwrap()
}

#[tokio::test(start_paused = true)]
async fn receipt_verdict_is_bound_to_the_selected_attempt_and_completed_delivery() {
    let manager = empty_manager().await;
    let peer = iroh::SecretKey::from_bytes(&[1; 32]).public();
    let another_peer = iroh::SecretKey::from_bytes(&[2; 32]).public();
    for (verdict, outcome, matching_attempt, matching_peer, expected) in [
        (
            Some(ReceiptAuditStatus::Passed),
            "completed",
            true,
            true,
            "passed",
        ),
        (
            Some(ReceiptAuditStatus::Failed),
            "completed",
            true,
            true,
            "failed",
        ),
        (
            Some(ReceiptAuditStatus::NotDrawn),
            "completed",
            true,
            true,
            "not_drawn",
        ),
        (
            Some(ReceiptAuditStatus::NotAudited),
            "completed",
            true,
            true,
            "not_audited",
        ),
        (
            Some(ReceiptAuditStatus::NotDrawn),
            "client_cancelled",
            true,
            true,
            "unverified",
        ),
        (
            Some(ReceiptAuditStatus::Passed),
            "client_cancelled",
            true,
            true,
            "unverified",
        ),
        (
            Some(ReceiptAuditStatus::Passed),
            "completed",
            false,
            true,
            "unverified",
        ),
        (
            Some(ReceiptAuditStatus::Passed),
            "completed",
            true,
            false,
            "unverified",
        ),
        (None, "completed", true, true, "unverified"),
    ] {
        let (mut session, _) = ExchangeSession::begin(
            &manager,
            request_event(
                "buyer-exchange".into(),
                "chat_completions",
                "POST",
                "/v1/chat/completions",
                b"{}",
                Default::default(),
                false,
            ),
        )
        .await;
        let attempt = uuid::Uuid::new_v4();
        let selected = json!({
            "phase": "backend_selected", "attempt": 2,
            "target_peer_id": hex::encode(peer.as_bytes()),
            "receipt_audit": "pending", "receipt_audit_attempt_id": attempt,
        });
        manager
            .selected_exchange_phase(session.observation_id(), selected)
            .await;
        session.observer().response_status(200);
        let (sender, receiver) = oneshot::channel();
        manager.record_receipt_audit(
            session.observation_id(),
            if matching_attempt {
                attempt
            } else {
                uuid::Uuid::new_v4()
            },
            if matching_peer { peer } else { another_peer },
            receiver,
        );
        // When no output arrives, keep the sender alive through the timeout.
        let _pending = if let Some(verdict) = verdict {
            let outcome_payload = crate::network::receipt_audit::ReceiptAuditOutcome {
                status: verdict,
                receipt_digest: Some("ab".repeat(32)),
                receipt_version: Some(7),
                receipt_evidence_digest: (verdict == ReceiptAuditStatus::Failed)
                    .then(|| "cd".repeat(32)),
                no_audit_reason: (verdict == ReceiptAuditStatus::NotAudited)
                    .then_some(NoAuditReason::WorkersBusy),
                peer_action: (verdict == ReceiptAuditStatus::Failed)
                    .then_some(PeerAction::Blocked { until_ms: Some(7) }),
            };
            assert_eq!(
                sender.send(outcome_payload).is_ok(),
                matching_attempt && matching_peer
            );
            None
        } else {
            Some(sender)
        };
        let terminal = session.final_terminal_event(outcome).await;
        assert_eq!(terminal["exchange_id"], "buyer-exchange");
        assert_eq!(terminal["target_peer_id"], hex::encode(peer.as_bytes()));
        assert_eq!(terminal["receipt_audit_attempt_id"], json!(attempt));
        assert_eq!(terminal["receipt_audit"], expected);
        let expect_identity =
            matching_attempt && matching_peer && verdict.is_some() && outcome == "completed";
        assert_eq!(
            terminal.get("receipt_digest").and_then(|v| v.as_str()),
            expect_identity.then_some("ab".repeat(32)).as_deref()
        );
        assert_eq!(
            terminal.get("receipt_version").and_then(|v| v.as_u64()),
            expect_identity.then_some(7)
        );
        assert_eq!(
            terminal
                .get("receipt_evidence_digest")
                .and_then(|v| v.as_str()),
            (expect_identity && verdict == Some(ReceiptAuditStatus::Failed))
                .then_some("cd".repeat(32))
                .as_deref()
        );
        let reason = (expect_identity && verdict == Some(ReceiptAuditStatus::NotAudited))
            .then_some("workers_busy");
        assert_eq!(
            terminal
                .get("receipt_no_audit_reason")
                .and_then(|v| v.as_str()),
            reason
        );
        let blocked = expect_identity && verdict == Some(ReceiptAuditStatus::Failed);
        assert_eq!(
            terminal.get("receipt_peer_action").and_then(|v| v.as_str()),
            blocked.then_some("blocked")
        );
        assert_eq!(
            terminal
                .get("receipt_block_until_ms")
                .and_then(|v| v.as_u64()),
            blocked.then_some(7)
        );
        session.finish(outcome).await;
    }
    manager.shutdown().await;
}

#[tokio::test]
async fn typed_denial_body_drop_reports_cancellation_and_exact_polled_prefix() {
    for denied in [false, true] {
        for poll_prefix in [false, true] {
            assert_typed_error_body_drop(
                denied,
                !denied,
                if denied {
                    "policy_denied"
                } else {
                    "internal_hook_failure"
                },
                if denied { 403 } else { 503 },
                poll_prefix,
            )
            .await;
        }
    }
}

#[tokio::test]
async fn typed_backend_timeout_error_body_drop_reports_cancellation_before_and_after_polling() {
    for poll_prefix in [false, true] {
        assert_typed_error_body_drop(false, false, "timed_out", 504, poll_prefix).await;
    }
}

async fn assert_typed_error_body_drop(
    denied: bool,
    required_failure: bool,
    recorded_outcome: &str,
    status: u16,
    poll_prefix: bool,
) {
    use axum::body::Body;
    use bytes::Bytes;
    use futures_util::StreamExt;
    use http_body_util::BodyExt;
    use skippy_inference_api::wire_bytes::observe_response_body;
    let manager = empty_manager().await;
    let (mut session, _) = ExchangeSession::begin(
        &manager,
        request_event(
            "typed-denial".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    {
        let mut emission = session.emission.lock().unwrap();
        emission.denied = denied;
        emission.required_failure = required_failure;
        emission.execution_outcome = Some(recorded_outcome.into());
    }
    let owner = session.terminal_owner();
    let observer = super::super::exchange_policy::TypedEmission::new(session);
    observer.response_status(status);
    let first = futures_util::stream::once(async {
        Ok::<_, std::io::Error>(Bytes::from_static(b"partial denial"))
    });
    let mut body = observe_response_body(
        Body::from_stream(first.chain(futures_util::stream::pending())),
        observer,
    );
    if poll_prefix {
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            Bytes::from_static(b"partial denial")
        );
    }
    drop(body);
    let event = owner.terminal_event(recorded_outcome);
    assert_eq!(event["execution_outcome"], "client_cancelled");
    assert_eq!(event["admission_denied"], denied);
    assert_eq!(event["required_admission_failure"], required_failure);
    let expected = commit_wire_bytes(if poll_prefix { b"partial denial" } else { b"" });
    assert_eq!(event["response_wire_commitment"]["sha256"], expected.sha256);
    assert_eq!(
        event["response_wire_commitment"]["byte_count"],
        expected.byte_count
    );
    assert_eq!(event["response_wire_commitment"]["incomplete"], "cancelled");
    assert_eq!(event["evidence_complete"], false);
    tokio::task::yield_now().await;
    manager.shutdown().await;
}

#[tokio::test]
async fn partial_raw_denial_write_keeps_actual_prefix_and_transport_failure() {
    use crate::network::openai::client_stream::ClientStream;
    use tokio::net::{TcpListener, TcpStream};
    for denied in [false, true] {
        let manager = empty_manager().await;
        let (mut session, _) = ExchangeSession::begin(
            &manager,
            request_event(
                "partial-raw-denial".into(),
                "chat_completions",
                "POST",
                "/v1/chat/completions",
                b"{}",
                Default::default(),
                false,
            ),
        )
        .await;
        {
            let mut emission = session.emission.lock().unwrap();
            emission.denied = denied;
            emission.required_failure = !denied;
        }
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (writer, _) = listener.accept().await.unwrap();
        let mut stream = ClientStream::from(writer).with_wire_bytes_observer(session.observer());
        let prefix = format!(
            "HTTP/1.1 {} rejected\r\nContent-Length: 20\r\n\r\npartial",
            if denied { 403 } else { 503 }
        );
        stream.write_all(prefix.as_bytes()).await.unwrap();
        let mut received = vec![0u8; prefix.len()];
        client.read_exact(&mut received).await.unwrap();
        assert_eq!(received, prefix.as_bytes());
        stream.shutdown().await.unwrap();
        assert!(stream.write_all(b" remaining denial").await.is_err());
        let event = session.final_terminal_event("policy_denied").await;
        assert_eq!(event["execution_outcome"], "transport_error");
        assert_eq!(event["response_wire_commitment"]["byte_count"], 7);
        assert_eq!(
            event["response_wire_commitment"]["sha256"],
            commit_wire_bytes(b"partial").sha256
        );
        assert_eq!(event["admission_denied"], denied);
        assert_eq!(event["required_admission_failure"], !denied);
        session.finish("policy_denied").await;
        manager.shutdown().await;
    }
}

/// A buyer exchange whose selected attempt on `peer` waits for an audit.
async fn audited_exchange(
    manager: &PluginManager,
    peer: iroh::EndpointId,
) -> (ExchangeSession, uuid::Uuid) {
    let event = request_event(
        "buyer-exchange".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        b"{}",
        Default::default(),
        false,
    );
    let (mut session, _) = ExchangeSession::begin(manager, event).await;
    let attempt = uuid::Uuid::new_v4();
    let selected = json!({
        "phase": "backend_selected", "attempt": 2,
        "target_peer_id": hex::encode(peer.as_bytes()),
        "receipt_audit": "pending", "receipt_audit_attempt_id": attempt,
    });
    manager
        .selected_exchange_phase(session.observation_id(), selected)
        .await;
    session.observer().response_status(200);
    (session, attempt)
}

async fn test_manager() -> PluginManager {
    let (mesh_tx, _mesh_rx) = tokio::sync::mpsc::channel(4);
    PluginManager::start(
        &ResolvedPlugins {
            externals: Vec::new(),
            inactive: Vec::new(),
        },
        PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn a_failure_reports_an_expiry_only_with_a_timed_block() {
    let manager = test_manager().await;
    let peer = iroh::SecretKey::from_bytes(&[3; 32]).public();
    for (action, code, until_ms) in [
        (PeerAction::Strike, "strike", None),
        (PeerAction::NotBlocked, "not_blocked", None),
        (PeerAction::Blocked { until_ms: None }, "blocked", None),
        (
            PeerAction::Blocked { until_ms: Some(9) },
            "blocked",
            Some(9),
        ),
    ] {
        let (mut session, attempt) = audited_exchange(&manager, peer).await;
        let (sender, receiver) = oneshot::channel();
        manager.record_receipt_audit(session.observation_id(), attempt, peer, receiver);
        let mut verdict = crate::network::receipt_audit::ReceiptAuditOutcome::status_only(
            ReceiptAuditStatus::Failed,
        );
        verdict.peer_action = Some(action);
        sender.send(verdict).unwrap();
        let terminal = session.final_terminal_event("completed").await;
        assert_eq!(terminal["receipt_peer_action"], code);
        assert_eq!(
            terminal
                .get("receipt_block_until_ms")
                .and_then(|v| v.as_u64()),
            until_ms
        );
        assert!(terminal.get("receipt_no_audit_reason").is_none());
        session.finish("completed").await;
    }
    manager.shutdown().await;
}

/// A verdict the audit itself reaches, from the watch of a response to the
/// terminal event: a peer that advertises no receipts sends none.
#[tokio::test]
async fn a_watched_turn_without_a_receipt_reports_why_it_was_not_audited() {
    use crate::network::request_trust::RequestTrust;
    use skippy_inference_api::wire_bytes::WireBytesCommitment;

    let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Client)
        .await
        .expect("a test node");
    let manager = test_manager().await;
    let peer = iroh::SecretKey::from_bytes(&[7; 32]).public();
    let (mut session, attempt) = audited_exchange(&manager, peer).await;
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let watch = crate::network::receipt_audit::watch(
        &node,
        peer,
        request.as_bytes(),
        RequestTrust::Any { audit: true },
        true,
    )
    .await
    .expect("watched")
    .expect("a watch");
    manager.record_receipt_audit(
        session.observation_id(),
        attempt,
        peer,
        watch.verdict.expect("a verdict is wanted"),
    );
    let answer = br#"{"choices":[{"message":{"content":"yo"}}]}"#;
    watch.observer.response_status(200);
    assert!(watch.observer.try_chunk(0, answer));
    watch.observer.finish(WireBytesCommitment {
        sha256: String::new(),
        byte_count: answer.len() as u64,
        incomplete: None,
        side_stream_complete: true,
    });
    let terminal = session.final_terminal_event("completed").await;
    assert_eq!(terminal["receipt_audit"], "unverified");
    assert_eq!(
        terminal["receipt_no_audit_reason"],
        "peer_advertises_no_receipts"
    );
    assert!(terminal.get("receipt_peer_action").is_none());
    session.finish("completed").await;
    manager.shutdown().await;
}
