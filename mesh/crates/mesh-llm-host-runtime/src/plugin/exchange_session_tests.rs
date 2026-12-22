//! Session phase budgets and prompt retention over the real plugin protocol.
use super::*;
use crate::plugin::{InProcessPluginRunner, InProcessPlugins, config};
use mesh_llm_plugin::{PluginMetadata, PluginRuntime, SimplePlugin, proto};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

async fn receive_response(
    listener: mesh_llm_plugin::LocalListener,
    token: String,
    received: tokio::sync::mpsc::Sender<Vec<u8>>,
) {
    let stream = listener.accept().await.unwrap();
    let (mut read, mut write) = stream.into_split();
    let mut auth = [0u8; 36];
    read.read_exact(&mut auth).await.unwrap();
    assert_eq!(auth.as_slice(), token.as_bytes());
    let mut bytes = Vec::new();
    read.read_to_end(&mut bytes).await.unwrap();
    let commitment = commit_wire_bytes(&bytes);
    let receipt = json!({"sha256":commitment.sha256,"byte_count":commitment.byte_count});
    write
        .write_all(format!("{receipt}\n").as_bytes())
        .await
        .unwrap();
    write.shutdown().await.unwrap();
    received.send(bytes).await.unwrap();
}

fn delayed_observer(
    name: &'static str,
    denied: bool,
    open_delay: Duration,
    received: tokio::sync::mpsc::Sender<Vec<u8>>,
) -> SimplePlugin {
    use mesh_llm_plugin::openai_exchange::openai_exchange_hook;
    let mut hook = openai_exchange_hook("observe");
    hook.required = true;
    hook.admission = true;
    hook.response_body = true;
    hook.deadline_ms = 30_000;
    hook.endpoints = vec!["chat_completions".into()];
    hook.phases = vec!["request_received".into(), "exchange_finished".into()];
    let metadata = PluginMetadata::new(
        name,
        "1.0.0",
        mesh_llm_plugin::plugin_server_info(
            name,
            "1.0.0",
            "Observer",
            "Test observer",
            None::<String>,
        ),
    )
    .with_manifest(mesh_llm_plugin::plugin_manifest![hook]);
    SimplePlugin::new(metadata)
        .with_openai_exchange_handler(move |_, event, _| {
            Box::pin(async move {
                let request = event["phase"] == "request_received";
                if request {
                    tokio::time::sleep(Duration::from_millis(700)).await;
                }
                Ok(OpenAiExchangeDecision {
                    decision: if request && denied {
                        OpenAiAdmissionDecision::Deny
                    } else if request {
                        OpenAiAdmissionDecision::Allow
                    } else {
                        OpenAiAdmissionDecision::Abstain
                    },
                    status: None,
                    reason: None,
                    annotations: Vec::new(),
                    response_headers: Vec::new(),
                })
            })
        })
        .on_open_stream(move |request: proto::OpenStreamRequest, _| {
            let received = received.clone();
            Box::pin(async move {
                tokio::time::sleep(open_delay).await;
                let id = uuid::Uuid::new_v4().simple().to_string();
                let listener =
                    mesh_llm_plugin::bind_side_stream("bd", &id)
                        .await
                        .map_err(|error| {
                            mesh_llm_plugin::PluginError::invalid_request(error.to_string())
                        })?;
                let mut response = listener.open_stream_response(&request);
                let token = uuid::Uuid::new_v4().to_string();
                response.token = Some(token.clone());
                tokio::spawn(receive_response(listener, token, received));
                Ok(Some(response))
            })
        })
}

async fn observer_manager(denied: bool) -> (PluginManager, tokio::sync::mpsc::Receiver<Vec<u8>>) {
    // Each operation fits its budget, but their combined latency does not.
    response_observers(
        &[("delayed-observer", 1_000)],
        denied,
        Duration::from_millis(700),
    )
    .await
}

async fn response_observers(
    grants: &[(&'static str, u64)],
    denied: bool,
    open_delay: Duration,
) -> (PluginManager, tokio::sync::mpsc::Receiver<Vec<u8>>) {
    let (received, receiver) = tokio::sync::mpsc::channel(grants.len());
    let mut externals = Vec::new();
    let mut runners = InProcessPlugins::default();
    for &(name, deadline_ms) in grants {
        let received = received.clone();
        let runner: InProcessPluginRunner = Arc::new(move |stream| {
            Box::pin(PluginRuntime::run_with_stream(
                delayed_observer(name, denied, open_delay, received.clone()),
                stream,
            ))
        });
        runners = runners.with(name, runner);
        let mut spec = config::in_process_builtin_spec(name);
        spec.startup.optional = false;
        spec.openai_exchange_grant = Some(Box::new(OpenAiExchangeGrant {
            endpoints: vec!["chat_completions".into()],
            phases: vec!["request_received".into(), "exchange_finished".into()],
            admission: true,
            response_body: true,
            metadata: true,
            deadline_ms,
            max_body_bytes: 1_024,
            max_queue_bytes: 1_024,
            max_in_flight: 1,
            failure_policy: OpenAiExchangeFailurePolicy::Required,
            ..Default::default()
        }));
        externals.push(spec);
    }
    let (mesh_tx, _mesh_rx) = tokio::sync::mpsc::channel(4);
    let manager = PluginManager::start_with_in_process(
        &config::ResolvedPlugins {
            externals,
            inactive: Vec::new(),
        },
        config::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
        runners,
    )
    .await
    .unwrap();
    (manager, receiver)
}

#[tokio::test(start_paused = true)]
async fn concurrent_response_streams_keep_their_own_deadlines() {
    let (manager, mut receiver) = response_observers(
        &[("short", 250), ("long", 30_000)],
        false,
        Duration::from_millis(500),
    )
    .await;
    // Isolate response negotiation from the delayed admission callback.
    let event = json!({"exchange_id": "deadlines", "endpoint": "chat_completions"});
    let mut copies = super::super::exchange_streams::ResponseCopies::open(&manager, &event).await;
    assert_eq!(copies.admission_failure(), (true, true));
    assert!(!copies.enqueue(0, b"response"));
    let delivery = copies.close_with_receipts().await;
    assert!(!delivery["short"]);
    assert!(delivery["long"]);
    assert_eq!(receiver.recv().await.unwrap(), b"response");
    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn response_streams_open_concurrently() {
    // Opening one after the other would take 1 s, past the second observer's deadline.
    let (manager, mut receiver) = response_observers(
        &[("first", 600), ("second", 600)],
        false,
        Duration::from_millis(500),
    )
    .await;
    let event = json!({"exchange_id": "concurrent", "endpoint": "chat_completions"});
    let mut copies = super::super::exchange_streams::ResponseCopies::open(&manager, &event).await;
    assert_eq!(copies.admission_failure(), (false, false));
    assert!(copies.enqueue(0, b"response"));
    let delivery = copies.close_with_receipts().await;
    assert!(delivery["first"]);
    assert!(delivery["second"]);
    for _ in 0..2 {
        assert_eq!(receiver.recv().await.unwrap(), b"response");
    }
    manager.shutdown().await;
}

#[tokio::test]
async fn slow_allow_hook_preserves_independent_response_open_budget_and_releases_prompt() {
    let (manager, mut receiver) = observer_manager(false).await;
    let event = request_event(
        "slow-allow".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        br#"{"messages":[{"content":"private prompt"}]}"#,
        Default::default(),
        false,
    );
    assert!(event.get("body").is_some());
    let (mut session, result) = ExchangeSession::begin(&manager, event).await;
    assert!(
        result.error_status().is_none(),
        "required response open must get its own budget"
    );
    assert!(!result.evidence_unavailable);
    assert!(session.event.get("body").is_none());
    assert!(session.event.get("body_hex").is_none());
    let observer = session.observer();
    assert!(observer.try_chunk(0, b"response"));
    observer.finish(commit_wire_bytes(b"response"));
    session.finish("completed").await;
    assert_eq!(receiver.recv().await.unwrap(), b"response");
    manager.shutdown().await;
}

#[tokio::test]
async fn slow_denial_never_copies_backend_response_bytes() {
    let (manager, mut receiver) = observer_manager(true).await;
    let event = request_event(
        "slow-deny".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        b"{}",
        Default::default(),
        false,
    );
    let (mut session, result) = ExchangeSession::begin(&manager, event).await;
    assert_eq!(result.error_status(), Some(403));
    assert!(!result.required_failure);
    // Admission rejection does not dispatch a backend or enqueue its entity bytes.
    session.observer().finish(commit_wire_bytes(b""));
    session.finish("admission_denied").await;
    assert!(receiver.recv().await.unwrap().is_empty());
    manager.shutdown().await;
}

async fn selected_policy_manager(
    fail_selected: bool,
) -> (PluginManager, tokio::sync::mpsc::Receiver<Value>) {
    let (terminals, receiver) = tokio::sync::mpsc::channel(4);
    let runner: InProcessPluginRunner = Arc::new(move |stream| {
        let mut hook = mesh_llm_plugin::openai_exchange::openai_exchange_hook("observe");
        hook.required = true;
        hook.admission = true;
        let metadata = PluginMetadata::new(
            "selected-policy",
            "1.0.0",
            mesh_llm_plugin::plugin_server_info(
                "selected-policy",
                "1.0.0",
                "Policy",
                "Test policy",
                None::<String>,
            ),
        )
        .with_manifest(mesh_llm_plugin::plugin_manifest![hook]);
        let terminals = terminals.clone();
        let plugin =
            SimplePlugin::new(metadata).with_openai_exchange_handler(move |_, event, _| {
                let terminals = terminals.clone();
                Box::pin(async move {
                    let decision = match event["phase"].as_str().unwrap() {
                        "request_received" => OpenAiAdmissionDecision::Allow,
                        "backend_selected" if fail_selected => {
                            return Err(mesh_llm_plugin::PluginError::invalid_request(
                                "selected policy failed",
                            ));
                        }
                        "backend_selected" => OpenAiAdmissionDecision::Deny,
                        "exchange_finished" => {
                            terminals.send(event).await.unwrap();
                            OpenAiAdmissionDecision::Abstain
                        }
                        _ => unreachable!(),
                    };
                    Ok(OpenAiExchangeDecision {
                        decision,
                        status: None,
                        reason: None,
                        annotations: Vec::new(),
                        response_headers: Vec::new(),
                    })
                })
            });
        Box::pin(PluginRuntime::run_with_stream(plugin, stream))
    });
    let mut spec = config::in_process_builtin_spec("selected-policy");
    spec.startup.optional = false;
    spec.openai_exchange_grant = Some(Box::new(OpenAiExchangeGrant {
        endpoints: vec![
            "chat_completions".into(),
            "completions".into(),
            "responses".into(),
        ],
        phases: vec![
            "request_received".into(),
            "backend_selected".into(),
            "exchange_finished".into(),
        ],
        admission: true,
        metadata: true,
        failure_policy: OpenAiExchangeFailurePolicy::Required,
        deadline_ms: 1_000,
        max_body_bytes: 1_048_576,
        max_queue_bytes: 4_194_304,
        max_in_flight: 32,
        ..Default::default()
    }));
    let (tx, _rx) = tokio::sync::mpsc::channel(4);
    let manager = PluginManager::start_with_in_process(
        &config::ResolvedPlugins {
            externals: vec![spec],
            inactive: Vec::new(),
        },
        config::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        tx,
        InProcessPlugins::default().with("selected-policy", runner),
    )
    .await
    .unwrap();
    (manager, receiver)
}

#[tokio::test]
async fn request_allow_then_selected_rejection_retains_admission_but_reports_typed_drop_once() {
    use axum::body::Body;
    use bytes::Bytes;
    use futures_util::StreamExt;
    use http_body_util::BodyExt;
    for fail_selected in [false, true] {
        let (manager, mut terminals) = selected_policy_manager(fail_selected).await;
        let (session, admission) = ExchangeSession::begin(
            &manager,
            request_event(
                "selected-drop".into(),
                "chat_completions",
                "POST",
                "/v1/chat/completions",
                b"{}",
                Default::default(),
                false,
            ),
        )
        .await;
        assert!(admission.error_status().is_none());
        let mut selected = request_event(
            "selected-drop".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        );
        selected["phase"] = json!("backend_selected");
        let result = manager
            .selected_exchange_phase(session.observation_id(), selected)
            .await;
        assert_eq!(
            result.error_status(),
            Some(if fail_selected { 503 } else { 403 })
        );
        let observer = super::super::exchange_policy::TypedEmission::new(session);
        observer.response_status(result.error_status().unwrap());
        let first = futures_util::stream::once(async {
            Ok::<_, std::io::Error>(Bytes::from_static(b"partial denial"))
        });
        let mut body = skippy_inference_api::wire_bytes::observe_response_body(
            Body::from_stream(first.chain(futures_util::stream::pending())),
            observer,
        );
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            Bytes::from_static(b"partial denial")
        );
        drop(body);
        let terminal = tokio::time::timeout(Duration::from_secs(2), terminals.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(terminal["execution_outcome"], "client_cancelled");
        assert_eq!(terminal["admission_denied"], !fail_selected);
        assert_eq!(terminal["required_admission_failure"], fail_selected);
        assert_eq!(terminal["response_wire_commitment"]["byte_count"], 14);
        assert_eq!(
            terminal["response_wire_commitment"]["sha256"],
            commit_wire_bytes(b"partial denial").sha256
        );
        assert_eq!(
            terminal["response_wire_commitment"]["incomplete"],
            "cancelled"
        );
        assert_eq!(terminal["evidence_complete"], false);
        tokio::task::yield_now().await;
        assert!(matches!(
            terminals.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        manager.shutdown().await;
    }
}

/// A candidate the plugin refused must not leave the exchange marked denied
/// when a later candidate was admitted (skip-to-next-peer on a NO).
#[tokio::test]
async fn later_admitted_selected_route_clears_an_earlier_candidates_denial() {
    let (manager, seen, _) =
        crate::plugin::selected_attempt_test_support::attempt_policy_manager(1, false).await;
    let (session, admission) = ExchangeSession::begin(
        &manager,
        request_event(
            "skip-then-admit".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    assert!(admission.error_status().is_none());
    let mut statuses = Vec::new();
    for attempt in 1..=2 {
        let mut selected = request_event(
            "skip-then-admit".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        );
        selected["phase"] = json!("backend_selected");
        selected["attempt"] = json!(attempt);
        selected["target"] = json!(format!("peer-{attempt}"));
        let result = manager
            .selected_exchange_phase_for_candidate(session.observation_id(), selected, attempt == 1)
            .await;
        statuses.push(result.error_status());
    }
    assert_eq!(statuses, vec![Some(403), None]);
    assert_eq!(seen.lock().unwrap().len(), 2);
    let state = manager
        .inner
        .exchange_observations
        .0
        .lock()
        .unwrap()
        .get(session.observation_id())
        .and_then(Weak::upgrade)
        .unwrap();
    let state = state.lock().unwrap();
    assert!(!state.denied, "the admitted attempt decides the exchange");
    assert!(
        state.headers.is_empty(),
        "a skipped deny's headers stay out"
    );
    assert_eq!(state.attempt_history.len(), 2);
    assert_eq!(state.attempt_history[0]["admission_denied"], true);
    assert!(state.attempt_history[1].get("admission_denied").is_none());
}

/// `served_exchange_id` names a dispatch that was admitted: a later denied
/// attempt must not take it over.
#[tokio::test]
async fn denied_attempt_does_not_become_the_served_dispatch() {
    let (manager, _, _) =
        crate::plugin::selected_attempt_test_support::attempt_policy_manager(1, false).await;
    let (session, _) = ExchangeSession::begin(
        &manager,
        request_event(
            "dispatch-0".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    // The plugin denies attempt 1 only: attempt 2 is admitted, then attempt 1's
    // id is reused for a denied one.
    for (attempt, id) in [(2, "admitted"), (1, "denied")] {
        let mut selected = request_event(
            id.into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        );
        selected["phase"] = json!("backend_selected");
        selected["attempt"] = json!(attempt);
        selected["target"] = json!(format!("peer-{attempt}"));
        manager
            .selected_exchange_phase_for_candidate(session.observation_id(), selected, true)
            .await;
    }
    let state = manager
        .inner
        .exchange_observations
        .0
        .lock()
        .unwrap()
        .get(session.observation_id())
        .and_then(Weak::upgrade)
        .unwrap();
    assert_eq!(
        state
            .lock()
            .unwrap()
            .served
            .as_ref()
            .and_then(|served| served.exchange_id.as_deref()),
        Some("admitted")
    );
    // The later denied attempt did not replace the admitted one's attempt either.
    assert_eq!(
        state
            .lock()
            .unwrap()
            .served
            .as_ref()
            .map(|s| s.attempt.clone()),
        Some(json!(2))
    );
}

/// A dispatch names its own exchange: the session must hand a plugin the id
/// the `backend_selected` event carries (a model re-pick has its own), and
/// only fill in the session's id for an event that has none.
#[tokio::test]
async fn selected_event_keeps_its_own_exchange_id_and_empty_takes_the_sessions() {
    let (manager, _, _) =
        crate::plugin::selected_attempt_test_support::attempt_policy_manager(0, false).await;
    let (session, admission) = ExchangeSession::begin(
        &manager,
        request_event(
            "session-id".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    assert!(admission.error_status().is_none());
    for (carried, expected) in [(Some("repick-id"), "repick-id"), (None, "session-id")] {
        let mut selected = request_event(
            "ignored".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        );
        selected["phase"] = json!("backend_selected");
        selected["attempt"] = json!(1);
        selected["target"] = json!("peer");
        match carried {
            Some(id) => selected["exchange_id"] = json!(id),
            None => {
                selected.as_object_mut().unwrap().remove("exchange_id");
            }
        }
        manager
            .selected_exchange_phase(session.observation_id(), selected)
            .await;
        let state = manager
            .inner
            .exchange_observations
            .0
            .lock()
            .unwrap()
            .get(session.observation_id())
            .and_then(Weak::upgrade)
            .unwrap();
        let state = state.lock().unwrap();
        assert_eq!(state.selected.as_ref().unwrap()["exchange_id"], expected);
    }
}

/// After a re-pick the terminal keeps the session's id, which the response side
/// streams were opened under, and `attempt_history` records each attempt's.
#[tokio::test]
async fn terminal_keeps_the_sessions_exchange_id_after_a_repick() {
    let (manager, _, terminals) =
        crate::plugin::selected_attempt_test_support::attempt_policy_manager(0, false).await;
    let (mut session, _) = ExchangeSession::begin(
        &manager,
        request_event(
            "dispatch-0".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    for (attempt, id) in [(1, "dispatch-0"), (2, "dispatch-1")] {
        let mut selected = request_event(
            id.into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        );
        selected["phase"] = json!("backend_selected");
        selected["attempt"] = json!(attempt);
        selected["target"] = json!(format!("peer-{attempt}"));
        selected["target_peer_id"] = json!(format!("peer-id-{attempt}"));
        manager
            .selected_exchange_phase_for_candidate(session.observation_id(), selected, false)
            .await;
    }
    session.observer().finish(commit_wire_bytes(b"response"));
    session.finish("completed").await;
    let terminal = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(event) = terminals.lock().unwrap().first().cloned() {
                break event;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(terminal["exchange_id"], "dispatch-0");
    assert_eq!(terminal["attempt_history"][0]["exchange_id"], "dispatch-0");
    assert_eq!(terminal["attempt_history"][1]["exchange_id"], "dispatch-1");
    assert_eq!(terminal["served_exchange_id"], "dispatch-1");
    assert_eq!(terminal["served_attempt"], 2);
    assert_eq!(terminal["served_target_peer_id"], "peer-id-2");
}

/// Terminal for a two-attempt exchange whose second attempt started a response
/// with `status` and then failed before completing.
async fn repicked_exchange_cut_mid_response(status: u16) -> Value {
    let (manager, _, terminals) =
        crate::plugin::selected_attempt_test_support::attempt_policy_manager(0, false).await;
    let (mut session, _) = ExchangeSession::begin(
        &manager,
        request_event(
            "dispatch-0".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    for (attempt, id) in [(1, "dispatch-0"), (2, "dispatch-1")] {
        let mut selected = request_event(
            id.into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        );
        selected["phase"] = json!("backend_selected");
        selected["attempt"] = json!(attempt);
        selected["target"] = json!(format!("peer-{attempt}"));
        selected["target_peer_id"] = json!(format!("peer-id-{attempt}"));
        manager
            .selected_exchange_phase_for_candidate(session.observation_id(), selected, false)
            .await;
    }
    session.observer().response_status(status);
    session.observer().finish(commit_wire_bytes(b"partial"));
    session.finish("backend_error").await;
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(event) = terminals.lock().unwrap().first().cloned() {
                break event;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap()
}

/// A 2xx response that had started reaching the client served what it sent,
/// even though the exchange then failed: the terminal names the attempt that
/// sent it, not the first one. A non-2xx response that failed serves nothing.
#[tokio::test]
async fn terminal_names_the_attempt_whose_2xx_response_started_before_a_failure() {
    let terminal = repicked_exchange_cut_mid_response(200).await;
    assert_eq!(terminal["execution_outcome"], "backend_error", "{terminal}");
    assert_eq!(terminal["served_exchange_id"], "dispatch-1", "{terminal}");
    assert_eq!(terminal["served_attempt"], 2, "{terminal}");
    assert_eq!(terminal["served_target_peer_id"], "peer-id-2", "{terminal}");

    let terminal = repicked_exchange_cut_mid_response(502).await;
    for field in [
        "served_exchange_id",
        "served_attempt",
        "served_target_peer_id",
    ] {
        assert!(
            terminal.get(field).is_some_and(Value::is_null),
            "{field}: {terminal}"
        );
    }
}

/// A required hook that fails at `backend_selected` (a 503 before dispatch,
/// not a deny) leaves no served dispatch either.
#[tokio::test]
async fn failed_required_hook_does_not_become_the_served_dispatch() {
    let (manager, _, _) =
        crate::plugin::selected_attempt_test_support::attempt_policy_manager(0, true).await;
    let (session, _) = ExchangeSession::begin(
        &manager,
        request_event(
            "dispatch-0".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    let mut selected = request_event(
        "dispatch-1".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        b"{}",
        Default::default(),
        false,
    );
    selected["phase"] = json!("backend_selected");
    selected["attempt"] = json!(1);
    selected["target"] = json!("peer-1");
    let result = manager
        .selected_exchange_phase_for_candidate(session.observation_id(), selected, false)
        .await;
    assert!(!result.denied);
    assert!(result.error_status().is_some(), "the required hook failed");
    let state = manager
        .inner
        .exchange_observations
        .0
        .lock()
        .unwrap()
        .get(session.observation_id())
        .and_then(Weak::upgrade)
        .unwrap();
    assert!(state.lock().unwrap().served.is_none());
}

/// An admitted dispatch that did not complete (routing exhausted its
/// candidates after admission) is not the served one: the terminal names no
/// served dispatch, and the selection stays on `attempt_history`.
#[tokio::test]
async fn terminal_names_no_served_dispatch_when_the_exchange_failed() {
    let (manager, _, terminals) =
        crate::plugin::selected_attempt_test_support::attempt_policy_manager(0, false).await;
    let (mut session, _) = ExchangeSession::begin(
        &manager,
        request_event(
            "dispatch-0".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    let mut selected = request_event(
        "dispatch-1".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        b"{}",
        Default::default(),
        false,
    );
    selected["phase"] = json!("backend_selected");
    selected["attempt"] = json!(1);
    selected["target"] = json!("peer-1");
    manager
        .selected_exchange_phase_for_candidate(session.observation_id(), selected, false)
        .await;
    session.observer().finish(commit_wire_bytes(b"error"));
    session.finish("backend_error").await;
    let terminal = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(event) = terminals.lock().unwrap().first().cloned() {
                break event;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(terminal["execution_outcome"], "backend_error");
    assert!(terminal["served_exchange_id"].is_null(), "{terminal}");
    // The other served fields are explicit nulls, not absent, when nothing served.
    for field in ["served_attempt", "served_target_peer_id"] {
        assert!(
            terminal.get(field).is_some_and(Value::is_null),
            "{terminal}"
        );
    }
    assert_eq!(terminal["attempt_history"][0]["exchange_id"], "dispatch-1");
}

/// A late winning dispatch past the `attempt_history` cap still names itself on
/// the terminal, and every `backend_selected` reports the session's request id
/// rather than the dispatch's.
#[tokio::test]
async fn terminal_names_the_served_dispatch_past_the_attempt_history_cap() {
    let (manager, _, terminals) =
        crate::plugin::selected_attempt_test_support::attempt_policy_manager(0, false).await;
    let mut received = request_event(
        "dispatch-0".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        b"{}",
        Default::default(),
        false,
    );
    received["request_id"] = json!("client-request");
    let (mut session, _) = ExchangeSession::begin(&manager, received).await;
    for attempt in 1..=20 {
        let mut selected = request_event(
            format!("dispatch-{attempt}"),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        );
        selected["phase"] = json!("backend_selected");
        selected["attempt"] = json!(attempt);
        selected["target"] = json!(format!("peer-{attempt}"));
        selected["target_peer_id"] = json!(format!("peer-id-{attempt}"));
        manager
            .selected_exchange_phase_for_candidate(session.observation_id(), selected, false)
            .await;
    }
    session.observer().finish(commit_wire_bytes(b"response"));
    session.finish("completed").await;
    let terminal = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(event) = terminals.lock().unwrap().first().cloned() {
                break event;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(terminal["attempt_history"].as_array().unwrap().len(), 16);
    assert_eq!(terminal["served_exchange_id"], "dispatch-20");
    assert_eq!(terminal["served_attempt"], 20);
    assert_eq!(terminal["served_target_peer_id"], "peer-id-20");
    assert_eq!(terminal["request_id"], "client-request");
}

/// With a response-body observer, a re-pick must leave the terminal under the
/// id the response stream was opened with, or the observer cannot find its
/// receipt for the terminal.
#[tokio::test]
async fn repick_with_response_body_keeps_terminal_and_response_stream_aligned() {
    let (manager, mut receiver) = observer_manager(false).await;
    let (mut session, result) = ExchangeSession::begin(
        &manager,
        request_event(
            "repick-0".into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        ),
    )
    .await;
    assert!(result.error_status().is_none());
    let mut selected = request_event(
        "repick-1".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        b"{}",
        Default::default(),
        false,
    );
    selected["phase"] = json!("backend_selected");
    selected["attempt"] = json!(1);
    manager
        .selected_exchange_phase_for_candidate(session.observation_id(), selected, false)
        .await;
    let observer = session.observer();
    assert!(observer.try_chunk(0, b"response"));
    observer.finish(commit_wire_bytes(b"response"));
    let terminal = session.final_terminal_event("completed").await;
    assert_eq!(terminal["exchange_id"], "repick-0");
    assert_eq!(terminal["attempt_history"][0]["exchange_id"], "repick-1");
    assert_eq!(
        terminal["observer_response_delivery"]["delayed-observer"],
        true
    );
    assert_eq!(receiver.recv().await.unwrap(), b"response");
    manager.shutdown().await;
}

#[test]
fn only_a_deny_without_a_required_failure_is_a_candidate_deny() {
    let deny = |required_failure| PhaseResult {
        denied: true,
        required_failure,
        ..Default::default()
    };
    assert!(deny(false).is_candidate_deny());
    assert!(!deny(true).is_candidate_deny());
    assert!(
        !PhaseResult {
            required_failure: true,
            ..Default::default()
        }
        .is_candidate_deny()
    );
    assert!(!PhaseResult::default().is_candidate_deny());
}

/// A private exchange keeps its observing plugin's own inference private
/// between callbacks, while it holds response bytes, and through
/// `exchange_finished`; then releases it. Cancellation does the same.
#[tokio::test]
async fn a_private_exchange_keeps_its_observers_private_until_its_terminal_callback() {
    use crate::plugin::private_invocations::NestedScope;
    let (manager, mut receiver) = observer_manager(false).await;
    let scope = crate::mesh::PrivateScope::new("me");
    let private = Some(NestedScope::Nodes(scope.clone()));
    let event = |id: &str| {
        request_event(
            id.into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        )
    };
    let (mut session, _) = crate::mesh::with_private_scope(
        Some(scope.clone()),
        ExchangeSession::begin(&manager, event("finished")),
    )
    .await;
    // The request callback has replied; the response is still to come.
    assert_eq!(manager.private_nested_scope("delayed-observer"), private);
    let observer = session.observer();
    assert!(observer.try_chunk(0, b"response"));
    observer.finish(commit_wire_bytes(b"response"));
    session.finish("completed").await;
    assert_eq!(receiver.recv().await.unwrap(), b"response");
    assert_eq!(manager.private_nested_scope("delayed-observer"), None);

    let (session, _) = crate::mesh::with_private_scope(
        Some(scope),
        ExchangeSession::begin(&manager, event("cancelled")),
    )
    .await;
    drop(session);
    assert_eq!(manager.private_nested_scope("delayed-observer"), private);
    let released = async {
        while manager.private_nested_scope("delayed-observer").is_some() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(5), released)
        .await
        .expect("a cancelled exchange releases its observers after its terminal callback");
    manager.shutdown().await;
}
