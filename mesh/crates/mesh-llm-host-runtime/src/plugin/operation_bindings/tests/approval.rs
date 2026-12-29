//! A bound operation an operator requires approval for reaches the provider
//! only after every named approver allows it. The plugins are in process and
//! the operation is a stand-in: nothing pays anything.
use super::*;
use crate::plugin::config::{PluginHostMode, resolve_plugins};
use mesh_llm_plugin::operation_approval::{OPERATION, OperationApprovalRequest};
use std::time::Duration;

#[derive(Clone, Copy)]
enum Answer {
    Allow,
    Deny(&'static str),
    Error,
    Garbage,
    Raw(&'static str),
    Silent,
    /// Allows, but only after holding the runtime past the deadline.
    Late,
    /// Runs, but its manifest lists no approval operation.
    Unlisted,
    Crash,
    /// Dies on its first request; its replacement would allow.
    CrashOnce(&'static AtomicUsize),
}

type Seen = Arc<std::sync::Mutex<Vec<String>>>;

/// Answers every operation; `approve_operation` as `answer` says, any other by
/// echoing its input. Records what each operation was given.
async fn serve_recording(
    mut stream: LocalStream,
    answer: Answer,
    seen: Seen,
) -> anyhow::Result<()> {
    loop {
        let incoming = read_envelope(&mut stream).await?;
        let payload = match incoming.payload {
            Some(proto::envelope::Payload::InitializeRequest(_)) => {
                proto::envelope::Payload::InitializeResponse(proto::InitializeResponse {
                    plugin_id: incoming.plugin_id.clone(),
                    plugin_protocol_version: super::super::super::PROTOCOL_VERSION,
                    plugin_version: "fixture".into(),
                    server_info_json: serde_json::to_string(&rmcp::model::ServerConfig::default())?,
                    manifest: Some(proto::PluginManifest {
                        operations: match answer {
                            Answer::Unlisted => Vec::new(),
                            _ => vec![proto::OperationManifest {
                                name: OPERATION.into(),
                                ..Default::default()
                            }],
                        },
                        ..Default::default()
                    }),
                    ..Default::default()
                })
            }
            Some(proto::envelope::Payload::InvokeServiceRequest(request)) => {
                if request.service_name != "probe" {
                    seen.lock().unwrap().push(request.input_json.clone());
                }
                if request.service_name != OPERATION {
                    reply(request.input_json, false)
                } else {
                    match answer {
                        Answer::Allow => reply(r#"{"allow":true}"#.into(), false),
                        Answer::Deny(reason) => reply(
                            serde_json::json!({"allow": false, "reason": reason}).to_string(),
                            false,
                        ),
                        Answer::Error => reply(r#"{"allow":true}"#.into(), true),
                        Answer::Garbage => reply("yes".into(), false),
                        Answer::Raw(output) => reply(output.into(), false),
                        Answer::Silent => continue,
                        Answer::Unlisted => reply(r#"{"allow":true}"#.into(), false),
                        Answer::Late => {
                            std::thread::sleep(Duration::from_millis(700));
                            reply(r#"{"allow":true}"#.into(), false)
                        }
                        Answer::Crash => anyhow::bail!("approver crashed"),
                        Answer::CrashOnce(asked) => {
                            if asked.fetch_add(1, Ordering::SeqCst) == 0 {
                                anyhow::bail!("approver crashed");
                            }
                            reply(r#"{"allow":true}"#.into(), false)
                        }
                    }
                }
            }
            Some(proto::envelope::Payload::ShutdownRequest(_)) => return Ok(()),
            _ => continue,
        };
        write_envelope(
            &mut stream,
            &proto::Envelope {
                protocol_version: super::super::super::PROTOCOL_VERSION,
                plugin_id: incoming.plugin_id,
                request_id: incoming.request_id,
                payload: Some(payload),
            },
        )
        .await?;
    }
}

fn reply(output_json: String, is_error: bool) -> proto::envelope::Payload {
    proto::envelope::Payload::InvokeServiceResponse(proto::InvokeServiceResponse {
        output_json,
        is_error,
    })
}

struct Host {
    manager: PluginManager,
    generation: u64,
    handle: String,
    paid: Seen,
    asked: Seen,
}

impl Host {
    /// A `payer` bound to a `wallet`, with a running plugin per approver.
    async fn start(approvers: &[(&str, Answer)]) -> Self {
        let paid = Seen::default();
        let asked = Seen::default();
        let mut manager = PluginManager::for_test_summaries(Vec::new());
        let mut plugins = vec![
            ("payer", Answer::Allow, Seen::default()),
            ("wallet", Answer::Allow, paid.clone()),
        ];
        plugins.extend(
            approvers
                .iter()
                .map(|(name, answer)| (*name, *answer, asked.clone())),
        );
        for (name, answer, seen) in plugins {
            let runner: InProcessPluginRunner =
                Arc::new(move |stream| Box::pin(serve_recording(stream, answer, seen.clone())));
            let plugin = super::super::super::runtime::tests::in_process_plugin(name, runner);
            plugin.call_tool("probe", "{}").await.unwrap();
            Arc::get_mut(&mut manager.inner)
                .unwrap()
                .plugins
                .insert(name.into(), plugin);
        }
        manager.inner.operation_bindings.0.lock().unwrap().insert(
            ("payer".into(), "wallet".into()),
            Binding {
                grant: PluginOperationBinding {
                    capability: None,
                    setup_directory: false,
                    name: "wallet".into(),
                    provider: "wallet".into(),
                    profile: "one".into(),
                    setup_operation: "open".into(),
                    setup_input_json: "{}".into(),
                    operations: vec!["pay".into(), "balance".into()],
                },
                handle: None,
                capacity: Arc::new(Semaphore::new(8)),
                installed_grant: false,
                resolved: None,
            },
        );
        let generation = manager.inner.plugins["payer"]
            .bound_generation()
            .await
            .unwrap();
        let mut host = Self {
            manager,
            generation,
            handle: String::new(),
            paid,
            asked,
        };
        let Response::Responded { handle, .. } = host
            .send(None, "", "", BoundCallContext::starting_now())
            .await
        else {
            panic!("setup must respond")
        };
        host.handle = handle;
        host.paid.lock().unwrap().clear();
        host
    }

    fn require(&self, approvers: &[&str]) {
        self.manager
            .require_operation_approvals(&requiring(approvers, None));
    }

    async fn send(
        &self,
        handle: Option<String>,
        operation: &str,
        input: &str,
        context: BoundCallContext,
    ) -> Response {
        let request = BoundOperationRequest {
            binding: "wallet".into(),
            handle,
            operation: operation.into(),
            input_json: input.into(),
        };
        self.manager
            .bound_operation("payer", self.generation, request, context)
            .await
    }

    async fn pay(&self, context: BoundCallContext) -> Response {
        self.send(
            Some(self.handle.clone()),
            "pay",
            r#"{"amount_msat":1000}"#,
            context,
        )
        .await
    }

    async fn refusal(&self, context: BoundCallContext) -> String {
        let Response::NotDispatched { reason } = self.pay(context).await else {
            panic!("the payment must not be dispatched")
        };
        assert!(self.paid.lock().unwrap().is_empty(), "nothing was paid");
        reason
    }
}

fn requiring(approvers: &[&str], enabled: Option<bool>) -> MeshConfig {
    let mut config = MeshConfig::default();
    for name in approvers {
        let mut entry: crate::plugin::PluginConfigEntry =
            serde_json::from_value(serde_json::json!({ "name": name })).unwrap();
        entry.approve_operations = vec!["pay".into()];
        entry.enabled = enabled;
        config.plugins.push(entry);
    }
    config
}

fn soon() -> BoundCallContext {
    let mut context = BoundCallContext::starting_now();
    context.deadline = tokio::time::Instant::now() + Duration::from_millis(500);
    context
}

#[tokio::test]
async fn an_allowed_operation_is_dispatched_with_its_input_and_the_approver_sees_the_ids() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    host.require(&["rules"]);
    for _segment in ["deposit", "final"] {
        let mut context = BoundCallContext::starting_now();
        context.request_id = Some("request-1".into());
        assert!(matches!(
            host.pay(context).await,
            Response::Responded { .. }
        ));
    }
    assert_eq!(*host.paid.lock().unwrap(), [r#"{"amount_msat":1000}"#; 2]);
    let asked = host.asked.lock().unwrap().clone();
    assert_eq!(asked.len(), 2);
    for request in asked {
        let request: OperationApprovalRequest = serde_json::from_str(&request).unwrap();
        assert_eq!(request.caller, "payer");
        assert_eq!(request.operation, "pay");
        assert_eq!(request.input_json, r#"{"amount_msat":1000}"#);
        assert_eq!(request.request_id.as_deref(), Some("request-1"));
        assert_eq!(request.exchange_id, None);
    }
    host.manager.shutdown().await;
}

#[tokio::test]
async fn anything_but_allow_never_reaches_the_provider() {
    for (answer, expected) in [
        (Answer::Deny("over the cap"), "rules: over the cap"),
        (Answer::Error, "rules failed to decide"),
        (Answer::Garbage, "rules sent an unreadable decision"),
        (Answer::Raw("[true]"), "rules sent an unreadable decision"),
        (
            Answer::Raw("[true,null]"),
            "rules sent an unreadable decision",
        ),
        (Answer::Raw("{}"), "rules sent an unreadable decision"),
        (
            Answer::Raw(r#"{"allow":false,"allow":true}"#),
            "rules sent an unreadable decision",
        ),
        (
            Answer::Raw(r#"{"allow":true,"allow":false}"#),
            "rules sent an unreadable decision",
        ),
        (Answer::Silent, "rules did not answer in time"),
        // A crash closes the connection: unavailable, not allowed.
        (Answer::Crash, "rules is unavailable"),
    ] {
        let host = Host::start(&[("rules", answer)]).await;
        host.require(&["rules"]);
        assert_eq!(
            host.refusal(soon()).await,
            format!("approval refused: {expected}")
        );
        host.manager.shutdown().await;
    }
}

#[tokio::test]
async fn a_reason_the_caller_would_retry_on_is_never_passed_through_bare() {
    for reason in [
        "handle requires setup and identity revalidation",
        "provider not initialized",
    ] {
        let host = Host::start(&[("rules", Answer::Deny(reason))]).await;
        host.require(&["rules"]);
        assert_eq!(
            host.refusal(BoundCallContext::starting_now()).await,
            format!("approval refused: rules: {reason}")
        );
        host.manager.shutdown().await;
    }
}

#[tokio::test]
async fn every_approver_must_allow_and_a_missing_one_refuses() {
    let host = Host::start(&[("a", Answer::Allow), ("b", Answer::Deny("no"))]).await;
    host.require(&["a", "b"]);
    assert_eq!(
        host.refusal(BoundCallContext::starting_now()).await,
        "approval refused: b: no"
    );
    host.manager.shutdown().await;

    let host = Host::start(&[]).await;
    host.require(&["not-installed"]);
    assert_eq!(
        host.refusal(BoundCallContext::starting_now()).await,
        "approval refused: not-installed is unavailable"
    );
    host.manager.shutdown().await;
}

#[tokio::test]
async fn unlisted_operations_and_nodes_without_a_requirement_are_unchanged() {
    let host = Host::start(&[("rules", Answer::Deny("no"))]).await;
    assert!(matches!(
        host.pay(BoundCallContext::starting_now()).await,
        Response::Responded { .. }
    ));
    host.require(&["rules"]);
    assert!(matches!(
        host.send(
            Some(host.handle.clone()),
            "balance",
            "{}",
            BoundCallContext::starting_now()
        )
        .await,
        Response::Responded { .. }
    ));
    assert!(host.asked.lock().unwrap().is_empty());
    host.manager.shutdown().await;
}

#[tokio::test]
async fn an_expired_call_is_neither_asked_about_nor_dispatched() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    host.require(&["rules"]);
    let mut context = BoundCallContext::starting_now();
    context.deadline = tokio::time::Instant::now();
    assert_eq!(host.refusal(context).await, "binding deadline expired");
    assert!(host.asked.lock().unwrap().is_empty());
    host.manager.shutdown().await;
}

#[tokio::test]
async fn a_requirement_added_while_an_approval_is_outstanding_stops_the_dispatch() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    host.require(&["rules"]);
    // Hold the provider's admission so the call is approved but not yet sent.
    let pending = host.manager.inner.plugins["wallet"]
        .bound_test_pending()
        .await;
    let blocked = pending.lock().await;
    let paying = host.refusal(BoundCallContext::starting_now());
    let change = async {
        tokio::time::timeout(Duration::from_secs(20), async {
            while host.asked.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the approver is asked");
        host.require(&["later"]);
        drop(blocked);
    };
    let (reason, ()) = tokio::join!(paying, change);
    assert_eq!(reason, "approval refused: approval requirements changed");
    // Dropping it from the config does not lift it before a restart.
    host.manager
        .require_operation_approvals(&MeshConfig::default());
    assert_eq!(
        host.refusal(BoundCallContext::starting_now()).await,
        "approval refused: later is unavailable"
    );
    host.manager.shutdown().await;
}

#[tokio::test]
async fn a_disabled_approver_from_the_owner_config_refuses() {
    let config = requiring(&["rules"], Some(false));
    let specs = resolve_plugins(
        &config,
        PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
    )
    .unwrap();
    assert!(specs.externals.iter().all(|spec| spec.name != "rules"));
    let host = Host::start(&[]).await;
    host.manager.apply_exchange_grants(&config).await;
    // Applying a config without the caller's entry revokes a config binding,
    // so ask the registry and the gate directly.
    assert_eq!(
        host.manager
            .approve_bound_operation("payer", "pay", "{}", &BoundCallContext::starting_now())
            .await,
        Err("rules is disabled".into())
    );
    host.manager.shutdown().await;
}

/// A node starts without a plugin its config still names, but never lets
/// through what that plugin had to approve.
#[tokio::test]
async fn an_uninstalled_approver_lets_the_node_start_and_refuses() {
    let store = tempfile::tempdir().unwrap();
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::an_uninstalled_approver_lets_the_node_start_and_refuses"
        ),
        "MESH_LLM_PLUGIN_DIR",
        store.path().to_str().unwrap(),
    ) {
        return;
    }
    for settings in ["", "[plugin.settings]\ncap_msat = 1000\n"] {
        let config = crate::plugin::parse_config_toml(&format!(
            r#"
[[plugin]]
name = "rules"
approve_operations = ["pay"]
{settings}
[[plugin]]
name = "payer"
command = "/opt/payer"
[[plugin.operation_bindings]]
name = "wallet"
provider = "wallet"
profile = "one"
setup_operation = "open"
setup_input_json = "{{}}"
operations = ["pay", "balance"]
"#
        ))
        .unwrap();
        crate::plugin::check_approval_names(&config, &[], &[]).unwrap();
        let specs = resolve_plugins(
            &config,
            PluginHostMode {
                mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
            },
        )
        .unwrap();
        assert!(specs.externals.iter().all(|spec| spec.name != "rules"));
        let host = Host::start(&[]).await;
        // What the node start does with the config it just read.
        host.manager.apply_exchange_grants(&config).await;
        assert_eq!(
            host.manager
                .approve_bound_operation("payer", "pay", "{}", &BoundCallContext::starting_now())
                .await,
            Err("rules is unavailable".into())
        );
        host.manager.shutdown().await;
    }
}

#[tokio::test]
async fn a_crash_is_not_replayed_to_the_replacement_process() {
    static ASKED: AtomicUsize = AtomicUsize::new(0);
    let host = Host::start(&[("rules", Answer::CrashOnce(&ASKED))]).await;
    host.require(&["rules"]);
    assert_eq!(
        host.refusal(BoundCallContext::starting_now()).await,
        "approval refused: rules is unavailable"
    );
    assert_eq!(ASKED.load(Ordering::SeqCst), 1);
    host.manager.shutdown().await;
}

#[tokio::test]
async fn disabling_a_running_approver_refuses_until_restart() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    host.require(&["rules"]);
    assert!(matches!(
        host.pay(BoundCallContext::starting_now()).await,
        Response::Responded { .. }
    ));
    host.paid.lock().unwrap().clear();
    for enabled in [Some(false), Some(true)] {
        host.manager
            .require_operation_approvals(&requiring(&["rules"], enabled));
        assert_eq!(
            host.refusal(BoundCallContext::starting_now()).await,
            "approval refused: rules is disabled"
        );
    }
    host.manager.shutdown().await;
}

#[tokio::test]
async fn an_approver_disabled_while_the_request_queues_gets_no_input() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    host.require(&["rules"]);
    let pending = host.manager.inner.plugins["rules"]
        .bound_test_pending()
        .await;
    let blocked = pending.lock().await;
    let paying = host.refusal(BoundCallContext::starting_now());
    let disable = async {
        // Let the payment reach the held queue admission.
        tokio::time::sleep(Duration::from_millis(200)).await;
        host.manager
            .require_operation_approvals(&requiring(&["rules"], Some(false)));
        drop(blocked);
    };
    let (reason, ()) = tokio::join!(paying, disable);
    // Give a wrongly sent request time to arrive.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(host.asked.lock().unwrap().is_empty());
    assert_eq!(reason, "approval refused: rules is unavailable");
    host.manager.shutdown().await;
}

#[test]
fn a_requirement_cannot_be_added_between_the_last_check_and_the_send() {
    let manager = PluginManager::for_test_summaries(Vec::new());
    let approvals = &manager.inner.operation_approvals;
    let held = approvals.send_if_unchanged("pay", &[], || approvals.is_locked());
    assert_eq!(held, Some(true));
    assert!(!approvals.is_locked());
}

#[tokio::test]
async fn a_setup_refused_before_the_send_keeps_the_previous_handle() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    host.manager
        .inner
        .operation_approvals
        .require_operation("rules", "open");
    let pending = host.manager.inner.plugins["wallet"]
        .bound_test_pending()
        .await;
    let blocked = pending.lock().await;
    let setup = host.send(None, "", "", BoundCallContext::starting_now());
    let change = async {
        tokio::time::timeout(Duration::from_secs(20), async {
            while host.asked.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the approver is asked");
        host.manager
            .inner
            .operation_approvals
            .require_operation("later", "open");
        drop(blocked);
    };
    let (response, ()) = tokio::join!(setup, change);
    assert!(matches!(response, Response::NotDispatched { .. }));
    assert!(matches!(
        host.pay(BoundCallContext::starting_now()).await,
        Response::Responded { .. }
    ));
    host.manager.shutdown().await;
}

#[tokio::test]
async fn an_idle_requirement_stays_shown_until_its_binding_is_loaded() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    let status = || async {
        let all = host.manager.list().await;
        let rules = all.iter().find(|summary| summary.name == "rules");
        rules.and_then(|summary| summary.error.clone())
    };
    let mut granted = requiring(&["rules"], None);
    let payer = serde_json::json!({ "name": "payer", "operation_bindings": [{
        "name": "wallet", "provider": "wallet", "profile": "one",
        "setup_operation": "open", "setup_input_json": "{}",
        "operations": ["pay", "balance"],
    }]});
    granted.plugins.push(serde_json::from_value(payer).unwrap());
    host.manager.apply_exchange_grants(&granted).await;
    assert_eq!(status().await, None);
    // Revocation is immediate; a grant given back waits for a restart.
    let idle = "approve_operations 'pay' checks nothing right now: \
                no enabled plugin binding sends it";
    for config in [&requiring(&["rules"], None), &granted] {
        host.manager.apply_exchange_grants(config).await;
        assert_eq!(status().await.as_deref(), Some(idle));
    }
    host.manager.shutdown().await;
}

#[tokio::test]
async fn a_binding_nothing_can_dispatch_leaves_its_name_idle() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    let add = |caller: &str, provider: &str, capability: Option<&str>, operation: &str| {
        let mut registry = host.manager.inner.operation_bindings.0.lock().unwrap();
        let mut binding = registry[&("payer".into(), "wallet".into())].clone();
        binding.grant.provider = provider.into();
        binding.grant.capability = capability.map(Into::into);
        binding.grant.operations = vec![operation.into()];
        registry.insert((caller.into(), operation.into()), binding);
    };
    // A payer that failed to start, and a capability no plugin serves.
    add("ghost", "wallet", None, "refund");
    add("payer", "", Some("wallet.v1"), "sweep");
    let sendable = host.manager.sendable_operations().await;
    assert!(sendable.contains("pay"));
    assert!(!sendable.contains("refund") && !sendable.contains("sweep"));
    host.manager.shutdown().await;
}

#[tokio::test]
async fn an_approver_the_host_did_not_authenticate_is_not_asked() {
    let host = Host::start(&[("rules", Answer::Allow)]).await;
    host.require(&["rules"]);
    host.manager.inner.plugins["rules"]
        .drop_authentication_for_test()
        .await;
    assert_eq!(
        host.refusal(BoundCallContext::starting_now()).await,
        "approval refused: rules is unavailable"
    );
    assert!(host.asked.lock().unwrap().is_empty());
    host.manager.shutdown().await;
}

#[tokio::test]
async fn an_allow_that_arrives_late_is_refused() {
    let host = Host::start(&[("rules", Answer::Late)]).await;
    host.require(&["rules"]);
    assert_eq!(
        host.refusal(soon()).await,
        "approval refused: rules did not answer in time"
    );
    assert!(host.paid.lock().unwrap().is_empty());
    host.manager.shutdown().await;
}

#[tokio::test]
async fn a_plugin_without_the_approval_operation_is_named_in_the_refusal() {
    let host = Host::start(&[("rules", Answer::Unlisted)]).await;
    host.require(&["rules"]);
    assert_eq!(
        host.refusal(BoundCallContext::starting_now()).await,
        "approval refused: rules does not serve approve_operation"
    );
    assert!(host.asked.lock().unwrap().is_empty());
    host.manager.shutdown().await;
}
