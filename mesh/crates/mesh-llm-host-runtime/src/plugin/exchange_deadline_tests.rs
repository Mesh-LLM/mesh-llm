//! Concurrent hooks keep their own negotiated deadlines.
use super::*;
use crate::plugin::{InProcessPlugins, config};
use mesh_llm_plugin::{
    PluginMetadata, PluginRuntime, SimplePlugin, openai_exchange::openai_exchange_hook,
};

async fn manager_with_two_hooks() -> PluginManager {
    let mut externals = Vec::new();
    let mut runners = InProcessPlugins::default();
    for (name, deadline_ms) in [("short", 250), ("long", 30_000)] {
        let mut spec = config::in_process_builtin_spec(name);
        spec.startup.optional = false;
        spec.openai_exchange_grant = Some(Box::new(OpenAiExchangeGrant {
            endpoints: vec!["chat_completions".into()],
            phases: vec!["request_received".into(), "backend_selected".into()],
            metadata: true,
            deadline_ms,
            max_body_bytes: 1024,
            max_queue_bytes: 1024,
            max_in_flight: 1,
            failure_policy: OpenAiExchangeFailurePolicy::Required,
            ..Default::default()
        }));
        externals.push(spec);
        runners = runners.with(
            name,
            Arc::new(move |stream| {
                let mut hook = openai_exchange_hook("observe");
                hook.deadline_ms = 30_000;
                let metadata = PluginMetadata::new(
                    name,
                    "1.0.0",
                    mesh_llm_plugin::plugin_server_info(
                        name,
                        "1.0.0",
                        name,
                        "Observer",
                        None::<String>,
                    ),
                )
                .with_manifest(mesh_llm_plugin::plugin_manifest![hook]);
                let plugin =
                    SimplePlugin::new(metadata).with_openai_exchange_handler(move |_, event, _| {
                        Box::pin(async move {
                            if name == "long" || event["attempt"] == 2 {
                                tokio::time::sleep(Duration::from_millis(500)).await;
                            }
                            Ok(OpenAiExchangeDecision {
                                annotations: vec![("seen".into(), "yes".into())],
                                ..Default::default()
                            })
                        })
                    });
                Box::pin(PluginRuntime::run_with_stream(plugin, stream))
            }),
        );
    }
    let (tx, _rx) = tokio::sync::mpsc::channel(4);
    PluginManager::start_with_in_process(
        &config::ResolvedPlugins {
            externals,
            inactive: Vec::new(),
        },
        config::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        tx,
        runners,
    )
    .await
    .unwrap()
}

#[tokio::test(start_paused = true)]
async fn concurrent_hooks_keep_their_own_deadlines() {
    let manager = manager_with_two_hooks().await;
    let mut event = request_event(
        "deadlines".into(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        b"{}",
        Default::default(),
        false,
    );
    let (mut session, admission) = ExchangeSession::begin(&manager, event.clone()).await;
    assert_eq!(admission.error_status(), None);
    assert_eq!(admission.annotations.len(), 2);

    event["phase"] = json!("backend_selected");
    event["attempt"] = json!(1);
    let selected = manager.exchange_phase(event.clone()).await;
    assert_eq!(selected.error_status(), None);
    assert_eq!(selected.annotations.len(), 2);

    // Both hooks take 500 ms now. Only the short grant should expire.
    event["attempt"] = json!(2);
    let late = manager.exchange_phase(event).await;
    assert_eq!(late.error_status(), Some(503));
    // Neither may deny, yet a required one just stopped an exchange.
    assert!(manager.has_admission_hooks().await);
    assert!(late.annotations.contains_key("long.seen"));
    assert!(!late.annotations.contains_key("short.seen"));
    session.finish("completed").await;
    manager.shutdown().await;
}
