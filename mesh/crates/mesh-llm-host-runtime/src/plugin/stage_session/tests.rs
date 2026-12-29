use super::*;
use crate::plugin::{InProcessPluginRunner, InProcessPlugins, config};
use mesh_llm_plugin::stage_session::{StageRole, stage_session};
use mesh_llm_plugin::{
    PluginMetadata, PluginRuntime, SimplePlugin, plugin_manifest, plugin_server_info,
};
use tokio::sync::mpsc;

const NAME: &str = "stage-session";

fn metadata() -> PluginMetadata {
    PluginMetadata::new(
        NAME,
        "1.0.0",
        plugin_server_info(NAME, "1.0.0", "Fixture", "Session test", None::<String>),
    )
}

async fn start(plugin: SimplePlugin) -> PluginManager {
    let runner: InProcessPluginRunner =
        Arc::new(move |stream| Box::pin(PluginRuntime::run_with_stream(plugin.clone(), stream)));
    let mut spec = config::in_process_builtin_spec(NAME);
    spec.startup.optional = false;
    let (mesh_tx, _mesh_rx) = mpsc::channel(8);
    PluginManager::start_with_in_process(
        &config::ResolvedPlugins {
            externals: vec![spec],
            inactive: Vec::new(),
        },
        config::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
        InProcessPlugins::default().with(NAME, runner),
    )
    .await
    .unwrap()
}

/// Test the same capability handshake, generation pin and SDK dispatch as a
/// launched process, over a host-owned stream.
pub(crate) async fn test_stage_session_manager(
    limit: u64,
) -> (PluginManager, mpsc::UnboundedReceiver<StageSessionEvent>) {
    let (events, receiver) = mpsc::unbounded_channel();
    let plugin = SimplePlugin::new(metadata().with_manifest(plugin_manifest![stage_session()]))
        .with_stage_session(move |event, _| {
            let decision = match &event {
                StageSessionEvent::Authorize { work_limit, .. } if *work_limit <= limit => {
                    StageSessionDecision::Allow {
                        work_limit: *work_limit,
                    }
                }
                StageSessionEvent::Authorize { .. } => StageSessionDecision::Deny,
                StageSessionEvent::Finish { .. } => StageSessionDecision::Recorded,
            };
            let _ = events.send(event);
            Box::pin(async move { Ok(decision) })
        });
    (start(plugin).await, receiver)
}

fn binding() -> StageSession {
    StageSession {
        role: StageRole::Worker,
        buyer_id: "buyer".into(),
        worker_id: "worker".into(),
        attempt_id: "attempt".into(),
        topology_id: "topology".into(),
        run_id: "run".into(),
        model_revision: "revision".into(),
        stage_id: "stage".into(),
        layer_start: 4,
        layer_end: 8,
    }
}

#[tokio::test]
async fn one_binding_serializes_duplicate_grants_and_reports_actual_work_once() {
    let (manager, mut events) = super::test_stage_session_manager(512).await;
    let hook = manager.stage_session_hook(NAME).await.unwrap();
    let session = binding();
    let other = hook.clone();
    let (first, retry) = tokio::join!(
        hook.authorize(&session, 256),
        other.authorize(&session, 256)
    );
    first.unwrap();
    retry.unwrap();
    let mut changed = session.clone();
    changed.buyer_id = "other".into();
    assert!(hook.authorize(&changed, 512).await.is_err());
    hook.authorize(&session, 512).await.unwrap();
    assert!(hook.authorize(&session, 513).await.is_err());
    let usage = StageUsage {
        prefill_tokens: 233,
        decode_tokens: 6,
        verify_tokens: 3,
    };
    hook.finish(&session, usage, StageOutcome::Failed)
        .await
        .unwrap();
    assert!(
        other
            .finish(&session, usage, StageOutcome::Completed)
            .await
            .is_err()
    );
    assert!(other.authorize(&session, 512).await.is_err());
    for work_limit in [256, 512, 513] {
        assert_eq!(
            events.try_recv().unwrap(),
            StageSessionEvent::Authorize {
                session: session.clone(),
                work_limit
            }
        );
    }
    assert_eq!(
        events.try_recv().unwrap(),
        StageSessionEvent::Finish {
            session,
            usage: Some(usage),
            outcome: StageOutcome::Failed,
        }
    );
    assert!(events.try_recv().is_err());
    manager.shutdown().await;
}

#[tokio::test]
async fn unconfirmed_worker_usage_is_absent_even_with_default_counters() {
    let (manager, mut events) = test_stage_session_manager(256).await;
    let hook = manager.stage_session_hook(NAME).await.unwrap();
    let mut session = binding();
    session.role = StageRole::Buyer;
    hook.authorize(&session, 256).await.unwrap();
    events.try_recv().unwrap();
    hook.finish(&session, StageUsage::default(), StageOutcome::Unknown)
        .await
        .unwrap();
    assert_eq!(
        events.try_recv().unwrap(),
        StageSessionEvent::Finish {
            session,
            usage: None,
            outcome: StageOutcome::Unknown,
        }
    );
    manager.shutdown().await;
}

#[tokio::test]
async fn missing_handler_or_capability_cannot_approve_work() {
    let manager = start(SimplePlugin::new(metadata())).await;
    assert!(manager.stage_session_hook(NAME).await.is_err());
    manager.shutdown().await;

    let manager = start(SimplePlugin::new(
        metadata().with_manifest(plugin_manifest![stage_session()]),
    ))
    .await;
    assert!(manager.stage_session_hook("other").await.is_err());
    let hook = manager.stage_session_hook(NAME).await.unwrap();
    assert!(hook.authorize(&binding(), 256).await.is_err());
    manager.shutdown().await;
}

#[tokio::test]
async fn restarted_plugin_cannot_inherit_an_open_session() {
    let (manager, mut events) = test_stage_session_manager(512).await;
    let hook = manager.stage_session_hook(NAME).await.unwrap();
    hook.authorize(&binding(), 256).await.unwrap();
    events.try_recv().unwrap();
    let plugin = &manager.inner.plugins[NAME];
    plugin
        .handle_runtime_failure(Some(hook.generation), "lost process".into())
        .await;
    plugin.ensure_running().await.unwrap();
    let replacement = manager.stage_session_hook(NAME).await.unwrap();
    assert_ne!(hook.generation, replacement.generation);
    assert!(hook.authorize(&binding(), 512).await.is_err());
    assert!(
        hook.finish(&binding(), StageUsage::default(), StageOutcome::Failed)
            .await
            .is_err()
    );
    assert!(events.try_recv().is_err());
    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn wrong_ceiling_and_stalled_terminal_report_fail_closed() {
    let plugin = SimplePlugin::new(metadata().with_manifest(plugin_manifest![stage_session()]))
        .with_stage_session(|event, _| {
            Box::pin(async move {
                match event {
                    StageSessionEvent::Authorize { .. } => {
                        Ok(StageSessionDecision::Allow { work_limit: 256 })
                    }
                    StageSessionEvent::Finish { .. } => std::future::pending().await,
                }
            })
        });
    let manager = start(plugin).await;
    let hook = manager.stage_session_hook(NAME).await.unwrap();
    hook.authorize(&binding(), 256).await.unwrap();
    assert!(hook.authorize(&binding(), 512).await.is_err());
    let start = Instant::now();
    assert!(
        hook.finish(&binding(), StageUsage::default(), StageOutcome::Cancelled)
            .await
            .is_err()
    );
    assert!(start.elapsed() >= DEADLINE);
    let plugin = &manager.inner.plugins[NAME];
    assert!(plugin.bound_test_pending().await.lock().await.is_empty());
    manager.shutdown().await;
}

#[tokio::test]
#[ignore = "set STAGE_SESSION_EXAMPLE to the built stage-session SDK example"]
async fn stage_session_example_runs_as_an_authenticated_child() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let log = directory.path().join("events.jsonl");
    let mut spec = config::in_process_builtin_spec(NAME);
    spec.command = std::env::var("STAGE_SESSION_EXAMPLE")?;
    spec.startup.optional = false;
    spec.env
        .insert("STAGE_SESSION_LOG".into(), log.display().to_string());
    spec.env.insert("STAGE_SESSION_LIMIT".into(), "256".into());
    let (mesh_tx, _mesh_rx) = mpsc::channel(8);
    let manager = PluginManager::start(
        &config::ResolvedPlugins {
            externals: vec![spec],
            inactive: Vec::new(),
        },
        config::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
    )
    .await?;
    let hook = manager.stage_session_hook(NAME).await?;
    let session = binding();
    hook.authorize(&session, 256).await?;
    hook.authorize(&session, 256).await?;
    assert!(hook.authorize(&session, 512).await.is_err());
    let usage = StageUsage {
        prefill_tokens: 240,
        decode_tokens: 16,
        verify_tokens: 0,
    };
    hook.finish(&session, usage, StageOutcome::Failed).await?;
    manager.shutdown().await;
    let events = std::fs::read_to_string(log)?
        .lines()
        .map(serde_json::from_str::<StageSessionEvent>)
        .collect::<serde_json::Result<Vec<_>>>()?;
    assert_eq!(
        events,
        vec![
            StageSessionEvent::Authorize {
                session: session.clone(),
                work_limit: 256
            },
            StageSessionEvent::Authorize {
                session: session.clone(),
                work_limit: 512
            },
            StageSessionEvent::Finish {
                session,
                usage: Some(usage),
                outcome: StageOutcome::Failed
            }
        ]
    );
    Ok(())
}
