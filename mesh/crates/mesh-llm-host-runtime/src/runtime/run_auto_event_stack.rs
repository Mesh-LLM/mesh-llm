//! Installs and tears down the mesh-serve runtime-event stack (engine,
//! drain-loop driver, OTLP telemetry consumer, and presentation subscriber)
//! as one unit during `run_auto` startup.

use std::sync::Arc;

use anyhow::Result;

use crate::plugin;
use crate::runtime::survey;

/// Installs the mesh-serve path's runtime-event stack -- engine,
/// drain-loop driver, OTLP telemetry consumer, and presentation subscriber
/// -- as one unit. The fallible trial selector is resolved before the global
/// engine is installed, so a rejected startup option cannot replace an
/// existing embedded runtime's engine.
///
/// The stack retains the engine and owns both task handles while startup is
/// fallible. `run_auto` transfers those optional handles to the established
/// lifecycle shutdown only after all fallible setup has completed; early
/// errors therefore stop and await both tasks before the process-global
/// engine is cleared. Runtime-event telemetry deliberately has no retained
/// task handle: its workers use the telemetry module's weak-engine lifetime
/// contract and are independent of this startup stack.
/// Everything the runtime-event system installs at startup.
///
/// `engine` is `None` in the `off` trial mode, and then so is everything
/// else: no driver, no presentation subscriber, no telemetry consumer.
/// That is what makes `off` a real measurement rather than another bypass
/// -- with no engine installed, every producer's `runtime_event_engine()`
/// returns `None` and emitting an event is one `Option` check.
pub(super) struct RunAutoRuntimeEventStack {
    pub(super) engine: Option<Arc<crate::runtime_events::engine::RuntimeEventEngine>>,
    pub(super) driver: Option<crate::runtime_events::driver::EngineDriverHandle>,
    pub(super) presentation_subscriber: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for RunAutoRuntimeEventStack {
    fn drop(&mut self) {
        // `EngineDriverHandle::drop` aborts its task. A raw presentation
        // JoinHandle detaches on drop, so request cancellation explicitly for
        // cancellation/panic paths that cannot reach async cleanup.
        if let Some(handle) = self.presentation_subscriber.as_ref() {
            handle.abort();
        }
    }
}

pub(super) fn install_run_auto_runtime_event_stack(
    config: &plugin::MeshConfig,
) -> Result<RunAutoRuntimeEventStack> {
    install_run_auto_runtime_event_stack_with_selector(
        config,
        mesh_llm_config::event_system_progress_diagnostic_bypass_enabled,
        mesh_llm_config::event_system_off,
    )
}

pub(super) fn install_run_auto_runtime_event_stack_with_selector(
    config: &plugin::MeshConfig,
    resolve_progress_diagnostic_class_bypass: impl FnOnce() -> Result<bool>,
    resolve_off: impl FnOnce() -> Result<bool>,
) -> Result<RunAutoRuntimeEventStack> {
    // Task 19: the hidden, TEST-ONLY `off` selector. Nothing is installed,
    // so nothing downstream of an engine exists to install either. An
    // invalid selector value is still a hard startup error rather than a
    // silent fallback (see `mesh_llm_config::env_overrides`).
    if resolve_off()? {
        return Ok(RunAutoRuntimeEventStack {
            engine: None,
            driver: None,
            presentation_subscriber: None,
        });
    }
    // Task 9: the runtime-event engine is installed here too (not only for
    // `--local-model-only`) so `LoadOperation`/`UnloadOperation` in
    // `runtime/model_lifecycle/{load,unload}.rs` are live on the mesh path.
    // Task 14: the presentation subscriber attaches from this call, the
    // full mesh-serve/TUI path -- deliberately NOT on the
    // `--local-model-only` path, which keeps its own documented "zero
    // management subscribers" invariant (see `run_local_model_only`). A
    // capacity-exhausted attach degrades to no presentation rather than
    // failing startup.
    // Task 19: the hidden, TEST-ONLY `event-disabled` A/B certification
    // selector. `event_system_progress_diagnostic_bypass_enabled()` is
    // `false` unless BOTH `MESH_LLM_BENCHMARK_TUNE_TRIAL=1` and
    // `MESH_LLM_EVENT_SYSTEM_TRIAL_MODE=event-disabled` are set, so this is
    // a no-op on every normal startup; an invalid selector value is a hard
    // startup error rather than a silent fallback (see
    // `mesh_llm_config::env_overrides`).
    let progress_diagnostic_class_bypass = resolve_progress_diagnostic_class_bypass()?;
    let engine = crate::runtime_events::engine::RuntimeEventEngine::new();
    engine.set_progress_diagnostic_class_bypass(progress_diagnostic_class_bypass);
    crate::runtime_events::install_runtime_event_engine(engine.clone());
    #[cfg(feature = "dynamic-native-runtime")]
    crate::system::native_runtime_events::replay_deferred_resolution(&engine);
    // Task 3: the engine-owned driver is the process's one production
    // drain loop (defect D3 -- previously nothing but the presentation
    // subscriber's own tick ever drained anything, and that tick is now a
    // pure consumer; see `runtime_events::driver`'s module doc). Spawned
    // immediately after install, same as the presentation subscriber below.
    let driver = crate::runtime_events::driver::spawn_engine_driver(engine.clone());
    // Task 16: the OTLP-specific runtime-event telemetry consumer. Reuses
    // `[telemetry]` config the same way `survey::SurveyTelemetry::start`
    // does; a disabled or failed exporter degrades to a no-op instance and
    // never affects startup. Installs its sample queue onto `engine`
    // itself, so every real producer's `try_submit` (which already funnels
    // through that engine) feeds the ingress-latency and class-outcome
    // instruments -- see `survey/runtime_events.rs`'s doc.
    let _telemetry = survey::runtime_events::RuntimeEventTelemetry::start(config, &engine);
    let presentation_subscriber =
        crate::runtime_events::presentation::spawn_presentation_subscriber(&engine)
            .inspect_err(|_| {
                tracing::warn!(
                    "presentation subscriber attach failed: engine subscriber capacity exhausted"
                );
            })
            .ok();
    Ok(RunAutoRuntimeEventStack {
        engine: Some(engine),
        driver: Some(driver),
        presentation_subscriber,
    })
}

pub(super) async fn cleanup_run_auto_runtime_event_stack(stack: &mut RunAutoRuntimeEventStack) {
    if let Some(driver) = stack.driver.take() {
        driver.stop_and_wait().await;
    }
    if let Some(presentation_subscriber) = stack.presentation_subscriber.take() {
        presentation_subscriber.abort();
        let _ = presentation_subscriber.await;
    }
    if let Some(engine) = stack.engine.as_ref() {
        crate::runtime_events::clear_runtime_event_engine_if_owned(engine);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{
        cleanup_run_auto_runtime_event_stack, install_run_auto_runtime_event_stack_with_selector,
    };
    use crate::plugin::MeshConfig;
    use crate::runtime_events::engine::RuntimeEventEngine;
    use crate::runtime_events::{
        clear_runtime_event_engine, install_runtime_event_engine, runtime_event_engine,
    };

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn invalid_selector_does_not_replace_existing_engine() {
        clear_runtime_event_engine();
        let existing = RuntimeEventEngine::new();
        install_runtime_event_engine(existing.clone());

        let result = install_run_auto_runtime_event_stack_with_selector(
            &MeshConfig::default(),
            || Err(anyhow::anyhow!("invalid selector")),
            || Ok(false),
        );

        assert!(result.is_err(), "invalid selector must fail startup");
        let installed = runtime_event_engine().expect("existing engine remains installed");
        assert!(Arc::ptr_eq(&installed, &existing));
        clear_runtime_event_engine();
    }

    /// `off` installs nothing at all: no engine, and therefore no driver,
    /// no presentation subscriber, and no telemetry consumer.
    ///
    /// This is the difference between `off` and `event-disabled`. The
    /// latter still installs every one of those and only bypasses two
    /// delivery classes at the submit boundary, which is why it cannot
    /// measure what the event system costs in total.
    #[tokio::test]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn off_mode_installs_no_engine_and_nothing_downstream_of_one() {
        clear_runtime_event_engine();

        let mut stack = install_run_auto_runtime_event_stack_with_selector(
            &MeshConfig::default(),
            || Ok(false),
            || Ok(true),
        )
        .expect("off mode must start cleanly");

        assert!(stack.engine.is_none(), "off must install no engine");
        assert!(stack.driver.is_none(), "no engine means no driver");
        assert!(
            stack.presentation_subscriber.is_none(),
            "no engine means no presentation subscriber"
        );
        assert!(
            runtime_event_engine().is_none(),
            "a producer's engine lookup must be None, so emitting an event is \
             one Option check"
        );

        // Cleanup is a no-op rather than a panic: there is nothing to stop.
        cleanup_run_auto_runtime_event_stack(&mut stack).await;
        assert!(runtime_event_engine().is_none());
    }

    /// `off` and `event-disabled` are not the same thing, asserted
    /// directly: the bypass mode still installs the whole stack.
    #[tokio::test]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn event_disabled_still_installs_the_whole_stack() {
        clear_runtime_event_engine();

        let mut stack = install_run_auto_runtime_event_stack_with_selector(
            &MeshConfig::default(),
            || Ok(true),
            || Ok(false),
        )
        .expect("event-disabled must start cleanly");

        assert!(
            stack.engine.is_some(),
            "event-disabled bypasses two classes at the submit boundary; it \
             does not remove the engine"
        );
        assert!(stack.driver.is_some());
        cleanup_run_auto_runtime_event_stack(&mut stack).await;
    }

    #[tokio::test]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn cleanup_of_retained_stack_releases_both_owned_tasks() {
        clear_runtime_event_engine();
        let mut stack = install_run_auto_runtime_event_stack_with_selector(
            &MeshConfig::default(),
            || Ok(false),
            || Ok(false),
        )
        .expect("representative startup stack");
        let weak_engine = Arc::downgrade(stack.engine.as_ref().expect("engine installed"));

        cleanup_run_auto_runtime_event_stack(&mut stack).await;

        assert!(stack.driver.is_none(), "driver ownership must be consumed");
        assert!(
            stack.presentation_subscriber.is_none(),
            "presentation ownership must be consumed"
        );
        assert!(
            runtime_event_engine().is_none(),
            "early startup cleanup must clear the installed engine"
        );

        drop(stack);
        assert!(
            weak_engine.upgrade().is_none(),
            "awaited startup task cleanup must release both task engine references"
        );
    }
}
