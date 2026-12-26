//! Bind the coordinator's serving hooks to the generation being loaded.
use super::{SplitGenerationLoadSettings, SplitGenerationLoadSpec};
use crate::inference::skippy;
use crate::runtime::local::skippy_native_model_open_events;
use anyhow::{Context, Result};
use mesh_llm_events::{OutputEvent, emit_event};

pub(super) async fn load(
    spec: &SplitGenerationLoadSpec<'_>,
    settings: &SplitGenerationLoadSettings<'_>,
    runtime_options: skippy_serving::EmbeddedRuntimeOptions,
    load: &skippy::StageLoadRequest,
) -> Result<skippy::SkippyModelHandle> {
    let node = spec.node.clone();
    let model = spec.model_ref.to_owned();
    let openai = settings.embedded_openai.clone();
    let telemetry = spec.skippy_telemetry.clone();
    let guardrail_telemetry = spec.survey_telemetry.clone();
    let hooks = node
        .stage_session_hooks(load, spec.serving_hooks_factory.clone())
        .await?;
    let guardrails =
        skippy::skippy_openai_guardrails_for_policy_handle(spec.openai_guardrail_policy.clone());
    let _ = emit_event(OutputEvent::ModelLoading {
        model: model.clone(),
        source: None,
    });
    let handle = tokio::task::spawn_blocking(move || {
        skippy::SkippyModelHandle::load_stage0_runtime_options_with_openai_args_and_open_events(
            runtime_options,
            openai,
            Some(crate::plugin::exchange_policy::compose_node_hooks(node)),
            telemetry,
            // Split loads have no single-node LoadOperation to correlate.
            Some(skippy_native_model_open_events(model, None)),
            skippy::SkippyOpenAiGuardrailOptions::new(Some(guardrails), guardrail_telemetry),
            hooks,
        )
    })
    .await
    .context("join load skippy stage0 config task")??;
    spec.node.live_request_defaults.sync_after_load(
        spec.model_ref,
        settings.live_defaults_generation,
        &spec.node.live_request_defaults.serving_backends(),
    );
    Ok(handle)
}
