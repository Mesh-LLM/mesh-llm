//! Translate Mesh configuration and observers into the Skippy lifecycle API.
use super::*;

struct NativeSkippyStartupAudit {
    ready: bool,
}

impl NativeSkippyStartupAudit {
    fn new() -> Self {
        record_native_skippy_operational_event(NativeSkippyOperationalEvent::RuntimeStartupStarted);
        Self { ready: false }
    }

    fn mark_ready(&mut self) {
        self.ready = true;
        record_native_skippy_operational_event(NativeSkippyOperationalEvent::RuntimeReady);
    }
}

impl Drop for NativeSkippyStartupAudit {
    fn drop(&mut self) {
        if !self.ready {
            record_native_skippy_operational_event(
                NativeSkippyOperationalEvent::RuntimeStartupFailed,
            );
        }
    }
}

impl SkippyModelHandle {
    pub(crate) fn output_activation_boundary(
        &self,
    ) -> Option<skippy_runtime::ActivationBoundaryDesc> {
        self.loaded.runtime.output_activation_boundary()
    }

    pub(super) fn resolved_mtp_source(
        native_mtp_enabled: bool,
        native_mtp_draft_model_path: Option<&Path>,
    ) -> MtpSource {
        if !native_mtp_enabled {
            MtpSource::Disabled
        } else if native_mtp_draft_model_path.is_some() {
            MtpSource::External
        } else {
            MtpSource::Integrated
        }
    }

    pub(crate) fn load(options: SkippyModelLoadOptions) -> Result<Self> {
        Self::load_with_hooks(options, None, survey::SurveyTelemetry::disabled())
    }

    pub(crate) fn load_with_hooks(
        options: SkippyModelLoadOptions,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        guardrail_telemetry: survey::SurveyTelemetry,
    ) -> Result<Self> {
        crate::system::native_runtime_requirement::ensure_native_runtime_available()?;
        audit_load(|| Self::load_local(options, hook_policy, guardrail_telemetry, None))
    }

    pub(crate) fn load_with_hooks_and_open_events(
        options: SkippyModelLoadOptions,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        model_open_events: Option<NativeModelOpenEvents>,
        guardrail_telemetry: survey::SurveyTelemetry,
    ) -> Result<Self> {
        crate::system::native_runtime_requirement::ensure_native_runtime_available()?;
        audit_load(|| {
            Self::load_local(options, hook_policy, guardrail_telemetry, model_open_events)
        })
    }

    fn build_local_runtime_options_from_stage_config(
        stage_config: StageConfig,
        options: &SkippyModelLoadOptions,
    ) -> EmbeddedRuntimeOptions {
        let mtp_source = Self::resolved_mtp_source(
            options.native_mtp_enabled,
            options
                .embedded_openai
                .as_ref()
                .and_then(|args| args.native_mtp_draft_model_path.as_deref()),
        );
        let mut runtime_options = EmbeddedRuntimeOptions::new(stage_config);
        runtime_options.n_threads = options.n_threads;
        runtime_options.n_threads_batch = options.n_threads_batch;
        runtime_options.mtp_source = mtp_source;
        runtime_options.metrics_otlp_grpc = options.telemetry.metrics_otlp_grpc.clone();
        runtime_options.telemetry_queue_capacity = options.telemetry.queue_capacity;
        runtime_options.telemetry_level = options.telemetry.level;
        runtime_options.session_lifecycle_observer = Some(Arc::new(
            runtime_events::SkippySessionRuntimeEventObserver::new(),
        ));
        runtime_options.receipts = options.receipts.clone().map(Into::into);
        runtime_options.local_stream_mode = options.local_stream_mode;
        runtime_options
    }

    fn build_local_runtime_options(
        options: &SkippyModelLoadOptions,
    ) -> Result<EmbeddedRuntimeOptions> {
        let stage_config = single_stage_config(options)?;
        Ok(Self::build_local_runtime_options_from_stage_config(
            stage_config,
            options,
        ))
    }

    fn load_local(
        options: SkippyModelLoadOptions,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        guardrail_telemetry: survey::SurveyTelemetry,
        model_open_events: Option<NativeModelOpenEvents>,
    ) -> Result<Self> {
        let runtime_options = Self::build_local_runtime_options(&options)?;
        let embedded_args = options.embedded_openai.unwrap_or_else(|| {
            resolver::ResolvedEmbeddedOpenAiArgs::direct_single_stage_defaults(
                options.model_id,
                options.default_max_tokens,
                options.generation_concurrency,
                options.native_mtp_enabled,
            )
        });
        Self::load_prepared(
            runtime_options,
            embedded_args,
            hook_policy,
            SkippyOpenAiGuardrailOptions::new(options.openai_guardrails, guardrail_telemetry),
            options.serving_hooks_factory,
            model_open_events,
        )
    }

    pub(crate) fn load_stage0_config(
        config: StageConfig,
        activation_width: i32,
        generation_concurrency: usize,
        default_max_tokens: u32,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        telemetry: SkippyTelemetryOptions,
        guardrails: SkippyOpenAiGuardrailOptions,
    ) -> Result<Self> {
        let model_id = config.model_id.clone();
        let native_mtp_enabled = config.native_mtp_enabled;
        Self::load_stage0_config_with_openai_args(
            config,
            resolver::ResolvedEmbeddedOpenAiArgs::embedded_stage_defaults(
                Some(model_id),
                default_max_tokens,
                generation_concurrency,
                activation_width,
                native_mtp_enabled,
            ),
            hook_policy,
            telemetry,
            guardrails,
        )
    }

    pub(crate) fn load_stage0_config_with_openai_args(
        config: StageConfig,
        embedded_args: resolver::ResolvedEmbeddedOpenAiArgs,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        telemetry: SkippyTelemetryOptions,
        guardrails: SkippyOpenAiGuardrailOptions,
    ) -> Result<Self> {
        let mtp_source = Self::resolved_mtp_source(
            config.native_mtp_enabled,
            embedded_args.native_mtp_draft_model_path.as_deref(),
        );
        let session_observer: Arc<dyn skippy_serving::runtime_state::SessionLifecycleObserver> =
            Arc::new(runtime_events::SkippySessionRuntimeEventObserver::new());
        let mut runtime_options = EmbeddedRuntimeOptions::new(config);
        runtime_options.mtp_source = mtp_source;
        runtime_options.metrics_otlp_grpc = telemetry.metrics_otlp_grpc.clone();
        runtime_options.telemetry_queue_capacity = telemetry.queue_capacity;
        runtime_options.telemetry_level = telemetry.level;
        runtime_options.session_lifecycle_observer = Some(session_observer);
        Self::load_stage0_runtime_options_with_openai_args(
            runtime_options,
            embedded_args,
            hook_policy,
            telemetry,
            guardrails,
            None,
        )
    }

    pub(crate) fn load_stage0_runtime_options_with_openai_args(
        runtime_options: EmbeddedRuntimeOptions,
        embedded_args: resolver::ResolvedEmbeddedOpenAiArgs,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        telemetry: SkippyTelemetryOptions,
        guardrails: SkippyOpenAiGuardrailOptions,
        serving_hooks_factory: Option<SharedModelServingHooksFactory>,
    ) -> Result<Self> {
        crate::system::native_runtime_requirement::ensure_native_runtime_available()?;
        audit_load(|| {
            Self::load_stage0_prepared(
                runtime_options,
                embedded_args,
                hook_policy,
                telemetry,
                guardrails,
                serving_hooks_factory,
                None,
            )
        })
    }

    pub(crate) fn load_stage0_runtime_options_with_openai_args_and_open_events(
        runtime_options: EmbeddedRuntimeOptions,
        embedded_args: resolver::ResolvedEmbeddedOpenAiArgs,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        telemetry: SkippyTelemetryOptions,
        model_open_events: Option<NativeModelOpenEvents>,
        guardrails: SkippyOpenAiGuardrailOptions,
        serving_hooks_factory: Option<SharedModelServingHooksFactory>,
    ) -> Result<Self> {
        crate::system::native_runtime_requirement::ensure_native_runtime_available()?;
        audit_load(|| {
            Self::load_stage0_prepared(
                runtime_options,
                embedded_args,
                hook_policy,
                telemetry,
                guardrails,
                serving_hooks_factory,
                model_open_events,
            )
        })
    }

    fn load_stage0_prepared(
        mut runtime_options: EmbeddedRuntimeOptions,
        mut embedded_args: resolver::ResolvedEmbeddedOpenAiArgs,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        telemetry: SkippyTelemetryOptions,
        guardrails: SkippyOpenAiGuardrailOptions,
        serving_hooks_factory: Option<SharedModelServingHooksFactory>,
        model_open_events: Option<NativeModelOpenEvents>,
    ) -> Result<Self> {
        configure_materialized_stage_cache();
        let config = &mut runtime_options.config;
        anyhow::ensure!(
            config.load_mode != LoadMode::LayerPackage,
            "layer-package schema v1 is offline-only; split serving requires package-v2 graph admission"
        );
        if config.kv_cache.is_none() {
            config.kv_cache =
                family_policy_for_stage_config(config).stage_kv_cache_config_for_stage(config);
        }
        if config.downstream.is_none() {
            embedded_args.activation_width = 0;
        }
        // The existing stage path supplies its serving telemetry separately.
        let mut request = Self::model_load_request(
            runtime_options,
            embedded_args,
            hook_policy,
            &guardrails,
            serving_hooks_factory,
            skippy_api::serving::ModelOpenEvents::Disabled,
        )?;
        request.serving_telemetry = Some(telemetry);
        let model =
            Self::finish_load_with_open_events(request, guardrails.config, model_open_events)?;
        register_stage0_compute_meter(&model.config.run_id, &model.loaded.runtime);
        Ok(model)
    }

    fn load_prepared(
        runtime_options: EmbeddedRuntimeOptions,
        embedded_args: resolver::ResolvedEmbeddedOpenAiArgs,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        guardrails: SkippyOpenAiGuardrailOptions,
        serving_hooks_factory: Option<SharedModelServingHooksFactory>,
        model_open_events: Option<NativeModelOpenEvents>,
    ) -> Result<Self> {
        let request = Self::model_load_request(
            runtime_options,
            embedded_args,
            hook_policy,
            &guardrails,
            serving_hooks_factory,
            skippy_api::serving::ModelOpenEvents::Disabled,
        )?;
        Self::finish_load_with_open_events(request, guardrails.config, model_open_events)
    }

    fn model_load_request(
        runtime: EmbeddedRuntimeOptions,
        openai: resolver::ResolvedEmbeddedOpenAiArgs,
        hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
        guardrails: &SkippyOpenAiGuardrailOptions,
        hooks_factory: Option<SharedModelServingHooksFactory>,
        open_events: skippy_api::serving::ModelOpenEvents,
    ) -> Result<skippy_api::serving::ModelLoadRequest> {
        Ok(skippy_api::serving::ModelLoadRequest {
            runtime,
            openai,
            open_events,
            hooks_factory,
            hook_policy,
            generation_observer: Some(Arc::new(
                runtime_events::SkippyGenerationRuntimeEventAdapter::new(),
            )),
            kv_observer: Some(Arc::new(runtime_events::SkippyKvRuntimeEventObserver::new())),
            guardrails: guardrails.config.clone(),
            guardrail_telemetry: guardrails.telemetry.guardrail_sink(),
            downstream_wire_condition: benchmark_downstream_wire_condition()?,
            serving_telemetry: None,
            l3_manager: crate::runtime::kv_disk_config::node_kv_disk_manager(),
        })
    }

    fn finish_load(
        request: skippy_api::serving::ModelLoadRequest,
        openai_guardrails: Option<InferenceGuardrailsConfig>,
    ) -> Result<Self> {
        let loaded = request.load()?;
        Ok(Self {
            backend: loaded.backend.clone(),
            config: loaded.config.clone(),
            thinking: loaded.thinking.clone(),
            openai_guardrails,
            started_at_unix_nanos: now_unix_nanos(),
            status: Arc::new(Mutex::new(HandleState {
                state: SkippyModelState::Ready,
                stopped_at_unix_nanos: None,
                last_error: None,
            })),
            loaded,
        })
    }

    fn finish_load_with_open_events(
        mut request: skippy_api::serving::ModelLoadRequest,
        openai_guardrails: Option<InferenceGuardrailsConfig>,
        model_open_events: Option<NativeModelOpenEvents>,
    ) -> Result<Self> {
        let (open_events, settlement) = model_open_observer::model_open_events(model_open_events);
        request.open_events = open_events;
        let loaded = Self::finish_load(request, openai_guardrails);
        settlement.finish(match loaded {
            Ok(_) => ModelOpenReturn::Succeeded,
            Err(_) => ModelOpenReturn::Failed,
        });
        loaded
    }
}

fn audit_load(load: impl FnOnce() -> Result<SkippyModelHandle>) -> Result<SkippyModelHandle> {
    let mut audit = NativeSkippyStartupAudit::new();
    let model = load().map_err(lost_gpu::explain)?;
    audit.mark_ready();
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_inference_api::LocalStreamMode;

    #[test]
    fn build_local_runtime_options_propagates_local_stream_mode() {
        let legacy = SkippyModelLoadOptions::for_direct_gguf("test-model", "test-model.gguf");
        let legacy_runtime = SkippyModelHandle::build_local_runtime_options_from_stage_config(
            StageConfig::default(),
            &legacy,
        );
        assert_eq!(legacy_runtime.local_stream_mode, LocalStreamMode::Legacy);

        let experimental = legacy.with_local_stream_mode(LocalStreamMode::ExperimentalStreaming);
        let experimental_runtime = SkippyModelHandle::build_local_runtime_options_from_stage_config(
            StageConfig::default(),
            &experimental,
        );
        assert_eq!(
            experimental_runtime.local_stream_mode,
            LocalStreamMode::ExperimentalStreaming
        );
    }
}
