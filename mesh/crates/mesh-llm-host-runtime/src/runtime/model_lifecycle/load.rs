use super::*;
use crate::inference::skippy;
use crate::runtime::startup_models::chosen_cache_types;
use anyhow::Context;
use std::path::{Path, PathBuf};

/// A cold load takes model settings from the applied file and process settings
/// from startup. Keep a device selector with the assignment that validated it.
pub(crate) async fn effective_model_load_config(
    node: &mesh::Node,
    options: &RuntimeOptions,
    startup: &plugin::MeshConfig,
) -> plugin::MeshConfig {
    let applied = node.applied_config().await;
    let assignment_changed = startup.gpu.assignment != applied.gpu.assignment;
    let mut config = plugin::MeshConfig {
        source_directory: applied.source_directory,
        defaults: applied.defaults,
        models: applied.models,
        request_tiers: applied.request_tiers,
        ..startup.clone()
    };
    config.runtime.kv_cache.disk.budget_mib = applied.runtime.kv_cache.disk.budget_mib;
    config.runtime.kv_cache.disk.minimum_free_mib = applied.runtime.kv_cache.disk.minimum_free_mib;
    if assignment_changed {
        let startup_hardware = startup
            .defaults
            .as_ref()
            .and_then(|defaults| defaults.hardware.as_ref());
        if let Some(defaults) = &mut config.defaults {
            keep_startup_device(&mut defaults.hardware, startup_hardware);
        } else if startup_hardware.is_some_and(|hardware| hardware.device.is_some()) {
            let defaults = config.defaults.get_or_insert_with(Default::default);
            keep_startup_device(&mut defaults.hardware, startup_hardware);
        }
    }
    for model in &mut config.models {
        let startup_entry = startup.models.iter().find(|entry| {
            entry.provider == model.provider
                && entry.model == model.model
                && entry.variant == model.variant
        });
        if let Some(entry) = startup_entry {
            model.lifecycle = entry.lifecycle.clone();
        }
        if assignment_changed {
            model.gpu_id = startup_entry.and_then(|entry| entry.gpu_id.clone());
            model.gpu_id_from_legacy_shim =
                startup_entry.is_some_and(|entry| entry.gpu_id_from_legacy_shim);
            keep_startup_device(
                &mut model.hardware,
                startup_entry.and_then(|entry| entry.hardware.as_ref()),
            );
        }
    }
    let _ = super::super::run_auto::apply_cli_config_overrides(&mut config, options);
    config
}

fn keep_startup_device(
    hardware: &mut Option<mesh_llm_config::HardwareConfig>,
    startup: Option<&mesh_llm_config::HardwareConfig>,
) {
    let device = startup.and_then(|hardware| hardware.device.clone());
    if hardware.is_some() || device.is_some() {
        hardware.get_or_insert_with(Default::default).device = device;
    }
}

fn audit_runtime_model_load_result<T>(
    result: Result<T>,
    context: OperationalAuditContext,
    load_started: Instant,
) -> Result<T> {
    result.inspect_err(|_| {
        record_runtime_operational_event_with_context(
            RuntimeOperationalEvent::ModelLoadFailed,
            context
                .outcome("failed")
                .duration_ms(u64::try_from(load_started.elapsed().as_millis()).unwrap_or(u64::MAX)),
        );
    })
}

fn record_runtime_model_load_terminal(
    event: RuntimeOperationalEvent,
    model: &str,
    instance_id: &str,
    outcome: &'static str,
    load_started: Instant,
) {
    record_runtime_operational_event_with_context(
        event,
        runtime_model_audit_context(Some(model), instance_id)
            .outcome(outcome)
            .duration_ms(u64::try_from(load_started.elapsed().as_millis()).unwrap_or(u64::MAX)),
    );
}

fn spawn_runtime_model_exit_watcher(
    event_tx: tokio::sync::mpsc::UnboundedSender<RuntimeEvent>,
    instance_id: String,
    model: String,
    port: u16,
    death_rx: tokio::sync::oneshot::Receiver<()>,
) {
    tokio::spawn(async move {
        let _ = death_rx.await;
        let _ = event_tx.send(RuntimeEvent::Exited {
            instance_id,
            model,
            port,
        });
    });
}

async fn plan_runtime_model_sizing(model_path: &Path, requested_model: &str) -> RuntimeModelSizing {
    let planning_path = model_path.to_path_buf();
    tokio::task::spawn_blocking(move || runtime_model_sizing(&planning_path))
        .await
        .unwrap_or_else(|err| Err(anyhow::anyhow!("join runtime model sizing task: {err}")))
        .unwrap_or_else(|err| {
            let fallback = election::total_model_bytes(model_path);
            tracing::warn!(
                model = %requested_model,
                error = %err,
                fallback_bytes = fallback,
                "failed to resolve runtime model sizing; using filesystem size fallback"
            );
            RuntimeModelSizing {
                model_bytes: fallback,
                compact_meta: None,
                is_onnx: false,
            }
        })
}

mod request;
pub(crate) use request::normalize_runtime_model_request_for_config;
pub(super) use request::resolve_runtime_model_config;

fn local_required_runtime_model_name(
    configured_model_id: Option<&str>,
    model_path: &Path,
) -> String {
    configured_model_id
        .map(str::to_string)
        .unwrap_or_else(|| models::model_ref_for_path(model_path))
}

struct ResolvedRuntimeModelSource {
    model_path: PathBuf,
    runtime_model_name: String,
    local_source_required: bool,
    prepared: Option<super::configured_load::ConfiguredLoadPlan>,
}

/// State owned by the post-launch registration phase.
struct RuntimeModelLaunchSuccess {
    source_version: Option<super::reconciliation::SourceVersion>,
    native_residency: bool,
    requested_model: String,
    config_model_id: Option<String>,
    profile: String,
    instance_id: String,
    model_path: PathBuf,
    loaded_name: String,
    handle: LocalRuntimeModelHandle,
    death_rx: tokio::sync::oneshot::Receiver<()>,
    capacity_reservation: RuntimeCapacityReservation,
    launch_started: Instant,
    load_started: Instant,
    load_op: LoadOperation,
}

fn configured_runtime_model_path(
    config: &plugin::MeshConfig,
    model_overrides: Option<&plugin::ModelConfigEntry>,
) -> Option<PathBuf> {
    let model = model_overrides?;
    model
        .hardware
        .as_ref()
        .and_then(|hardware| hardware.model_path.as_ref())
        .or_else(|| {
            config
                .defaults
                .as_ref()
                .and_then(|defaults| defaults.hardware.as_ref())
                .and_then(|hardware| hardware.model_path.as_ref())
        })
        .map(PathBuf::from)
}

fn local_required_runtime_model_path(
    config: &plugin::MeshConfig,
    model_overrides: Option<&plugin::ModelConfigEntry>,
    spec: &str,
) -> Option<PathBuf> {
    configured_runtime_model_path(config, model_overrides).or_else(|| {
        let direct = PathBuf::from(spec);
        direct.is_absolute().then_some(direct)
    })
}

/// The model a cold load resolves: what was asked for, the configured row it
/// maps to, and the profile it resolves under.
struct RuntimeLoadReference<'a> {
    spec: &'a str,
    config_model_id: Option<&'a str>,
    profile: &'a str,
    local_only: bool,
    restore_name: Option<&'a str>,
}

/// Resolve source policy before entering any remote resolver. An unknown
/// caller-supplied profile must never discard a configured strict-local policy.
async fn resolve_runtime_model_source(
    ctx: &RunAutoRuntimeLoopContext<'_>,
    config: &plugin::MeshConfig,
    request: RuntimeLoadReference<'_>,
    model_overrides: Option<&plugin::ModelConfigEntry>,
    instance_id: &str,
    load_started: Instant,
) -> Result<ResolvedRuntimeModelSource> {
    let spec = request.spec;
    let default_skippy = config
        .defaults
        .as_ref()
        .and_then(|defaults| defaults.skippy.as_ref());
    let local_source_required = crate::runtime::startup_models::skippy_local_source_required(
        model_overrides.and_then(|model| model.skippy.as_ref()),
        default_skippy,
    );
    if model_overrides.is_none() {
        super::configured_row::warn_about_skipped_row(config, spec);
    }
    let model_path = if local_source_required {
        let selector = request.config_model_id.unwrap_or(spec);
        audit_runtime_model_load_result(
            (|| {
                let path = local_required_runtime_model_path(config, model_overrides, spec)
                    .with_context(|| {
                        format!(
                            "skippy.source_policy = \"local-required\" for {selector} requires hardware.model_path or an absolute model path"
                        )
                    })?;
                crate::runtime::startup_models::validate_local_required_source(&path, selector)?;
                path.canonicalize().with_context(|| {
                    format!("canonicalize local-required model: {}", path.display())
                })
            })(),
            runtime_model_audit_context(None, instance_id),
            load_started,
        )?
    } else if request.local_only {
        PathBuf::from(spec)
    } else {
        audit_runtime_model_load_result(
            super::configured_row::with_download_sources_of(
                model_overrides,
                resolve_model(Path::new(spec)),
            )
            .await,
            runtime_model_audit_context(None, instance_id),
            load_started,
        )?
    };
    let runtime_model_name = if let Some(name) = request.restore_name {
        name.to_owned()
    } else if request.local_only
        && let Some(row) = model_overrides
    {
        super::configured_load::configured_model_id(row, config.defaults.as_ref(), &model_path)
    } else if local_source_required {
        let configured_model_id = model_overrides.map(|model| model.model.as_str());
        local_required_runtime_model_name(configured_model_id, &model_path)
    } else if models::is_onnx_ref(spec) {
        spec.to_owned()
    } else if let Some(synthetic_name) = crate::runtime::local_synthetic::display_name(&model_path)
    {
        synthetic_name
    } else if request.local_only {
        models::model_ref_for_request(spec, &model_path)
    } else {
        find_remote_catalog_model_exact_blocking(spec.to_string())
            .await
            .map(|model| models::remote_catalog_model_ref(&model))
            .unwrap_or_else(|| models::model_ref_for_request(spec, &model_path))
    };
    let runtime_model_name =
        super::super::model_presentation::onnx_model_id(&runtime_model_name, &model_path);
    models::specialties::remember_configured_specialties_for_runtime(
        model_overrides.map(|m| m.model.as_str()),
        &runtime_model_name,
        &model_path,
    );
    // Once strict identity is known, register it before the first await. The
    // serving assignment is gossiped and stage-control requests can arrive
    // while a large GGUF is still being hashed and indexed.
    skippy::register_local_source_policy(
        &runtime_model_name,
        request.profile,
        local_source_required,
    );
    let hardware = match model_overrides {
        Some(model) => super::configured_load::prepare_hardware(
            ctx,
            config,
            model,
            &model_path,
            &runtime_model_name,
            request.local_only,
        )
        .await
        .map(Some),
        None => super::configured_load::prepare_unlisted(
            ctx.options,
            config,
            &runtime_model_name,
            ctx.node.local_runtime_capacity_bytes(),
            ctx.node.advertised_memory.ram_offload_bytes,
        ),
    };
    let prepared = audit_runtime_model_load_result(
        hardware,
        runtime_model_audit_context(Some(&runtime_model_name), instance_id),
        load_started,
    )
    .inspect_err(|_| {
        super::unload::unregister_local_source_policy_if_unused(
            ctx,
            &runtime_model_name,
            request.profile,
        );
    })?;
    Ok(ResolvedRuntimeModelSource {
        model_path,
        runtime_model_name,
        local_source_required,
        prepared,
    })
}

/// Register a successfully launched model across routing, status, lifecycle,
/// telemetry, and reconciliation state.
async fn finish_runtime_model_load(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    success: RuntimeModelLaunchSuccess,
) -> api::RuntimeLoadResponse {
    let RuntimeModelLaunchSuccess {
        source_version,
        native_residency,
        requested_model,
        config_model_id,
        profile,
        instance_id,
        model_path,
        loaded_name,
        handle,
        death_rx,
        capacity_reservation,
        launch_started,
        load_started,
        load_op,
    } = success;
    // §8.3 "backend or device selected": known now that native load
    // succeeded, before consuming `load_op`.
    load_op.backend_device_selected(&loaded_name, &handle.backend);
    // Native load already succeeded (this function only runs on the launch
    // success path). Resolves the loading-family terminal only; public
    // availability is decided separately, below, once Rust serving surfaces
    // (routing, instance registry, dashboard) are actually usable.
    let availability = load_op.native_load_completed(&loaded_name);
    // §8.4 "Rust backend initialization started": Rust is about to begin
    // registering serving surfaces below.
    availability.rust_backend_initialization_started(&loaded_name);
    let survey_loaded_model = ctx.survey_telemetry.model(survey::SurveyModelSpec {
        model: &loaded_name,
        configured_model_selector: config_model_id.as_deref(),
        model_path: Some(&model_path),
        launch_kind: survey::SurveyLaunchKind::RuntimeLoad,
        pinned_gpu: None,
        backend: Some(&handle.backend),
        context_length: Some(u64::from(handle.context_length)),
    });
    ctx.survey_telemetry
        .record_launch_success(&survey_loaded_model, launch_started.elapsed());
    // Publish Skippy's render-only reasoning-control observations for this model,
    // so `/v1/models` can attach them to the entry this node serves.
    skippy::register_local_thinking(&loaded_name, handle.thinking.as_ref());
    register_runtime_instance(
        ctx.runtime_instance_registry,
        ctx.node,
        RuntimeModelRegistration {
            primary_model_name: ctx.primary_model_name,
            model_name: &loaded_name,
            instance_id: &instance_id,
            context_length: Some(handle.context_length),
            thinking: handle.thinking.as_ref(),
            backend: handle.inference_backend(),
            task_executor: handle.task_executor(),
            port: handle.port,
            capabilities: handle.capabilities,
            workload_class: handle.workload_class,
            discovery_metadata: handle.discovery_metadata.as_ref(),
            receipts: handle.receipts,
        },
    )
    .await;
    if loaded_name.starts_with("local-gguf/") {
        // Listings then use the name this file is served under.
        models::remember_served_model_ref(&loaded_name, &model_path);
    }
    ctx.node
        .set_available_models(models::scan_local_models())
        .await;
    let payload = local_process_payload(
        &loaded_name,
        Some(&instance_id),
        &profile,
        &handle.backend,
        handle.port,
        handle.pid(),
        handle.slots,
        handle.context_length,
    );
    upsert_dashboard_process(ctx.dashboard_processes, payload.clone()).await;
    if let Some(cs) = ctx.console_state {
        cs.set_openai_guardrails(
            handle
                .openai_guardrails()
                .map(crate::api::status::OpenAiGuardrailsPayload::from),
        )
        .await;
        cs.upsert_local_process(payload).await;
    }

    spawn_runtime_model_exit_watcher(
        ctx.runtime_event_tx.clone(),
        instance_id.clone(),
        loaded_name.clone(),
        handle.port,
        death_rx,
    );

    let _ = emit_event(OutputEvent::Info {
        message: format!(
            "Runtime-loaded {} model '{}' on :{}",
            handle.backend, loaded_name, handle.port
        ),
        context: None,
    });
    refresh_dashboard_context_usage(ctx.dashboard_context_usage, &loaded_name, &handle).await;
    publish_runtime_llama_slots(
        ctx.runtime_data_producer,
        &loaded_name,
        Some(&instance_id),
        &handle,
    );
    ctx.runtime_survey_models
        .insert(instance_id.clone(), survey_loaded_model);
    let loaded_port = handle.port;
    let loaded_backend = handle.backend.clone();
    let loaded_context_length = handle.context_length;
    let lifecycle = std::sync::Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        50,
    )));
    ctx.node
        .register_runtime_instance_lifecycle(handle.port, lifecycle.clone());
    ctx.runtime_models.insert(
        instance_id.clone(),
        RuntimeModelHandleEntry {
            model_name: loaded_name.clone(),
            source_version,
            model_path,
            native_residency,
            config_model_id: config_model_id.clone(),
            profile: profile.clone(),
            handle,
            capacity_reservation,
            lifecycle,
        },
    );
    if native_residency && let Some(service) = ctx.node.native_model_lifecycle.get() {
        service.record_loaded(
            config_model_id.as_deref().unwrap_or(&requested_model),
            &instance_id,
            &loaded_name,
            loaded_port,
        );
    }
    add_runtime_local_target(ctx.target_tx, &loaded_name, loaded_port);
    record_runtime_model_load_terminal(
        RuntimeOperationalEvent::ModelReady,
        &loaded_name,
        &instance_id,
        "ready",
        load_started,
    );
    availability.model_available(&loaded_name);
    api::RuntimeLoadResponse {
        model_ref: requested_model,
        model: loaded_name,
        instance_id,
        profile,
        backend: Some(loaded_backend),
        context_length: Some(loaded_context_length),
    }
}

async fn prepare_runtime_source(
    ctx: &RunAutoRuntimeLoopContext<'_>,
    config: &plugin::MeshConfig,
    model: Option<&plugin::ModelConfigEntry>,
    request: RuntimeLoadReference<'_>,
    instance_id: &str,
    load_started: Instant,
) -> Result<ResolvedRuntimeModelSource> {
    let audit = runtime_model_audit_context(None, instance_id);
    if request.local_only {
        audit_runtime_model_load_result(
            super::reconciliation::check_local_source(
                ctx.options,
                config,
                model,
                Path::new(request.spec),
            ),
            audit,
            load_started,
        )?;
    } else if let Some(model) = model.filter(|model| {
        request.config_model_id.is_some()
            && model.lifecycle.load == mesh_llm_config::managed_models::ModelLoadPolicy::OnDemand
    }) {
        let prepared = audit_runtime_model_load_result(
            super::configured_load::prepare(ctx, config, model, request.profile).await,
            audit,
            load_started,
        )?;
        return Ok(ResolvedRuntimeModelSource {
            model_path: prepared.plan.resolved_path.clone(),
            runtime_model_name: prepared.plan.declared_ref.clone(),
            local_source_required: prepared.plan.local_source_required,
            prepared: Some(prepared),
        });
    }
    resolve_runtime_model_source(ctx, config, request, model, instance_id, load_started).await
}

/// Pair capacity admission failure auditing with source-policy rollback.
async fn reserve_audited_runtime_capacity(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    profile: &str,
    request: crate::runtime::capacity::RuntimeCapacityRequest,
    load_started: Instant,
    config: &plugin::MeshConfig,
    replacement: Option<&mut super::reconciliation::Replacement>,
) -> Result<RuntimeCapacityReservation> {
    let instance_id = &request.instance_id;
    let runtime_model_name = &request.model_name;
    let result = match (
        ctx.runtime_capacity_ledger.reserve(request.clone()),
        replacement,
    ) {
        (Err(error), Some(replacement)) => match replacement.make_room(ctx, config, error).await {
            Ok(()) => ctx
                .runtime_capacity_ledger
                .reserve(request.clone())
                .map_err(Into::into),
            Err(error) => Err(error),
        },
        (result, _) => result.map_err(Into::into),
    };
    match audit_runtime_model_load_result(
        result,
        runtime_model_audit_context(Some(runtime_model_name), instance_id),
        load_started,
    ) {
        Ok(reservation) => Ok(reservation),
        Err(error) => {
            super::unload::unregister_local_source_policy_if_unused(
                ctx,
                runtime_model_name,
                profile,
            );
            Err(error)
        }
    }
}

/// Laya models pick their device from the environment; every other model keeps
/// the device its startup plan resolved.
fn resolve_runtime_device_override(
    compact_meta: Option<&models::gguf::GgufCompactMeta>,
    device_override: Option<String>,
    pinned_gpu: Option<&crate::runtime::StartupPinnedGpuTarget>,
) -> Option<String> {
    if super::super::local_laya::is_laya(compact_meta) {
        super::super::local_laya::resolve_laya_device(
            device_override.as_deref(),
            pinned_gpu.map(|gpu| gpu.backend_device.as_str()),
        )
    } else {
        device_override
    }
}

/// Whether the model can run on the GPU the node's settings name. They were not written for a
/// model loaded later, so one that takes no such GPU keeps its usual placement.
pub(in crate::runtime) fn accepts_device(
    sizing: &RuntimeModelSizing,
    plan: &super::super::startup_models::StartupModelPlan,
) -> bool {
    let Some(gpu) = plan.pinned_gpu.as_ref() else {
        return true;
    };
    !super::super::local_clef::is_clef(sizing.compact_meta.as_ref())
        && (!sizing.is_onnx || super::super::local_onnx::device_selection(None, Some(gpu)).is_ok())
}

/// The model's `[[models]]` row, if any, over `[defaults]`, as at startup. Clef reads a short
/// context that `[defaults]`, written for chat models, can exceed: only its row sizes it.
pub(in crate::runtime) fn runtime_load_settings(
    config: &plugin::MeshConfig,
    spec: &str,
    model_overrides: Option<&plugin::ModelConfigEntry>,
    sizing: &RuntimeModelSizing,
) -> plugin::ModelConfigEntry {
    let is_clef = super::super::local_clef::is_clef(sizing.compact_meta.as_ref());
    crate::runtime::startup_models::effective_startup_model_config(
        spec,
        model_overrides,
        config.defaults.as_ref().filter(|_| !is_clef),
    )
}

/// A per-load request wins over the model's `settings` and the node-wide
/// `serve --ctx-size` / `[gpu] parallel` settings.
pub(in crate::runtime) fn resolve_runtime_load_sizing(
    options: &RuntimeOptions,
    config: &plugin::MeshConfig,
    requested: api::RuntimeLoadSizing,
    settings: &plugin::ModelConfigEntry,
) -> (Option<u32>, Option<usize>) {
    let ctx_size = requested
        .ctx_size
        .or_else(|| runtime_model_ctx_size_override(options, Some(settings)));
    let parallel = requested.parallel.or_else(|| {
        crate::runtime::startup_models::resolve_model_parallel_override(
            settings.parallel,
            &config.gpu,
        )
    });
    (ctx_size, parallel)
}

fn admission_sizing(
    sizing: &RuntimeModelSizing,
    mmproj_path: Option<&Path>,
    device_override: Option<&str>,
    pinned_gpu: Option<&crate::runtime::StartupPinnedGpuTarget>,
) -> Result<(u64, bool)> {
    let bytes = super::configured_load::model_and_projector_bytes(sizing.model_bytes, mmproj_path)?;
    if !sizing.is_onnx {
        return Ok((bytes, false));
    }
    let selection = super::super::local_onnx::device_selection(device_override, pinned_gpu)?;
    let uses_cpu = super::super::local_onnx::is_cpu_execution(selection)?;
    Ok((bytes, uses_cpu))
}

/// Record the survey row for a runtime model that failed to launch.
fn record_runtime_model_launch_failure_survey(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    err: &anyhow::Error,
    requested_model: &str,
    config_model_id: Option<&str>,
    model_path: &Path,
    ctx_size_override: Option<u32>,
    launch_started: Instant,
) {
    ctx.survey_telemetry.record_launch_failure(
        survey::SurveyModelSpec {
            model: requested_model,
            configured_model_selector: config_model_id,
            model_path: Some(model_path),
            launch_kind: survey::SurveyLaunchKind::RuntimeLoad,
            pinned_gpu: None,
            backend: None,
            context_length: ctx_size_override.map(u64::from),
        },
        launch_started.elapsed(),
        survey::classify_launch_failure(err),
    );
}

struct RuntimeLoadAdmission {
    source_version: Option<super::reconciliation::SourceVersion>,
    sizing: RuntimeModelSizing,
    device_override: Option<String>,
    bytes: u64,
    cpu_onnx: bool,
}

/// A model's file as it is before the load. Its kind decides which settings it takes.
struct RuntimeLoadFile {
    version: Option<super::reconciliation::SourceVersion>,
    sizing: RuntimeModelSizing,
}

async fn read_runtime_load_file(
    path: &Path,
    requested_model: &str,
    local_only: bool,
    expected: Option<&super::reconciliation::SourceVersion>,
) -> Result<RuntimeLoadFile> {
    let version = super::reconciliation::SourceVersion::read(path);
    if let Some(expected) = expected {
        anyhow::ensure!(
            version.as_ref() == Some(expected),
            "recovery model changed during replacement"
        );
    }
    let sizing = plan_runtime_model_sizing(path, requested_model).await;
    if local_only {
        super::reconciliation::check_local_metadata(path, &sizing)?;
    }
    Ok(RuntimeLoadFile { version, sizing })
}

fn size_runtime_load_admission(
    file: RuntimeLoadFile,
    context: Option<u32>,
    prepared: &PreparedLoadSizing<'_>,
) -> Result<RuntimeLoadAdmission> {
    let sizing = file.sizing.with_clef_context(context)?;
    let device_override = resolve_runtime_device_override(
        sizing.compact_meta.as_ref(),
        prepared.device_override.clone(),
        prepared.pinned_gpu,
    );
    let (bytes, cpu_onnx) = admission_sizing(
        &sizing,
        prepared.mmproj_path,
        device_override.as_deref(),
        prepared.pinned_gpu,
    )?;
    Ok(RuntimeLoadAdmission {
        source_version: file.version,
        sizing,
        device_override,
        bytes,
        cpu_onnx,
    })
}

/// The device and capacity plan a prepared configured load contributes to a
/// cold load, or the node's own capacity when the load resolves its source
/// remotely.
struct PreparedLoadSizing<'a> {
    startup_plan: Option<&'a super::super::startup_models::StartupModelPlan>,
    pinned_gpu: Option<&'a crate::runtime::StartupPinnedGpuTarget>,
    mmproj_path: Option<&'a Path>,
    device_override: Option<String>,
    capacity_bytes: u64,
}

fn prepared_load_sizing<'a>(
    node: &mesh::Node,
    prepared: Option<&'a super::configured_load::ConfiguredLoadPlan>,
    model_overrides: Option<&plugin::ModelConfigEntry>,
    sizing: &RuntimeModelSizing,
) -> PreparedLoadSizing<'a> {
    let prepared = prepared
        .filter(|prepared| model_overrides.is_some() || accepts_device(sizing, &prepared.plan));
    let startup_plan = prepared.map(|prepared| &prepared.plan);
    let pinned_gpu = startup_plan.and_then(|plan| plan.pinned_gpu.as_ref());
    let mmproj_path = startup_plan.and_then(|plan| plan.mmproj_path.as_deref());
    let device_override = startup_plan.and_then(|plan| {
        super::super::startup_models::startup_device_override(plan.gpu_id.as_deref())
    });
    let capacity_bytes = prepared
        .map(|prepared| prepared.capacity_bytes)
        .unwrap_or_else(|| node.local_runtime_capacity_bytes());
    PreparedLoadSizing {
        startup_plan,
        pinned_gpu,
        mmproj_path,
        device_override,
        capacity_bytes,
    }
}

fn ensure_runtime_load_source_allowed(spec: &str, public_mesh: bool) -> Result<()> {
    if crate::runtime::local_synthetic::is_synthetic_path(Path::new(spec)) {
        anyhow::ensure!(
            !public_mesh,
            "synthetic models cannot be loaded on a public or publishing mesh node"
        );
        return Ok(());
    }
    crate::system::native_runtime_requirement::ensure_native_runtime_available()
}

#[derive(Default)]
pub(in crate::runtime) struct RuntimeLoadOptions<'a> {
    pub(in crate::runtime) native_residency: bool,
    pub(in crate::runtime) sizing: api::RuntimeLoadSizing,
    pub(in crate::runtime) local_only: bool,
    pub(in crate::runtime) replacement: Option<&'a mut super::reconciliation::Replacement>,
    pub(in crate::runtime) restore: Option<(&'a str, &'a super::reconciliation::RecoverySources)>,
}

/// Run auto-load for a runtime model.
pub(in crate::runtime) async fn run_auto_load_runtime_model(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    config: &plugin::MeshConfig,
    spec: String,
    config_model_id: Option<String>,
    profile: String,
    options: RuntimeLoadOptions<'_>,
) -> Result<api::RuntimeLoadResponse> {
    let RuntimeLoadOptions {
        native_residency,
        sizing: requested,
        local_only,
        restore,
        replacement,
    } = options;
    anyhow::ensure!(
        !local_only || !spec.contains('#'),
        "local replacement path contains a profile delimiter"
    );
    let (spec, config_model_id, profile) =
        normalize_runtime_model_request_for_config(config, config_model_id, spec, profile)?;
    ensure_runtime_load_source_allowed(&spec, ctx.node.public_mesh)?;
    let load_started = Instant::now();
    let instance_id = next_runtime_instance_id(ctx.next_runtime_instance_sequence);
    // Reservation acquired before any load work begins, per plan task 9. A
    // dropped `load_op` on an early `?` failure below synthesizes its own
    // terminal through the engine's guard-drop mechanism.
    let mut load_op = LoadOperation::begin(&spec);
    record_runtime_operational_event_with_context(
        RuntimeOperationalEvent::ModelLoadStarted,
        runtime_model_audit_context(None, &instance_id).outcome("started"),
    );
    let (model_overrides, profile) = audit_runtime_model_load_result(
        resolve_runtime_model_config(config, config_model_id.as_deref(), &spec, &profile),
        runtime_model_audit_context(None, &instance_id),
        load_started,
    )?;
    let ResolvedRuntimeModelSource {
        model_path,
        runtime_model_name,
        local_source_required,
        prepared,
    } = prepare_runtime_source(
        ctx,
        config,
        model_overrides,
        RuntimeLoadReference {
            spec: &spec,
            config_model_id: config_model_id.as_deref(),
            profile: &profile,
            local_only,
            restore_name: restore.map(|(name, _)| name),
        },
        &instance_id,
        load_started,
    )
    .await?;
    // §8.2 "model resolution completed": the model's source is now known
    // (local path or remote catalog ref), before any native load work.
    load_op.resolution_completed(&runtime_model_name);
    let preflight = read_runtime_load_file(
        &model_path,
        &spec,
        local_only,
        restore.map(|(_, sources)| &sources.model),
    )
    .await
    .and_then(|file| {
        let hardware =
            prepared_load_sizing(ctx.node, prepared.as_ref(), model_overrides, &file.sizing);
        let settings = runtime_load_settings(config, &spec, model_overrides, &file.sizing);
        let sizing = resolve_runtime_load_sizing(ctx.options, config, requested, &settings);
        let admission = size_runtime_load_admission(file, sizing.0, &hardware)?;
        Ok((hardware, settings, sizing, admission))
    });
    let (hardware, settings, sizing, admission) = audit_runtime_model_load_result(
        preflight,
        runtime_model_audit_context(Some(&runtime_model_name), &instance_id),
        load_started,
    )
    .inspect_err(|_| {
        super::unload::unregister_local_source_policy_if_unused(ctx, &runtime_model_name, &profile);
    })?;
    let (ctx_size_override, parallel_override) = sizing;
    // Publish the resolved policy before advertising the serving assignment.
    skippy::register_local_source_policy(&runtime_model_name, &profile, local_source_required);
    let capacity_target = RuntimeCapacityTarget {
        compact_meta: admission.sizing.compact_meta.as_ref(),
        pinned_gpu: hardware.pinned_gpu,
        device_override: admission.device_override.as_deref(),
        cpu_onnx: admission.cpu_onnx,
        node_capacity_bytes: hardware.capacity_bytes,
        host_ram_capacity_bytes: ctx.node.host_ram_capacity_bytes,
        cpu_onnx_capacity_bytes: ctx.node.cpu_onnx_capacity_bytes,
    };
    let capacity_reservation = reserve_audited_runtime_capacity(
        ctx,
        &profile,
        crate::runtime::runtime_registry::runtime_capacity_request_for_model(
            &instance_id,
            &runtime_model_name,
            capacity_target,
            admission.bytes,
        ),
        load_started,
        config,
        replacement,
    )
    .await?;
    load_op.capacity_changed(&runtime_model_name);
    let launch_started = Instant::now();
    let capacity_budget_bytes = capacity_reservation.capacity_budget_bytes();
    let (cache_k, cache_v) = chosen_cache_types(model_overrides, config.defaults.as_ref());
    let launch = start_runtime_local_model(
        LocalRuntimeModelStartSpec {
            node: ctx.node,
            mesh_config: config,
            config_model_id: config_model_id
                .as_deref()
                .or_else(|| model_overrides.map(|model| model.model.as_str())),
            runtime_profile: &profile,
            model_path: &model_path,
            preindexed_split_package: hardware
                .startup_plan
                .and_then(|plan| plan.preindexed_split_package.as_ref()),
            model_bytes: admission.sizing.model_bytes,
            local_only,
            source_version: admission.source_version.as_ref(),
            recovery: restore.map(|(_, sources)| sources),
            mmproj_override: hardware.mmproj_path,
            ctx_size_override,
            pinned_gpu: hardware.pinned_gpu,
            device_override: admission.device_override,
            capacity_budget_bytes: Some(capacity_budget_bytes),
            cache_type_k_override: cache_k,
            cache_type_v_override: cache_v,
            n_batch_override: settings.batch,
            n_ubatch_override: settings.ubatch,
            flash_attention_override: settings.flash_attention.unwrap_or(FlashAttentionType::Auto),
            parallel_override,
            local_source_required,
            split_topology_lock: None,
            return_retry: Default::default(),
            placement: Default::default(),
            planning_profile: runtime_resource_planning_profile(ctx.options),
            openai_guardrail_policy: ctx.openai_guardrail_policy.clone(),
            skippy_telemetry: skippy_telemetry_options(ctx.options),
            survey_telemetry: ctx.survey_telemetry.clone(),
        },
        &runtime_model_name,
        // D2 fix (event-system-fixes deferral): correlates every native
        // `ModelOpenProgress` tick under this SAME load operation's root
        // (`load_op.progress_ingress`), rather than a fresh, uncorrelated
        // one. `&self` borrow only -- `load_op` itself is still needed
        // below on both the success and failure paths.
        load_op.progress_ingress(),
    )
    .await;
    let (loaded_name, handle, death_rx) = match launch {
        Ok(result) => result,
        Err(err) => {
            drop(capacity_reservation);
            super::unload::unregister_local_source_policy_if_unused(
                ctx,
                &runtime_model_name,
                &profile,
            );
            record_runtime_model_launch_failure_survey(
                ctx,
                &err,
                &spec,
                config_model_id.as_deref(),
                &model_path,
                ctx_size_override,
                launch_started,
            );
            record_runtime_model_load_terminal(
                RuntimeOperationalEvent::ModelLoadFailed,
                &runtime_model_name,
                &instance_id,
                "failed",
                load_started,
            );
            load_op.load_failed(&runtime_model_name);
            let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Error {
                message: format!("Failed to load model {runtime_model_name}: {err:#}"),
                context: Some(format!("model={runtime_model_name}")),
            });
            return Err(err);
        }
    };
    Ok(finish_runtime_model_load(
        ctx,
        RuntimeModelLaunchSuccess {
            source_version: admission.source_version,
            native_residency,
            requested_model: spec,
            config_model_id: model_overrides.map(|model| model.model.clone()),
            profile,
            instance_id,
            model_path,
            loaded_name,
            handle,
            death_rx,
            capacity_reservation,
            launch_started,
            load_started,
            load_op,
        },
    )
    .await)
}

#[cfg(test)]
mod hardware_tests;
