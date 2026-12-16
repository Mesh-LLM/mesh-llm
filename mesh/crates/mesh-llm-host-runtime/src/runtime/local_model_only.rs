use super::{
    LocalOpenAiModelStartSpec, RuntimeOptions, RuntimeResourcePlanningProfile,
    SkippyNativeLogForwardingGuard, acquire_instance_runtime,
    apply_runtime_cli_speculative_overrides, apply_runtime_config_options,
    build_startup_model_specs, cleanup_run_auto_runtime_dir, configure_run_auto_process_state,
    emit_shutdown, openai_guardrail_policy_handle, preflight_pinned_startup_models,
    resolve_local_model_only_startup_models, runtime_model_required_bytes,
    skippy_telemetry_options, start_local_openai_model, startup_device_override,
    wait_for_shutdown_signal,
};
use crate::plugin;
use crate::runtime::survey;
use crate::system::hardware;
use anyhow::{Context, Result};
use mesh_llm_events::{OutputEvent, emit_event};
use skippy_serving::EmbeddedState;
use skippy_serving::serving_hooks::SharedModelServingHooksFactory;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

const OPENAI_STARTUP_TIMEOUT: Duration = Duration::from_secs(10);
const OPENAI_STATUS_POLL_INTERVAL: Duration = Duration::from_millis(25);

pub(super) fn validate_local_model_only_options(options: &RuntimeOptions) -> Result<()> {
    anyhow::ensure!(!options.client, "--local-model-only cannot run as a client");
    anyhow::ensure!(
        !options.auto && options.discover.is_none() && options.join.is_empty(),
        "--local-model-only cannot discover or join a mesh"
    );
    anyhow::ensure!(
        !options.publish
            && options.mesh_name.is_none()
            && options.region.is_none()
            && options.name.is_none(),
        "--local-model-only cannot publish or describe a mesh"
    );
    anyhow::ensure!(
        !options.split && options.split_topology_lock.is_none() && options.tensor_split.is_none(),
        "--local-model-only does not support split serving"
    );
    anyhow::ensure!(
        options.relay.is_empty()
            && options.relay_auth.is_empty()
            && options.nostr_relay.is_empty()
            && !options.disable_iroh_relays
            && options.bind_ip.is_none()
            && options.bind_port.is_none()
            && options.max_clients.is_none(),
        "--local-model-only does not accept mesh transport options"
    );
    anyhow::ensure!(
        options.min_node_version.is_none()
            && options.max_node_version.is_none()
            && options.min_protocol_version.is_none()
            && options.max_protocol_version.is_none()
            && !options.require_release_attestation
            && !options.require_signed_gossip
            && options.release_signer_key.is_empty(),
        "--local-model-only does not accept mesh admission options"
    );
    anyhow::ensure!(
        options.owner_key.is_none()
            && options.control_bind.is_none()
            && options.control_advertise_addr.is_none()
            && !options.owner_required
            && options.node_label.is_none()
            && options.trust_policy.is_none()
            && options.trust_owner.is_empty(),
        "--local-model-only does not start owner control or management APIs"
    );
    anyhow::ensure!(
        options.plugin.is_none() && options.swarm_capture.is_none(),
        "--local-model-only does not start plugins or swarm capture"
    );
    anyhow::ensure!(
        !options.auto_update,
        "--local-model-only does not perform release updates"
    );
    anyhow::ensure!(
        !options.headless,
        "--local-model-only never starts a console; remove --headless"
    );
    if let Some(max_vram) = options.max_vram {
        anyhow::ensure!(
            max_vram.is_finite() && max_vram > 0.0,
            "--max-vram must be a finite positive number"
        );
    }
    match options.native_serving_plugin.as_ref() {
        Some(_) => {
            anyhow::ensure!(
                options.native_serving_plugin_config.is_some()
                    && options.native_serving_plugin_state.is_some()
                    && options.native_serving_plugin_deadline_ms.is_some(),
                "--native-serving-plugin requires config, state, and deadline options"
            );
        }
        None => {
            anyhow::ensure!(
                options.native_serving_plugin_config.is_none()
                    && options.native_serving_plugin_state.is_none()
                    && options.native_serving_plugin_deadline_ms.is_none(),
                "native serving plugin config, state, and deadline require --native-serving-plugin"
            );
        }
    }
    Ok(())
}

pub(super) async fn run_local_model_only(options: RuntimeOptions) -> Result<()> {
    validate_local_model_only_options(&options)?;
    // Local-model-only serving starts the runtime-event engine with zero
    // management subscribers attached: nothing here calls `.subscribers()`,
    // matching the plan's "zero management subscribers" requirement for
    // this mode without needing a separate no-op engine variant.
    // Task 19: the hidden, TEST-ONLY `off` selector, same as the
    // mesh-serve path in `run_auto.rs`. Nothing is installed, so every
    // producer's `runtime_event_engine()` returns `None` and emitting an
    // event is one `Option` check.
    let runtime_event_engine = if mesh_llm_config::event_system_off()? {
        None
    } else {
        let engine = crate::runtime_events::engine::RuntimeEventEngine::new();
        crate::runtime_events::install_runtime_event_engine(engine.clone());
        #[cfg(feature = "dynamic-native-runtime")]
        crate::system::native_runtime_events::replay_deferred_resolution(&engine);
        Some(engine)
    };
    // Task 3: same engine-owned driver as the mesh-serve path in
    // `run_auto.rs` (defect D3) -- this mode's own "zero management
    // subscribers" invariant only ever meant no PRESENTATION subscriber;
    // the driver needs no subscriber at all to apply and publish a fact
    // (see `runtime_events::driver`'s module doc and this module's own
    // `tests::engine_driver`).
    let mut runtime_event_driver = runtime_event_engine
        .as_ref()
        .map(|engine| crate::runtime_events::driver::spawn_engine_driver(engine.clone()));

    let result = run_local_model_only_inner(
        options,
        runtime_event_engine.as_ref(),
        &mut runtime_event_driver,
    )
    .await;
    cleanup_local_model_only_runtime_event_state(
        runtime_event_engine.as_ref(),
        &mut runtime_event_driver,
    )
    .await;
    result
}

async fn cleanup_local_model_only_runtime_event_state(
    runtime_event_engine: Option<&Arc<crate::runtime_events::engine::RuntimeEventEngine>>,
    runtime_event_driver: &mut Option<crate::runtime_events::driver::EngineDriverHandle>,
) {
    if let Some(driver) = runtime_event_driver.take() {
        driver.stop_and_wait().await;
    }
    if let Some(engine) = runtime_event_engine {
        crate::runtime_events::clear_runtime_event_engine_if_owned(engine);
    }
}

async fn run_local_model_only_inner(
    mut options: RuntimeOptions,
    runtime_event_engine: Option<&Arc<crate::runtime_events::engine::RuntimeEventEngine>>,
    runtime_event_driver: &mut Option<crate::runtime_events::driver::EngineDriverHandle>,
) -> Result<()> {
    // Task 19: same hidden, TEST-ONLY `event-disabled` A/B certification
    // selector as the mesh-serve path in `run_auto.rs` -- see its comment
    // for the gate/selector relationship; a no-op on every normal startup.
    // Unreachable when the engine is absent: `off` and `event-disabled` are
    // mutually exclusive selector values.
    if let Some(engine) = runtime_event_engine {
        engine.set_progress_diagnostic_class_bypass(
            mesh_llm_config::event_system_progress_diagnostic_bypass_enabled()?,
        );
    }
    super::node_lifecycle_events::emit_node_starting();
    crate::system::native_runtime_requirement::emit_unused_gpu_warnings();
    let serving_hooks_factory = native_serving_plugin_factory(&options)?;
    let mut config = plugin::load_config(options.config.as_deref())?;
    // Composed first, so it only fills gaps: the explicit CLI overrides below
    // run after and win, and anything already in the config file is already
    // present and therefore left alone.
    let strategy_plan = crate::runtime::serving_strategy::apply_serving_strategy(
        &mut config,
        options.strategy,
        crate::runtime::serving_strategy::StrategyContext {
            split: options.split,
            auto_balance_requested: options.auto_balance,
        },
    );
    crate::runtime::serving_strategy::log_strategy_plan(&strategy_plan);
    apply_runtime_cli_speculative_overrides(&mut config, options.speculative_overrides.as_ref());
    super::run_auto::apply_runtime_cli_parallel_override(&mut config, options.parallel);
    apply_runtime_config_options(&mut options, &config);
    let host_ram_offload = config.gpu.host_ram_offload.unwrap_or(false);
    mesh_llm_system::capacity::set_process_host_ram_offload(host_ram_offload);
    // Task 16: same OTLP-specific runtime-event telemetry consumer as the
    // mesh-serve path in `run_auto.rs`; a disabled or failed exporter
    // degrades to a no-op instance and never affects startup. Installs its
    // sample queue onto `runtime_event_engine` so the single local model's
    // real submissions feed the ingress-latency and class-outcome
    // instruments too.
    let _runtime_event_telemetry = runtime_event_engine
        .map(|engine| survey::runtime_events::RuntimeEventTelemetry::start(&config, engine));

    let startup_specs = build_startup_model_specs(&options, &config)?;
    anyhow::ensure!(
        startup_specs.len() == 1,
        "--local-model-only requires exactly one startup model"
    );
    let mut startup_models = resolve_local_model_only_startup_models(&startup_specs).await?;
    preflight_pinned_startup_models(
        &config,
        &startup_specs,
        &mut startup_models,
        options.llama_flavor,
        None,
    )?;
    let model = startup_models
        .pop()
        .context("local model resolution produced no startup model")?;
    let sizing = super::local_package::runtime_model_sizing(&model.resolved_path)?;
    let model_bytes = sizing.model_bytes;
    anyhow::ensure!(
        model_bytes > 0,
        "could not determine local model size: {}",
        model.resolved_path.display()
    );
    let device_override = startup_device_override(model.gpu_id.as_deref());
    let cpu_onnx = if sizing.is_onnx {
        let selection = super::local_onnx::device_selection(
            device_override.as_deref(),
            model.pinned_gpu.as_ref(),
        )?;
        super::local_onnx::is_cpu_execution(selection)?
    } else {
        false
    };
    let hardware_survey = hardware::survey();
    let unified_memory = hardware_survey.is_soc;
    let local_capacity_bytes = local_capacity_bytes(
        options.max_vram,
        model.pinned_gpu.as_ref(),
        &hardware_survey,
        host_ram_offload,
        cpu_onnx,
    );
    let required_bytes = runtime_model_required_bytes(model_bytes);
    // With host-RAM offload on and an explicit `gpu_layers`, the node owner has said how the model
    // splits between the accelerator and system RAM: check each share against its own memory. The
    // whole-model budget below credits RAM only beyond the accelerator memory, which rejects a
    // large card on a host with less RAM than VRAM even when only a few layers go to the CPU. A
    // host without accelerator memory independent of its system RAM (CPU-only, or a unified
    // memory SoC) has no device share to split onto: both shares land in the same physical RAM,
    // where per-share checks could admit a model the machine cannot hold, so it keeps the
    // whole-model check.
    let explicit_split = explicit_offload_split(
        host_ram_offload,
        effective_gpu_layers(&config, model.config_model_id.as_deref())
            .and_then(|layers| u32::try_from(layers).ok()),
        &model.resolved_path,
        required_bytes,
        options.max_vram,
        model.pinned_gpu.as_ref(),
        &hardware_survey,
    );
    let capacity_budget_bytes = admission_budget_bytes(
        explicit_split,
        unified_memory,
        local_capacity_bytes,
        required_bytes,
    )?;

    let bind_addr = local_openai_bind_addr(&options);
    let runtime = acquire_instance_runtime(&options);
    configure_run_auto_process_state(&options, runtime.as_ref(), &config);
    let _native_log_forwarding = SkippyNativeLogForwardingGuard;

    let model_name = model.declared_ref.clone();
    let survey_telemetry = survey::SurveyTelemetry::start(
        &config,
        hardware_survey,
        survey::SurveyTelemetrySource {
            node_id: "local-model-only".into(),
            node_role: "worker".into(),
        },
    );
    let launch = LocalOpenAiModelStartSpec {
        // no mesh node here: receipts, if on, are signed by a key made at load
        receipts_signing_key: None,
        live_request_defaults: Arc::new(
            crate::runtime::live_request_defaults::LiveRequestDefaults::new(),
        ),
        mesh_config: &config,
        config_model_id: model.config_model_id.as_deref(),
        model_path: &model.resolved_path,
        model_bytes,
        mmproj_override: model.mmproj_path.as_deref(),
        ctx_size_override: model.ctx_size,
        pinned_gpu: model.pinned_gpu.as_ref(),
        device_override,
        capacity_budget_bytes,
        unified_memory,
        cache_type_k_override: model.cache_type_k.as_deref(),
        cache_type_v_override: model.cache_type_v.as_deref(),
        n_batch_override: model.n_batch,
        n_ubatch_override: model.n_ubatch,
        flash_attention_override: model.flash_attention,
        // The gpu-level default applies here too: without it a `[gpu].parallel` (or
        // `--parallel`) that every mesh-serving path honours was ignored by exactly the
        // mode most likely to be used for a single busy box.
        parallel_override: super::startup_models::resolve_model_parallel_override(
            model.parallel,
            &config.gpu,
        ),
        planning_profile: RuntimeResourcePlanningProfile::DedicatedLocal,
        openai_guardrail_policy: openai_guardrail_policy_handle(
            super::status::mesh_guardrail_mode_to_openai(options.mesh_guardrails),
        ),
        skippy_telemetry: skippy_telemetry_options(&options),
        survey_telemetry,
        hook_policy: None,
        serving_hooks_factory,
        http_bind_addr: bind_addr,
    };

    let result = run_loaded_local_model(launch, &model_name, bind_addr, runtime_event_driver).await;
    cleanup_run_auto_runtime_dir(runtime);
    result
}

fn native_serving_plugin_factory(
    options: &RuntimeOptions,
) -> Result<Option<SharedModelServingHooksFactory>> {
    let Some(library_path) = options.native_serving_plugin.as_deref() else {
        return Ok(None);
    };
    let config_path = options
        .native_serving_plugin_config
        .clone()
        .context("--native-serving-plugin-config is required")?;
    let state_directory = options
        .native_serving_plugin_state
        .clone()
        .context("--native-serving-plugin-state is required")?;
    let deadline_ms = options
        .native_serving_plugin_deadline_ms
        .context("--native-serving-plugin-deadline-ms is required")?;
    anyhow::ensure!(
        deadline_ms > 0,
        "--native-serving-plugin-deadline-ms must be greater than zero"
    );
    let factory = mesh_native_serving_plugin_host::NativeServingPluginFactory::load(
        library_path,
        config_path,
        state_directory,
        Duration::from_millis(deadline_ms),
    )?;
    Ok(Some(std::sync::Arc::new(factory)))
}

/// How a model splits between the accelerator and system RAM under an explicit `gpu_layers`.
#[derive(Debug, PartialEq)]
struct OffloadSplitFit {
    gpu_layers: u32,
    layer_count: u32,
    device_bytes: u64,
    device_capacity_bytes: u64,
    host_bytes: u64,
    host_capacity_bytes: u64,
}

/// `[defaults.hardware] gpu_layers` when it is a plain layer count.
/// The `gpu_layers` the loader applies to this model: the config-owned model
/// entry's `hardware.gpu_layers` when the startup model has one, else the
/// defaults', with the loader's precedence and parser. `None` when neither
/// is set, so admission falls back to the whole-model check.
fn effective_gpu_layers(config: &plugin::MeshConfig, config_model_id: Option<&str>) -> Option<i32> {
    let model_value = config_model_id
        .and_then(|id| {
            config
                .models
                .iter()
                .find(|entry| entry.provider.is_none() && entry.model == id)
        })
        .and_then(|entry| entry.hardware.as_ref())
        .and_then(|hardware| hardware.gpu_layers.as_ref());
    let global_value = config
        .defaults
        .as_ref()
        .and_then(|defaults| defaults.hardware.as_ref())
        .and_then(|hardware| hardware.gpu_layers.as_ref());
    parse_gpu_layers_value(model_value.or(global_value))
}

/// The loader's `hardware.gpu_layers` parser: an integer or `auto`, negative
/// meaning automatic placement. Config validation bounds the integer to
/// `i32` at `>= -1` and allows only `"auto"`, so an unparseable value still
/// means automatic here.
fn parse_gpu_layers_value(value: Option<&mesh_llm_config::IntegerOrString>) -> Option<i32> {
    let value = value?;
    Some(match value {
        mesh_llm_config::IntegerOrString::Integer(n) => i32::try_from(*n).ok()?,
        mesh_llm_config::IntegerOrString::String(s) if s.trim().eq_ignore_ascii_case("auto") => -1,
        mesh_llm_config::IntegerOrString::String(s) => s.trim().parse::<i32>().ok()?,
    })
}

/// Accelerator memory alone, without any RAM credit.
fn accelerator_capacity_bytes(
    max_vram_gb: Option<f64>,
    pinned_gpu: Option<&super::StartupPinnedGpuTarget>,
    hw: &hardware::HardwareSurvey,
) -> u64 {
    let detected = match pinned_gpu {
        Some(gpu) => gpu.allocatable_vram_bytes(),
        None => mesh_llm_system::capacity::local_fit_capacity_bytes(hw, None, false),
    };
    mesh_llm_system::capacity::capped_capacity_bytes(detected, max_vram_gb)
}

/// Whether this host and its pinned accelerator hold memory independent of
/// system RAM, so a split can count each share once: the owner opted into
/// host-RAM offload, the host's accelerator memory is independent of its
/// system RAM, and a pinned GPU is a discrete one. A pinned unified iGPU
/// beside a discrete card shares the system RAM the host share claims, so
/// both split shares would count the same bytes.
fn offload_split_eligible(
    host_ram_offload: bool,
    pinned_gpu: Option<&super::StartupPinnedGpuTarget>,
    hw: &hardware::HardwareSurvey,
) -> bool {
    host_ram_offload
        && pinned_gpu.is_none_or(|gpu| !gpu.unified_memory)
        && mesh_llm_system::capacity::has_independent_accelerator_memory(hw)
}

/// The explicit layer split admission may use, if one applies: the owner
/// opted into host-RAM offload, named a layer count, and the host holds
/// accelerator memory independent of its system RAM — including the pinned
/// GPU, whose share must be independent of the host share too. Without
/// independent accelerator memory there is no device share to split onto —
/// both shares would land in the same physical RAM, where per-share checks
/// can admit a sum the machine cannot hold — so the caller keeps the
/// whole-model check.
fn explicit_offload_split(
    host_ram_offload: bool,
    gpu_layers: Option<u32>,
    model_path: &std::path::Path,
    required_bytes: u64,
    max_vram_gb: Option<f64>,
    pinned_gpu: Option<&super::StartupPinnedGpuTarget>,
    hw: &hardware::HardwareSurvey,
) -> Option<OffloadSplitFit> {
    if !offload_split_eligible(host_ram_offload, pinned_gpu, hw) {
        return None;
    }
    offload_split_fit(
        gpu_layers,
        model_path,
        required_bytes,
        accelerator_capacity_bytes(max_vram_gb, pinned_gpu, hw),
        hw.system_ram_bytes.unwrap_or(0),
    )
}

/// Splits `required_bytes` by layer share. `None` when no explicit layer count applies (unset,
/// `-1`/auto, or at least every layer on the accelerator) or the model's layer count is unknown;
/// the caller then uses the whole-model budget.
fn offload_split_fit(
    gpu_layers: Option<u32>,
    model_path: &std::path::Path,
    required_bytes: u64,
    device_capacity_bytes: u64,
    system_ram_bytes: u64,
) -> Option<OffloadSplitFit> {
    let gpu_layers = gpu_layers?;
    let layer_count =
        crate::models::gguf::scan_gguf_compact_meta(model_path)?.executable_layer_count()?;
    split_by_layers(
        gpu_layers,
        layer_count,
        required_bytes,
        device_capacity_bytes,
        system_ram_bytes,
    )
}

fn split_by_layers(
    gpu_layers: u32,
    layer_count: u32,
    required_bytes: u64,
    device_capacity_bytes: u64,
    system_ram_bytes: u64,
) -> Option<OffloadSplitFit> {
    if layer_count == 0 || gpu_layers >= layer_count {
        return None;
    }
    let device_bytes = (required_bytes as u128 * gpu_layers as u128 / layer_count as u128) as u64;
    Some(OffloadSplitFit {
        gpu_layers,
        layer_count,
        device_bytes,
        device_capacity_bytes,
        host_bytes: required_bytes - device_bytes,
        // Same 90% share the hardware survey grants RAM elsewhere.
        host_capacity_bytes: (system_ram_bytes as f64 * 0.90) as u64,
    })
}

/// The budget the load path checks the whole model against once admission
/// picked a split. Independent device and host memories sum their
/// capacities; a unified-memory host serves both shares from the same
/// physical RAM, so it keeps its single whole-model budget.
fn split_capacity_budget_bytes(
    fit: &OffloadSplitFit,
    unified_memory: bool,
    whole_model_budget_bytes: u64,
) -> u64 {
    if unified_memory {
        return whole_model_budget_bytes;
    }
    fit.device_capacity_bytes + fit.host_capacity_bytes
}

/// The budget the load path checks the whole model against, once admission
/// picked between an explicit layer split and the whole-model check. Two
/// independent memories can each hold their share, so their capacities sum
/// into the budget. A unified-memory host serves both shares from the same
/// physical RAM, and a host without an admitted split keeps its single
/// whole-model budget, which rejects a model neither memory can hold whole.
fn admission_budget_bytes(
    explicit_split: Option<OffloadSplitFit>,
    unified_memory: bool,
    local_capacity_bytes: u64,
    required_bytes: u64,
) -> Result<u64> {
    match explicit_split {
        // Two independent memories can each hold their share, so their
        // capacities sum into the budget the load path checks the whole
        // model against. A unified-memory host serves both shares from the
        // same physical RAM, so a per-share pass could admit a sum the
        // machine cannot hold: it keeps its single whole-model budget.
        Some(fit) if !unified_memory => {
            anyhow::ensure!(
                fit.device_bytes <= fit.device_capacity_bytes
                    && fit.host_bytes <= fit.host_capacity_bytes,
                "local model with {} of {} layers on the accelerator needs {:.2} GB there (has {:.2} GB) and {:.2} GB of system RAM (has {:.2} GB usable)",
                fit.gpu_layers,
                fit.layer_count,
                fit.device_bytes as f64 / 1e9,
                fit.device_capacity_bytes as f64 / 1e9,
                fit.host_bytes as f64 / 1e9,
                fit.host_capacity_bytes as f64 / 1e9
            );
            tracing::info!(
                gpu_layers = fit.gpu_layers,
                layer_count = fit.layer_count,
                device_gb = fit.device_bytes as f64 / 1e9,
                host_gb = fit.host_bytes as f64 / 1e9,
                "local model fits split between the accelerator and system RAM"
            );
            Ok(split_capacity_budget_bytes(
                &fit,
                unified_memory,
                local_capacity_bytes,
            ))
        }
        // No split, or a unified-memory host whose two shares share one
        // physical memory: admit against the whole-model budget.
        _ => {
            anyhow::ensure!(
                local_capacity_bytes >= required_bytes,
                "local model requires {:.2} GB but this process has {:.2} GB; local model-only serving never falls back to a split",
                required_bytes as f64 / 1e9,
                local_capacity_bytes as f64 / 1e9
            );
            Ok(local_capacity_bytes)
        }
    }
}

/// The budget `--local-model-only` admits its model against: the same local
/// fit budget as a mesh node, so system RAM only counts once the owner opted
/// into `gpu.host_ram_offload`. A pinned discrete GPU adds the node's
/// RAM-backed share to its own device memory, which is zero unless opted in.
/// A pinned unified GPU's device memory is the system RAM itself — the
/// host's RAM credit and the pin's device memory are the same bytes — so it
/// keeps one capped budget and no RAM share. `--max-vram` caps the device
/// memory in both cases; the RAM-backed share is added on top of the capped
/// device memory, as it is for a mesh node. A CPU ONNX task runtime has no
/// device memory to size against, so it always uses the host's RAM-backed
/// budget, and the cap bounds that budget.
fn local_capacity_bytes(
    max_vram_gb: Option<f64>,
    pinned_gpu: Option<&super::StartupPinnedGpuTarget>,
    hw: &hardware::HardwareSurvey,
    host_ram_offload: bool,
    cpu_onnx: bool,
) -> u64 {
    if cpu_onnx && !hw.is_soc {
        // A CPU ONNX task runtime executes in system RAM rather than device
        // memory, so the host's RAM-backed budget is the one it fits against
        // even when the model carries a GPU pin. The cap bounds that budget,
        // as it does for a host without accelerator memory.
        return mesh_llm_system::capacity::capped_capacity_bytes(hw.ram_offload_bytes, max_vram_gb);
    }
    match pinned_gpu {
        Some(gpu) if gpu.unified_memory => {
            // The pin's memory is part of the system RAM: crediting the
            // host's RAM share on top would count the same bytes twice, so
            // the platform-bounded device memory is the whole budget.
            mesh_llm_system::capacity::capped_capacity_bytes(
                gpu.allocatable_vram_bytes(),
                max_vram_gb,
            )
        }
        Some(gpu) => mesh_llm_system::capacity::capped_capacity_bytes(
            gpu.allocatable_vram_bytes(),
            max_vram_gb,
        )
        .saturating_add(mesh_llm_system::capacity::local_ram_share_bytes(
            hw,
            None,
            host_ram_offload,
        )),
        None => {
            mesh_llm_system::capacity::local_fit_capacity_bytes(hw, max_vram_gb, host_ram_offload)
        }
    }
}

fn local_openai_bind_addr(options: &RuntimeOptions) -> SocketAddr {
    let ip = if options.listen_all {
        IpAddr::V4(Ipv4Addr::UNSPECIFIED)
    } else {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    };
    SocketAddr::new(ip, options.port)
}

async fn run_loaded_local_model(
    launch: LocalOpenAiModelStartSpec<'_>,
    model_name: &str,
    bind_addr: SocketAddr,
    runtime_event_driver: &mut Option<crate::runtime_events::driver::EngineDriverHandle>,
) -> Result<()> {
    // `--local-model-only` has no `LoadOperation` reservation (event-system-
    // fixes deferral D2) -- degrade rather than fabricate an uncorrelated
    // root.
    let (_, model, _death_rx) = start_local_openai_model(launch, model_name, None).await?;
    if let Err(error) = wait_for_openai_ready(&model, bind_addr).await {
        model.shutdown().await;
        return Err(error);
    }

    let ready_url = format!("http://{}:{}/v1", connect_ip(bind_addr), bind_addr.port());
    let _ = emit_event(OutputEvent::ApiReady {
        url: ready_url.clone(),
    });
    let _ = emit_event(OutputEvent::RuntimeReady {
        api_url: ready_url,
        console_url: None,
        api_port: bind_addr.port(),
        console_port: None,
        models_count: Some(1),
        pi_command: None,
        goose_command: None,
    });
    super::node_lifecycle_events::emit_node_accepting_requests();

    let outcome = wait_for_openai_exit_or_shutdown(&model).await;
    let reason = outcome
        .as_ref()
        .map_or_else(|error| error.to_string(), |signal| signal.to_string());
    super::node_lifecycle_events::emit_node_draining();
    emit_shutdown(Some(reason)).await;
    model.shutdown().await;
    skippy_serving::telemetry::finish_process_telemetry();
    super::node_lifecycle_events::emit_node_stopped();
    // Task 3: finalize AFTER node_stopped, same ordering rationale as
    // `control_loop.rs::shutdown_run_auto_runtime` -- the driver's own
    // final drain is what applies and publishes both node lifecycle facts.
    if let Some(driver) = runtime_event_driver.take() {
        crate::runtime_events::driver::finalize_engine_driver(driver).await;
    }
    outcome.map(|_| ())
}

async fn wait_for_openai_ready(
    model: &super::LocalRuntimeModelHandle,
    bind_addr: SocketAddr,
) -> Result<()> {
    let deadline = tokio::time::Instant::now() + OPENAI_STARTUP_TIMEOUT;
    loop {
        let status = model.openai_server_status();
        if status.state == EmbeddedState::Failed {
            anyhow::bail!(
                "local OpenAI API failed during startup: {}",
                status.last_error.as_deref().unwrap_or("unknown error")
            );
        }
        if status.state == EmbeddedState::Ready && status.bind_addr == bind_addr {
            return Ok(());
        }
        anyhow::ensure!(
            tokio::time::Instant::now() < deadline,
            "local OpenAI API did not bind {bind_addr}"
        );
        tokio::time::sleep(OPENAI_STATUS_POLL_INTERVAL).await;
    }
}

async fn wait_for_openai_exit_or_shutdown(
    model: &super::LocalRuntimeModelHandle,
) -> Result<&'static str> {
    let mut interval = tokio::time::interval(OPENAI_STATUS_POLL_INTERVAL);
    loop {
        tokio::select! {
            signal = wait_for_shutdown_signal() => return Ok(signal),
            _ = interval.tick() => {
                let status = model.openai_server_status();
                match status.state {
                    EmbeddedState::Failed => anyhow::bail!(
                        "local OpenAI API stopped: {}",
                        status.last_error.as_deref().unwrap_or("unknown error")
                    ),
                    EmbeddedState::Stopped => anyhow::bail!("local OpenAI API stopped unexpectedly"),
                    EmbeddedState::Starting | EmbeddedState::Ready | EmbeddedState::Stopping => {}
                }
            }
        }
    }
}

fn connect_ip(bind_addr: SocketAddr) -> IpAddr {
    if bind_addr.ip().is_unspecified() {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        bind_addr.ip()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        OffloadSplitFit, admission_budget_bytes, cleanup_local_model_only_runtime_event_state,
        effective_gpu_layers, explicit_offload_split, local_capacity_bytes, offload_split_eligible,
        run_local_model_only, split_by_layers, split_capacity_budget_bytes,
    };
    use crate::plugin;
    use crate::runtime::StartupPinnedGpuTarget;
    use crate::system::hardware;

    #[test]
    fn explicit_gpu_layers_split_checks_each_memory_on_its_own() {
        // Qwen3-32B Q8_0 on a 34 GB card with 15 GB of RAM: 56 of 64 layers on the card.
        let fit = split_by_layers(56, 64, 38_300_000_000, 34_180_000_000, 15_000_000_000).unwrap();
        assert_eq!(
            fit,
            OffloadSplitFit {
                gpu_layers: 56,
                layer_count: 64,
                device_bytes: 33_512_500_000,
                device_capacity_bytes: 34_180_000_000,
                host_bytes: 4_787_500_000,
                host_capacity_bytes: 13_500_000_000,
            }
        );
        assert!(
            fit.device_bytes <= fit.device_capacity_bytes
                && fit.host_bytes <= fit.host_capacity_bytes
        );
    }

    #[test]
    fn every_layer_on_the_accelerator_keeps_the_whole_model_budget() {
        assert_eq!(split_by_layers(64, 64, 1, 1, 1), None);
        assert_eq!(split_by_layers(99, 64, 1, 1, 1), None);
        assert_eq!(split_by_layers(1, 0, 1, 1, 1), None);
    }

    #[test]
    fn model_gpu_layers_take_precedence_over_defaults() {
        // The loader gives a config-owned model entry's hardware.gpu_layers
        // precedence over the defaults; admission must split by the same
        // count or it admits against a split the loader will not use.
        let config = plugin::MeshConfig {
            models: vec![plugin::ModelConfigEntry {
                model: "Qwen3-32B-Q8_0.gguf".to_string(),
                hardware: Some(mesh_llm_config::HardwareConfig {
                    gpu_layers: Some(mesh_llm_config::IntegerOrString::Integer(56)),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            defaults: Some(plugin::ModelConfigDefaults {
                hardware: Some(mesh_llm_config::HardwareConfig {
                    gpu_layers: Some(mesh_llm_config::IntegerOrString::Integer(0)),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };

        assert_eq!(
            effective_gpu_layers(&config, Some("Qwen3-32B-Q8_0.gguf")),
            Some(56)
        );
        // A model without a config entry falls back to the defaults.
        assert_eq!(effective_gpu_layers(&config, Some("other.gguf")), Some(0));
        // An ad-hoc model ref (no config ownership) has no explicit split.
        assert_eq!(effective_gpu_layers(&config, None), Some(0));
    }

    #[test]
    fn auto_gpu_layers_mean_no_explicit_split() {
        let config = plugin::MeshConfig {
            models: vec![plugin::ModelConfigEntry {
                model: "model.gguf".to_string(),
                hardware: Some(mesh_llm_config::HardwareConfig {
                    gpu_layers: Some(mesh_llm_config::IntegerOrString::String("auto".to_string())),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        // -1/`auto` is automatic placement, not a layer count: admission
        // keeps the whole-model check.
        assert_eq!(effective_gpu_layers(&config, Some("model.gguf")), Some(-1));
        assert_eq!(u32::try_from(-1).ok(), None);
    }

    #[test]
    fn unified_memory_keeps_the_whole_model_budget() {
        let fit = split_by_layers(32, 64, 40_000_000_000, 24_000_000_000, 32_000_000_000).unwrap();
        // On a SoC the device and host shares are the same physical RAM, so
        // the split budget stays at the whole-model budget even though the
        // two capacities sum to more than the machine holds.
        assert_eq!(
            split_capacity_budget_bytes(&fit, true, 24_000_000_000),
            24_000_000_000
        );
        // Independent memories sum their capacities.
        assert_eq!(
            split_capacity_budget_bytes(&fit, false, 24_000_000_000),
            fit.device_capacity_bytes + fit.host_capacity_bytes
        );
    }

    fn cpu_only_survey() -> hardware::HardwareSurvey {
        // A non-SoC host without enumerated accelerator memory: its whole
        // budget is the RAM-backed one the survey reports in vram_bytes.
        hardware::HardwareSurvey {
            vram_bytes: 32_000_000_000,
            system_ram_bytes: Some(32_000_000_000),
            ram_offload_bytes: 32_000_000_000,
            ..hardware::HardwareSurvey::default()
        }
    }

    #[test]
    fn cpu_only_host_keeps_the_whole_model_check_for_offload_splits() {
        let hw = cpu_only_survey();
        // --max-vram 8 caps the CPU-only host's RAM-backed budget at 8 GB.
        let budget = local_capacity_bytes(Some(8.0), None, &hw, true, false);
        assert_eq!(budget, 8_000_000_000);

        // Zero layers (nothing on an accelerator) and a partial count (10
        // of 64) alike must keep the whole-model check: the host has no
        // accelerator memory to hold a device share, so per-share checks
        // would count the same RAM twice — an 8 GB device share against the
        // capped budget plus a 28.8 GB host allowance, both backed by RAM.
        for gpu_layers in [Some(0), Some(10)] {
            let split = explicit_offload_split(
                true,
                gpu_layers,
                std::path::Path::new("not-reached-on-a-cpu-only-host.gguf"),
                12_000_000_000,
                Some(8.0),
                None,
                &hw,
            );
            assert_eq!(
                split, None,
                "{gpu_layers:?} layers must not admit a split without accelerator memory"
            );
            let error = admission_budget_bytes(split, false, budget, 12_000_000_000)
                .expect_err("a 12 GB model must be rejected against the 8 GB CPU limit");
            assert!(
                error.to_string().contains("never falls back to a split"),
                "the whole-model check must reject it, got: {error}"
            );
        }
    }

    #[test]
    fn offload_opt_out_and_unified_memory_also_keep_the_whole_model_check() {
        // Without the owner's offload opt-in there is no split to admit,
        // even on a host with a discrete card.
        let discrete = hardware::HardwareSurvey {
            vram_bytes: 12_000_000_000,
            gpu_vram: vec![12_000_000_000],
            gpus: vec![hardware::GpuFacts {
                vram_bytes: 12_000_000_000,
                ..hardware::GpuFacts::default()
            }],
            ..hardware::HardwareSurvey::default()
        };
        assert_eq!(
            explicit_offload_split(
                false,
                Some(10),
                std::path::Path::new("not-reached-without-the-opt-in.gguf"),
                12_000_000_000,
                None,
                None,
                &discrete
            ),
            None
        );

        // A unified-memory SoC has no device share independent of its RAM,
        // so an explicit count still keeps the whole-model check.
        let soc = hardware::HardwareSurvey {
            vram_bytes: 16_000_000_000,
            is_soc: true,
            gpus: vec![hardware::GpuFacts {
                vram_bytes: 16_000_000_000,
                unified_memory: true,
                ..hardware::GpuFacts::default()
            }],
            ..hardware::HardwareSurvey::default()
        };
        assert_eq!(
            explicit_offload_split(
                true,
                Some(10),
                std::path::Path::new("not-reached-on-a-soc.gguf"),
                12_000_000_000,
                None,
                None,
                &soc
            ),
            None
        );
    }

    #[test]
    fn independent_memories_admit_the_split_budget() {
        let fit = split_by_layers(56, 64, 38_300_000_000, 34_180_000_000, 15_000_000_000).unwrap();
        assert_eq!(
            admission_budget_bytes(Some(fit), false, 12_000_000_000, 38_300_000_000).unwrap(),
            34_180_000_000 + 13_500_000_000
        );
    }

    /// A mixed host: a small discrete card beside a unified iGPU. The survey
    /// excludes the iGPU from device memory (`memory_bearing_gpus`) and
    /// turns the RAM it frees into the offload credit, but the iGPU stays
    /// pinnable and keeps its `unified_memory` flag.
    fn mixed_host_survey() -> hardware::HardwareSurvey {
        let system_ram = 32_000_000_000u64;
        let discrete = 8_000_000_000u64;
        // The survey's own arithmetic: device memory plus 90% of the RAM
        // beyond it, which is the offload credit too.
        let ram_offload = ((system_ram - discrete) as f64 * 0.90) as u64;
        hardware::HardwareSurvey {
            vram_bytes: discrete + ram_offload,
            system_ram_bytes: Some(system_ram),
            ram_offload_bytes: ram_offload,
            gpus: vec![
                hardware::GpuFacts {
                    vram_bytes: discrete,
                    ..hardware::GpuFacts::default()
                },
                hardware::GpuFacts {
                    vram_bytes: 24_000_000_000,
                    unified_memory: true,
                    ..hardware::GpuFacts::default()
                },
            ],
            ..hardware::HardwareSurvey::default()
        }
    }

    fn pinned_target(unified_memory: bool, vram_bytes: u64) -> StartupPinnedGpuTarget {
        StartupPinnedGpuTarget {
            unified_memory,
            index: 0,
            stable_id: "pin".into(),
            backend_device: "test".into(),
            vram_bytes,
            reserved_bytes: None,
        }
    }

    #[test]
    fn a_unified_pin_on_a_mixed_host_keeps_one_capped_budget() {
        let hw = mixed_host_survey();
        // The iGPU pin's 24 GB is system RAM the survey also sells as the
        // 21.6 GB offload credit: crediting both would admit 45.6 GB against
        // 32 GB of physical RAM. One capped budget, no RAM share.
        let igpu = pinned_target(true, 24_000_000_000);
        assert_eq!(
            local_capacity_bytes(None, Some(&igpu), &hw, true, false),
            24_000_000_000
        );
        assert_eq!(
            local_capacity_bytes(Some(8.0), Some(&igpu), &hw, true, false),
            8_000_000_000
        );
    }

    #[test]
    fn a_discrete_pin_still_gets_independent_shares_on_a_mixed_host() {
        let hw = mixed_host_survey();
        // 8 GB card + the 21.6 GB RAM credit: independent memories, summed.
        let card = pinned_target(false, 8_000_000_000);
        assert_eq!(
            local_capacity_bytes(None, Some(&card), &hw, true, false),
            29_600_000_000
        );
        // ...and the split stays eligible for a discrete pin, while a
        // unified pin cannot split the same RAM against itself.
        assert!(offload_split_eligible(true, Some(&card), &hw));
        assert!(!offload_split_eligible(
            true,
            Some(&pinned_target(true, 24_000_000_000)),
            &hw
        ));
        assert!(offload_split_eligible(true, None, &hw));
    }

    #[test]
    fn a_unified_pin_on_a_mixed_host_keeps_the_whole_model_check_for_splits() {
        let hw = mixed_host_survey();
        let igpu = pinned_target(true, 24_000_000_000);
        // 40 GB across 32 of 64 layers would pass both share checks (20 GB
        // against the pinned heap, 20 GB against the 28.8 GB RAM allowance)
        // and admit a 52.8 GB budget from one 32 GB pool.
        let split = explicit_offload_split(
            true,
            Some(32),
            std::path::Path::new("not-reached-on-a-unified-pin.gguf"),
            40_000_000_000,
            None,
            Some(&igpu),
            &hw,
        );
        assert_eq!(
            split, None,
            "a unified pin cannot host an independent device share"
        );
        let budget = local_capacity_bytes(None, Some(&igpu), &hw, true, false);
        let error = admission_budget_bytes(split, false, budget, 40_000_000_000)
            .expect_err("a 40 GB model must be rejected against the 24 GB pin");
        assert!(
            error.to_string().contains("never falls back to a split"),
            "the whole-model check must reject it, got: {error}"
        );
    }
    use crate::inference::skippy::{SkippyModelHandle, SkippyModelLoadOptions};
    use crate::models::local::{huggingface_hub_cache_dir, scan_hf_cache_fast};
    use crate::runtime::RuntimeOptions;
    use crate::runtime_events::engine::RuntimeEventEngine;
    use crate::runtime_events::{
        clear_runtime_event_engine, install_runtime_event_engine, runtime_event_engine,
    };
    use skippy_inference_api::generation::GenerationRequest;
    use skippy_protocol::{StageKvCacheConfig, StageKvCacheMode};
    use std::path::PathBuf;
    use std::sync::Arc;

    /// The smallest real GGUF already cached under the user's local
    /// Hugging Face hub cache (the same cache `mesh-llm serve` populates),
    /// so this test exercises real inference without a network fetch or a
    /// checked-in fixture. Mirrors the existing `SKIPPY_MM_MODEL`-gated
    /// smoke tests' skip-when-unavailable convention when no cache exists.
    /// Files of a layered package (a snapshot with `model-package.json`) are
    /// left out: its `shared/metadata.gguf` is the smallest GGUF in the cache
    /// but holds no weights, so it cannot be loaded on its own.
    fn smallest_cached_gguf() -> Option<PathBuf> {
        scan_hf_cache_fast(&huggingface_hub_cache_dir())
            .into_iter()
            .filter(|path| {
                !path
                    .ancestors()
                    .any(|dir| dir.join("model-package.json").is_file())
            })
            .filter_map(|path| {
                std::fs::metadata(&path)
                    .ok()
                    .filter(std::fs::Metadata::is_file)
                    .map(|metadata| (path, metadata.len()))
            })
            .min_by_key(|(_, size)| *size)
            .map(|(path, _)| path)
    }

    /// Review defect D1: local-model-only serving of a KV-disabled model
    /// failed every request with "session ... has no tracked position".
    /// `model_id` is unrecognizable to every family heuristic and
    /// `kv_cache.payload` is forced to `Auto`, so KV integration disables
    /// itself through the real unknown-family path in
    /// `kv_integration::model_capability` (the file's own dense tensor
    /// names, not certified-family knowledge, decide the outcome) exactly
    /// as it does for a genuinely uncertified model family.
    #[tokio::test]
    async fn kv_disabled_model_serves() {
        let Some(model_path) = smallest_cached_gguf() else {
            eprintln!(
                "skipping kv_disabled_model_serves: no cached GGUF found under {}",
                huggingface_hub_cache_dir().display()
            );
            return;
        };
        #[cfg(feature = "dynamic-native-runtime")]
        {
            let _ = crate::system::native_runtime::load_local_native_runtime_for_embedded_serving(
                &crate::system::native_runtime::NativeRuntimeStartupSelection::current(),
            );
            if !skippy_runtime::native_runtime_loaded() {
                eprintln!(
                    "skipping kv_disabled_model_serves: no local native runtime bundle discovered (run `just build` first)"
                );
                return;
            }
        }

        let options = SkippyModelLoadOptions::for_direct_gguf(
            "local-test/unrecognized-family-model",
            model_path,
        )
        .with_ctx_size(512)
        .with_generation_concurrency(1)
        .with_kv_cache(Some(StageKvCacheConfig {
            exact_max_bytes: None,
            mode: StageKvCacheMode::LookupRecord,
            max_entries: 8,
            max_bytes: 0,
            l2_max_bytes: 0,
            codec: skippy_protocol::StageKvCacheCodec::Native,
            min_tokens: 8,
            shared_prefix_stride_tokens: 8,
            shared_prefix_record_limit: 2,
            l1_checkpoint_max_bytes: None,
            prefill_admission: Default::default(),
            retention: Default::default(),
        }));

        let handle = SkippyModelHandle::load(options).expect("load kv-disabled local model");
        let backend = handle.backend();

        for attempt in 0..3 {
            let request: GenerationRequest = serde_json::from_value::<
                skippy_inference_api::chat::ChatCompletionRequest,
            >(serde_json::json!({
                "model": "local-test/unrecognized-family-model",
                "messages": [{"role": "user", "content": format!("ping {attempt}")}],
                "max_tokens": 4,
            }))
            .expect("build chat completion request")
            .into();
            backend
                .chat_completion(request)
                .await
                .unwrap_or_else(|error| panic!("completion {attempt} failed: {error}"));
        }
    }

    /// Review defect D3: `--local-model-only` never drained a single
    /// runtime-event fact, because the only production drain call site was
    /// the presentation subscriber's own tick, and this mode deliberately
    /// never attaches a presentation (or any other management) subscriber
    /// -- see this module's own top-of-function comment in
    /// `run_local_model_only`. Proves the SAME wiring pattern
    /// `run_local_model_only` now uses (`spawn_engine_driver` right after
    /// `install_runtime_event_engine`) applies and releases a submitted
    /// terminal with zero subscribers ever attached, matching the plan's
    /// "zero management subscribers" invariant for this mode.
    #[tokio::test]
    async fn engine_driver() {
        use mesh_llm_runtime_event_contracts::{
            FamilyFact, NativeRuntimeEventKind, OperationId, RuntimeEventIngress, RuntimeFact,
            SubmitOutcome,
        };

        let engine = crate::runtime_events::engine::RuntimeEventEngine::new();
        assert_eq!(
            engine.subscribers().active_count(),
            0,
            "local-model-only attaches zero management subscribers before the driver even \
             starts"
        );
        let driver = crate::runtime_events::driver::spawn_engine_driver(engine.clone());

        let reservation = engine
            .reserve_root(OperationId::new(), || {
                RuntimeFact::NativeRuntime(FamilyFact::new(NativeRuntimeEventKind::RuntimeStopped))
            })
            .expect("reservation");
        let fact =
            RuntimeFact::NativeRuntime(FamilyFact::new(NativeRuntimeEventKind::RuntimeStopped));
        assert_eq!(
            reservation.ingress().try_submit(fact),
            SubmitOutcome::Accepted
        );

        for _ in 0..200 {
            if engine.occupied_count() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        assert_eq!(
            engine.occupied_count(),
            0,
            "the engine-owned driver must apply and release the terminal with no subscriber \
             ever attached"
        );
        assert_eq!(
            engine.subscribers().active_count(),
            0,
            "draining must never require or create a subscriber"
        );

        driver.abort();
    }

    /// Startup errors after the engine and driver are installed must stop the
    /// driver before removing the process-local engine. An invalid config
    /// reaches the first fallible startup step after that installation.
    #[tokio::test]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn startup_config_error_cleans_the_installed_engine() {
        clear_runtime_event_engine();
        let config_file = tempfile::NamedTempFile::new().expect("temporary config path");
        std::fs::write(config_file.path(), b"[").expect("write invalid config");

        let result = run_local_model_only(RuntimeOptions {
            local_model_only: true,
            config: Some(config_file.path().to_path_buf()),
            ..RuntimeOptions::default()
        })
        .await;

        let error = result.expect_err("invalid config must fail startup");
        assert!(
            format!("{error:#}").contains("Invalid config"),
            "startup must reach config loading after engine installation: {error:#}"
        );
        assert!(
            runtime_event_engine().is_none(),
            "startup failure must uninstall its engine after stopping its driver"
        );
    }

    /// The weak reference observes the driver's Arc disappearing only after
    /// `stop_and_wait` has completed, proving cleanup does not uninstall an
    /// engine while its driver task is still retaining it.
    #[tokio::test]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn startup_cleanup_waits_for_driver_before_uninstalling_engine() {
        clear_runtime_event_engine();
        let engine = RuntimeEventEngine::new();
        let weak_engine = Arc::downgrade(&engine);
        install_runtime_event_engine(engine.clone());
        let mut driver = Some(crate::runtime_events::driver::spawn_engine_driver(
            engine.clone(),
        ));

        cleanup_local_model_only_runtime_event_state(Some(&engine), &mut driver).await;

        assert!(driver.is_none());
        assert!(runtime_event_engine().is_none());
        drop(engine);
        assert!(
            weak_engine.upgrade().is_none(),
            "stopped driver must not retain the uninstalled engine"
        );
    }
}

#[cfg(test)]
mod local_capacity_tests {
    use super::local_capacity_bytes;
    use crate::runtime::StartupPinnedGpuTarget;
    use crate::system::hardware::{GpuFacts, HardwareSurvey};

    fn windows_4070_ti() -> HardwareSurvey {
        HardwareSurvey {
            vram_bytes: 31_427_447_193,
            gpu_vram: vec![12_878_610_432],
            gpu_reserved: vec![None],
            gpus: vec![GpuFacts {
                vram_bytes: 12_878_610_432,
                ..GpuFacts::default()
            }],
            ram_offload_bytes: 18_548_836_761,
            ..HardwareSurvey::default()
        }
    }

    #[test]
    fn local_model_only_admits_against_the_opt_in_local_budget() {
        let hw = windows_4070_ti();
        assert_eq!(
            local_capacity_bytes(None, None, &hw, false, false),
            12_878_610_432
        );
        assert_eq!(
            local_capacity_bytes(None, None, &hw, true, false),
            31_427_447_193
        );

        let pinned = StartupPinnedGpuTarget {
            unified_memory: false,
            index: 0,
            stable_id: "pci:0000:01:00.0".to_string(),
            backend_device: "CUDA0".to_string(),
            vram_bytes: 12_878_610_432,
            reserved_bytes: None,
        };
        assert_eq!(
            local_capacity_bytes(None, Some(&pinned), &hw, false, false),
            12_878_610_432
        );
        assert_eq!(
            local_capacity_bytes(None, Some(&pinned), &hw, true, false),
            31_427_447_193
        );
        assert_eq!(
            local_capacity_bytes(None, Some(&pinned), &hw, false, true),
            18_548_836_761,
            "CPU ONNX uses host RAM even when the model has a GPU pin"
        );
    }

    #[test]
    fn max_vram_caps_the_device_and_keeps_the_ram_credit_on_top() {
        // --max-vram 6 on the 12.9 GB card: 6 GB of device memory, plus the
        // 18.5 GB RAM credit once host-RAM offload is on (#3179).
        let hw = windows_4070_ti();
        assert_eq!(
            local_capacity_bytes(Some(6.0), None, &hw, false, false),
            6_000_000_000
        );
        assert_eq!(
            local_capacity_bytes(Some(6.0), None, &hw, true, false),
            24_548_836_761
        );

        let pinned = StartupPinnedGpuTarget {
            unified_memory: false,
            index: 0,
            stable_id: "pci:0000:01:00.0".to_string(),
            backend_device: "CUDA0".to_string(),
            vram_bytes: 12_878_610_432,
            reserved_bytes: None,
        };
        assert_eq!(
            local_capacity_bytes(Some(6.0), Some(&pinned), &hw, false, false),
            6_000_000_000
        );
        assert_eq!(
            local_capacity_bytes(Some(6.0), Some(&pinned), &hw, true, false),
            24_548_836_761
        );
        assert_eq!(
            local_capacity_bytes(Some(6.0), Some(&pinned), &hw, true, true),
            6_000_000_000,
            "the cap bounds a CPU ONNX runtime's RAM-only budget"
        );
    }
}
