//! Bridge between CLI dispatch and [`mesh_llm_analytics`].
//!
//! Kept out of `mesh_llm_analytics` so that crate stays a leaf with no CLI or
//! hardware dependencies, and out of the shipped binary crate because these
//! are reporting policy decisions, not dispatch wiring.

use mesh_llm_analytics::{Event, Properties};
use mesh_llm_cli::{Cli, Command};
use mesh_llm_events::{CliCommandFamily, CliCommandOutcome};
use std::ffi::OsString;
use std::path::Path;
use std::time::Instant;

mod hardware_probe;
pub use hardware_probe::HardwareReport;

/// Whether this process is an internal plugin service rather than something a
/// person started.
///
/// `serve` spawns its own executable back with the hidden `--plugin <id>`
/// flag (see `blobstore_plugin_spec`). That child reaches the same CLI entry
/// point, so without this it initializes reporting too and the node is
/// counted twice: two `serve_started` — the child's carrying
/// `model_requested: false`, because it was handed no model — and two
/// `hardware_profile` for one machine, against a single `serve_stopped` from
/// the parent. A node with N plugins would report N+1 of each.
///
/// The parent has already reported. The child is an implementation detail of
/// that same session, so it reports nothing.
fn is_internal_plugin_service(cli: &Cli) -> bool {
    cli.plugin.is_some()
}

/// Whether mesh-llm spawned this process as an internal helper.
///
/// The updater runs the freshly extracted binary with `--version` to verify a
/// bundle before installing it. That child reaches the same entry point, so
/// without this it reports a command, records the new build as the current
/// version, and thereby steals the version transition from the restart that
/// actually applies the update -- which then reads as `Unchanged` and gets
/// classified `external`. Worse, an install that fails after verification
/// leaves a recorded upgrade that never happened.
///
/// Same reasoning as [`is_internal_plugin_service`]: the process exists to
/// serve a user action already being reported, so it reports nothing itself.
fn is_internal_helper() -> bool {
    std::env::var_os(mesh_llm_analytics::ENV_INTERNAL_HELPER).is_some()
}

/// Start reporting for this process, unless the command is itself an
/// analytics command or an internal plugin service.
///
/// Running `mesh-llm analytics disable` must not report anything: a command
/// whose purpose is to stop reporting is the worst possible moment to report.
/// `mesh-llm analytics status` is excluded for the same reason — asking what
/// is collected should not itself be collected.
pub fn init_for_cli(cli: &Cli) {
    if matches!(cli.command, Some(Command::Analytics { .. }))
        || is_internal_plugin_service(cli)
        || is_internal_helper()
    {
        return;
    }
    let status =
        mesh_llm_analytics::init(crate::analytics::config_preference(cli.config.as_deref()));
    start_engine_reporting(&status);
}

/// Start Skippy's engine reporting under mesh-llm's consent.
///
/// Skippy reports engine events (`generation`, `model_load`,
/// `host_profile`) to its own project. Inside mesh-llm it runs only when
/// mesh-llm's own reporting resolved on, after mesh-llm's disclosure, and
/// with mesh-llm's install identifier, so a machine is one identity across
/// both projects and one opt-out stops both.
fn start_engine_reporting(status: &mesh_llm_analytics::Status) {
    let Some(install_id) = status
        .install_id
        .as_deref()
        .filter(|_| status.disposition.is_enabled() && status.endpoint.is_some())
    else {
        return;
    };
    skippy_analytics::init_embedded(
        skippy_analytics::Host {
            name: "mesh-llm",
            version: skippy_analytics::Label::sanitize_or_redact(
                mesh_llm_build_info::BUILD_VERSION,
            ),
            internal: mesh_llm_analytics::is_internal_run(),
        },
        install_id,
    );
}

/// Start reporting when the CLI failed to parse, so install and version
/// counts are not silently biased toward well-formed invocations.
///
/// `raw_args` is argv. A malformed analytics invocation
/// (`mesh-llm analytics --typo`, `mesh-llm analytics --help`) never reaches
/// the parsed exclusion in [`init_for_cli`], so it is excluded here too —
/// otherwise the one command family promised not to report would report.
pub fn init_for_unparsed(raw_args: &[OsString], config_path: Option<&Path>) {
    if mesh_llm_cli::raw_args_invoke_analytics(raw_args) || is_internal_helper() {
        return;
    }
    mesh_llm_analytics::init(crate::analytics::config_preference(config_path));
}

/// Why a `serve` session or a one-shot command failed, from a fixed list.
///
/// Classified from typed errors, never from text, so no path, model name, or
/// message rides along. The typed contexts the runtime installer and the model
/// downloaders attach come first: a model download that failed on a permission
/// error is `model_download`. Then the io kinds and the config parser anywhere
/// in the chain. A failure with no recognised cause is `other`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    /// The port `serve` binds is already held, typically by another node.
    PortInUse,
    PermissionDenied,
    /// No compatible native runtime could be resolved, or it would not load.
    RuntimeUnavailable,
    ModelDownload,
    /// The config file is not valid TOML for the config schema.
    ConfigInvalid,
    Other,
}

impl FailureKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PortInUse => "port_in_use",
            Self::PermissionDenied => "permission_denied",
            Self::RuntimeUnavailable => "runtime_unavailable",
            Self::ModelDownload => "model_download",
            Self::ConfigInvalid => "config_invalid",
            Self::Other => "other",
        }
    }

    pub fn classify(error: &anyhow::Error) -> Self {
        // A resolution that could not enumerate its candidates (an unreadable
        // cache, say) carries the real cause below it, so that cause decides.
        let resolution = find::<skippy_runtime_install::NativeRuntimeResolutionError>(error);
        if let Some(resolution) = resolution
            && resolution.enumeration_failed
            && let Some(kind) = Self::from_io_and_config(error)
        {
            return kind;
        }
        if carries::<skippy_ffi::NativeRuntimeLoadError>(error)
            || resolution.is_some()
            || carries::<skippy_runtime_install::NativeRuntimeFetchError>(error)
        {
            return Self::RuntimeUnavailable;
        }
        // Only a failure where model files are downloaded: a Hub error from a
        // metadata lookup (`models show`) is not a download failure.
        if carries::<skippy_model_hf::ModelDownloadError>(error) {
            return Self::ModelDownload;
        }
        Self::from_io_and_config(error).unwrap_or(Self::Other)
    }

    /// The io kinds and the config parser anywhere in the chain.
    fn from_io_and_config(error: &anyhow::Error) -> Option<Self> {
        for cause in error.chain() {
            if let Some(io) = cause.downcast_ref::<std::io::Error>() {
                match io.kind() {
                    std::io::ErrorKind::AddrInUse => return Some(Self::PortInUse),
                    std::io::ErrorKind::PermissionDenied => return Some(Self::PermissionDenied),
                    _ => {}
                }
            }
            if cause.is::<toml::de::Error>() {
                return Some(Self::ConfigInvalid);
            }
        }
        None
    }
}

/// Whether `error` carries a `T`, as its root, as a source in its chain, or as
/// context attached with `anyhow::Context`, which only `downcast_ref` finds.
fn carries<T>(error: &anyhow::Error) -> bool
where
    T: std::error::Error + Send + Sync + 'static,
{
    find::<T>(error).is_some()
}

/// The `T` that `error` carries, wherever [`carries`] would find it.
fn find<T>(error: &anyhow::Error) -> Option<&T>
where
    T: std::error::Error + Send + Sync + 'static,
{
    error
        .downcast_ref::<T>()
        .or_else(|| error.chain().find_map(|cause| cause.downcast_ref::<T>()))
}

/// Record the outcome of a one-shot command.
///
/// The family, the outcome and, for a failed command, its [`FailureKind`] are
/// reported. All three are closed enums, so no argument, path, model name, or
/// error text can ride along.
pub fn record_cli_command(
    family: CliCommandFamily,
    outcome: CliCommandOutcome,
    error: Option<&anyhow::Error>,
) {
    let mut properties = Properties::new()
        .with("family", family.as_str())
        .with("outcome", outcome.as_str());
    if outcome == CliCommandOutcome::Failed
        && let Some(error) = error
    {
        properties = properties.with("failure", FailureKind::classify(error).as_str());
    }
    mesh_llm_analytics::capture(Event::CliCommand, properties);
}

/// A `serve` session being measured from start to shutdown.
pub struct ServeSession {
    started: Instant,
}

impl ServeSession {
    /// Record that a runtime surface started, and begin timing it.
    ///
    /// The hardware profile is not reported here: with a dynamic native
    /// runtime the survey reads devices from the loaded runtime, which is not
    /// loaded yet at this point. The caller reports it once runtime
    /// initialization has finished, see [`report_hardware_profile`].
    pub fn start(cli: &Cli) -> Self {
        mesh_llm_analytics::capture(Event::ServeStarted, serve_properties(cli));
        Self {
            started: Instant::now(),
        }
    }

    /// Record the session ending, bucketing how long it lasted, and for a
    /// failed session its [`FailureKind`].
    ///
    /// Session length is the signal that separates a node someone actually
    /// runs from one that crashed or was tried once.
    pub fn finish(self, outcome: Result<(), &anyhow::Error>) {
        let mut properties = Properties::new()
            .with(
                "session_length",
                mesh_llm_analytics::bucket_duration_secs(self.started.elapsed().as_secs()),
            )
            .with("succeeded", outcome.is_ok());
        if let Err(error) = outcome {
            properties = properties.with("failure", FailureKind::classify(error).as_str());
        }
        mesh_llm_analytics::capture(Event::ServeStopped, properties);
    }
}

/// Shape of a runtime surface invocation, from flags only.
fn serve_properties(cli: &Cli) -> Properties {
    Properties::new()
        .with("surface", if cli.node.client { "client" } else { "serve" })
        .with("auto", cli.joining.auto)
        // Whether peers were named, never which peers.
        .with("joined_explicitly", !cli.joining.join.is_empty())
        // Whether discovery was requested, never the mesh name given to it.
        .with("discover", cli.joining.discover.is_some())
        .with("publish", cli.mesh_policy.publish)
        .with("headless", cli.node.headless)
        // Whether a model was requested, never which one: both `--model` and
        // `--gguf` take filesystem paths.
        .with(
            "model_requested",
            !cli.serving.model.is_empty() || !cli.serving.gguf.is_empty(),
        )
        // Whether this node manages its own upgrades. Without it an
        // auto-updating fleet and a hand-run node are indistinguishable.
        .with("auto_update", cli.auto_update)
        // Whether this process is the second half of a self-update.
        //
        // A self-update `exec`s a new binary, so one user session produces
        // two `serve_started` and at most one `serve_stopped`. The first
        // process may or may not have flushed before it was replaced, which
        // makes the duplicate nondeterministic. Marking the continuation is
        // what lets it be excluded instead of quietly inflating starts.
        .with("post_update_restart", is_post_update_restart())
}

/// Whether the self-updater `exec`d this process.
fn is_post_update_restart() -> bool {
    std::env::var_os(mesh_llm_analytics::ENV_SELF_UPDATE_MARKER).is_some()
}

/// Report the shape of this machine, once per serving process.
///
/// Call it after native runtime initialization: with a dynamic runtime
/// (every Windows host, and release builds elsewhere) the survey takes devices
/// and memory from the loaded runtime, and before the load it falls back to
/// what the OS reports. On Windows that fallback counts display adapters the
/// runtime cannot use and misses an integrated GPU's shared memory, so a
/// report sent earlier describes a different machine than the node advertises.
///
/// Hardware probes shell out to platform tools, so this runs on a blocking
/// thread and reports whenever it finishes. Startup never waits for it. The
/// returned owner cancels and joins probes before runtime teardown.
pub fn report_hardware_profile() -> HardwareReport {
    HardwareReport::start(|| {
        use mesh_llm_system::hardware::Metric;

        // Note the metric *not* requested: `Metric::Hostname` would name the
        // machine, so it is never collected rather than collected and then
        // dropped.
        let survey = mesh_llm_system::hardware::query(&[
            Metric::GpuName,
            Metric::VramBytes,
            Metric::GpuCount,
            Metric::IsSoc,
        ]);
        let profile = skippy_hardware_profile::host_runtime_profile();
        if skippy_hardware_profile::probe::is_cancelled() {
            return;
        }
        let flavors = &profile.available_flavors;
        mesh_llm_analytics::capture(
            Event::HardwareProfile,
            hardware_properties(&survey, flavors),
        );
        // Skippy's engine events carry the machine class, and Skippy's
        // project gets `host_profile`, both from this one survey.
        let hardware = serving_hardware(&survey, flavors);
        skippy_analytics::capture(
            skippy_analytics::Event::HostProfile,
            skippy_host_profile(&profile, &survey, &hardware),
        );
        skippy_analytics::set_serving_hardware(hardware);
    })
}

/// Skippy's `host_profile`, with every GPU field taken from mesh's survey.
///
/// Skippy's own probe sees less than the survey on some machines: on a
/// Windows iGPU it finds the name but no device, no memory, and no unified
/// memory, and falls back to ranking ROCm first. Overwriting those fields with
/// the survey's keeps `host_profile` and `generation` describing the machine
/// the same way. Backend availability and system RAM still come from the
/// probe and survey as before.
fn skippy_host_profile(
    profile: &skippy_native_runtime::HostRuntimeProfile,
    survey: &mesh_llm_system::hardware::HardwareSurvey,
    hardware: &skippy_analytics::ServingHardware,
) -> skippy_analytics::Properties {
    let gpu_model = match gpu_model(survey) {
        mesh_llm_analytics::Value::Text(label) => {
            skippy_analytics::Label::sanitize_or_redact(label.as_str()).into()
        }
        mesh_llm_analytics::Value::Static(text) => skippy_analytics::Value::from(text),
        _ => skippy_analytics::Value::from("unreported"),
    };
    // Use the probe's backend capabilities. All GPU facts come from the survey,
    // including the absence of measured accelerator memory.
    let capabilities = skippy_native_runtime::HostRuntimeProfile {
        gpus: Vec::new(),
        ..profile.clone()
    };
    let properties =
        skippy_analytics::host_profile::properties(&capabilities, survey.system_ram_bytes)
            .with("gpu_model", gpu_model)
            .with("gpu_family", hardware.gpu_family.clone())
            .with(
                "gpu_count",
                skippy_analytics::bucket_count(u64::from(survey.gpu_count)),
            )
            .with("unified_memory", survey.is_soc)
            .with("backend", hardware.backend);
    match hardware.vram_gb {
        Some(vram_gb) => properties.with("vram_gb", vram_gb),
        None => properties,
    }
}

/// Build hardware properties from a survey and the detected backends.
///
/// Device names are slugged, the GPU count is bucketed, memory is whole GiB,
/// and the available
/// backends become one boolean each so they stay queryable without needing an
/// array property.
///
/// `HardwareSurvey` also carries a hostname, and its `GpuFacts` carry
/// `stable_id`, `pci_bdf`, `vendor_uuid`, `metal_registry_id`, `dxgi_luid`,
/// and `pnp_instance_id`. Those identify a machine rather than describe it,
/// and none of them are read here.
fn hardware_properties(
    survey: &mesh_llm_system::hardware::HardwareSurvey,
    flavors: &std::collections::BTreeSet<skippy_native_runtime::NativeRuntimeBackendKind>,
) -> Properties {
    use skippy_native_runtime::NativeRuntimeBackendKind as Backend;

    let mut properties = Properties::new()
        .with(
            "gpu_count",
            mesh_llm_analytics::bucket_count(u64::from(survey.gpu_count)),
        )
        .with("unified_memory", survey.is_soc)
        .with("backend_metal", flavors.contains(&Backend::Metal))
        .with("backend_cuda", flavors.contains(&Backend::Cuda))
        .with("backend_rocm", flavors.contains(&Backend::Rocm))
        .with("backend_vulkan", flavors.contains(&Backend::Vulkan));

    // Whole GiB rather than ranges. The ranges shared their edges, and the
    // VRAM budget moves a little between runs, so one install could land in
    // `8-16` on one start and `16-32` on the next and be counted in both.
    // New property names, because PostHog fixes a property's type on first
    // sight and the old ones are strings.
    if survey.vram_bytes > 0 {
        properties = properties.with("vram_gb", mesh_llm_analytics::gigabytes(survey.vram_bytes));
    }
    if let Some(system_ram) = survey.system_ram_bytes.filter(|bytes| *bytes > 0) {
        properties = properties.with("system_ram_gb", mesh_llm_analytics::gigabytes(system_ram));
    }
    // Always set. Leaving the property absent when the probe returns no name
    // collapses every such install into one unlabelled bucket, which reads as
    // "unknown" when it usually means "no GPU at all" -- a different and more
    // interesting answer. The two reasons it can be missing are split apart
    // rather than merged.
    properties = properties.with("gpu_model", gpu_model(survey));
    properties
}

/// The `gpu_model` value for a survey.
///
/// A name is only reported when a naming probe actually stands behind it.
/// `HardwareSurvey` documents that `hydrate_gpu_facts_with_identities`
/// backfills placeholder `"GPU N"` names tagged [`GpuNameSource::Unknown`],
/// and `CpuBrandString` is a CPU string kept only so older surveys still
/// deserialize. Slugging either would invent a convincing-looking device --
/// `gpu-0`, or a CPU model reported as a GPU -- so both are `unreported`.
///
/// "No GPU" is only claimed when nothing in the survey evidences one. The
/// naming and counting probes fail independently of each other, so the
/// per-device facts are consulted rather than trusting `gpu_count` alone.
///
/// `vram_bytes` is deliberately *not* evidence: it is a budget, not a device
/// fact, and on a machine with no accelerator it is the RAM-offload credit,
/// which is routinely non-zero. Treating it as a GPU would report `unreported`
/// for every GPU-less Linux host.
fn gpu_model(survey: &mesh_llm_system::hardware::HardwareSurvey) -> mesh_llm_analytics::Value {
    use mesh_llm_system::hardware::GpuNameSource;

    let probed_name = survey.gpu_name.as_deref().filter(|_| {
        !matches!(
            survey.gpu_name_source,
            None | Some(GpuNameSource::Unknown) | Some(GpuNameSource::CpuBrandString)
        )
    });
    if let Some(name) = probed_name {
        return mesh_llm_analytics::Value::from(mesh_llm_analytics::Label::slug_or_redact(name));
    }

    let has_a_gpu = survey.gpu_count > 0 || !survey.gpus.is_empty() || !survey.gpu_vram.is_empty();
    if has_a_gpu {
        // A device is there; nothing trustworthy named it.
        mesh_llm_analytics::Value::from("unreported")
    } else {
        mesh_llm_analytics::Value::from("none")
    }
}

/// The machine class Skippy's `generation` events carry: backend, GPU
/// family, and VRAM, from the same survey `hardware_profile` reports.
fn serving_hardware(
    survey: &mesh_llm_system::hardware::HardwareSurvey,
    flavors: &std::collections::BTreeSet<skippy_native_runtime::NativeRuntimeBackendKind>,
) -> skippy_analytics::ServingHardware {
    let gpu_family = match gpu_model(survey) {
        mesh_llm_analytics::Value::Text(label) => gpu_family(label.as_str()).map_or_else(
            || skippy_analytics::Value::from("unreported"),
            |family| skippy_analytics::Label::sanitize_or_redact(family.as_str()).into(),
        ),
        mesh_llm_analytics::Value::Static(text) => skippy_analytics::Value::from(text),
        _ => skippy_analytics::Value::from("unreported"),
    };
    skippy_analytics::ServingHardware {
        backend: serving_backend(survey, flavors),
        gpu_family,
        vram_gb: accelerator_memory_gb(survey),
    }
}

/// GPU memory in whole GiB, without the RAM-offload credit that
/// `vram_bytes` carries on discrete-GPU and CPU-only hosts. `None` when no
/// accelerator memory is left, so a GPU-less host reports no `vram_gb`.
fn accelerator_memory_gb(survey: &mesh_llm_system::hardware::HardwareSurvey) -> Option<u64> {
    let bytes = survey.vram_bytes.saturating_sub(survey.ram_offload_bytes);
    (bytes > 0).then(|| mesh_llm_analytics::gigabytes(bytes))
}

/// The backend this machine serves on, as known when the survey ran.
///
/// The loaded runtime names its devices (`CUDA0`, `MTL0`, `Vulkan0`,
/// `ROCm0`). When the survey ran before a runtime loaded, the best backend
/// this machine can run stands in. `generation` replaces this with the
/// loaded runtime's own devices once it is serving, so a configured selection
/// such as Vulkan on a CUDA host is reported as what ran.
fn serving_backend(
    survey: &mesh_llm_system::hardware::HardwareSurvey,
    flavors: &std::collections::BTreeSet<skippy_native_runtime::NativeRuntimeBackendKind>,
) -> &'static str {
    use skippy_native_runtime::NativeRuntimeBackendKind as Backend;

    let device_backend = survey
        .gpus
        .iter()
        .filter_map(|gpu| gpu.backend_device.as_deref())
        .find_map(skippy_analytics::backend_of_device);
    if let Some(backend) = device_backend {
        return backend;
    }
    [
        (Backend::Cuda, "cuda"),
        (Backend::Rocm, "rocm"),
        (Backend::Metal, "metal"),
        (Backend::Vulkan, "vulkan"),
    ]
    .into_iter()
    .find(|(kind, _)| flavors.contains(kind))
    .map_or("cpu", |(_, name)| name)
}

/// Words in a device slug that name a vendor or a form factor, not a part.
const GPU_FAMILY_NOISE: &[&str] = &[
    "nvidia",
    "geforce",
    "amd",
    "intel",
    "r",
    "tm",
    "gpu",
    "graphics",
    "laptop",
    "generation",
];

/// Reduce a `gpu_model` slug to its family: `apple-m4-max` and `apple-m4-pro`
/// are `apple-m4`, `nvidia-geforce-rtx-4090-laptop-gpu` is `rtx-4090`,
/// `nvidia-gb10` is `gb10`.
///
/// A leading device count (`2-nvidia-…`) is dropped, a second device in a
/// mixed-GPU name is cut off, and the result is at most three segments, so
/// the family has fewer values than `gpu_model` and never more.
fn gpu_family(slug: &str) -> Option<mesh_llm_analytics::Label> {
    let mut segments = slug
        .split('-')
        .skip_while(|segment| segment.chars().all(|c| c.is_ascii_digit()))
        .peekable();
    let first = *segments.peek()?;
    if first == "apple" {
        let family = segments.take(2).collect::<Vec<_>>().join("-");
        return mesh_llm_analytics::Label::sanitize(&family);
    }
    let mut kept = Vec::new();
    for (index, segment) in segments.enumerate() {
        if index > 0 && segment == first {
            // A second device's vendor prefix: `rtx-5090-nvidia-geforce-…`.
            break;
        }
        if !GPU_FAMILY_NOISE.contains(&segment) {
            kept.push(segment);
        }
    }
    kept.truncate(3);
    mesh_llm_analytics::Label::sanitize(&kept.join("-"))
}

/// Record a model download attempt, which is the clearest signal of what
/// people are *trying* — a failed download still answers the question.
pub fn record_model_download(model_ref: &str, succeeded: bool) {
    mesh_llm_analytics::capture(
        Event::ModelDownload,
        Properties::new()
            .with(
                "model",
                mesh_llm_analytics::Label::sanitize_or_redact(model_ref),
            )
            .with("succeeded", succeeded),
    );
}

/// Deliver anything still queued, within the crate's shutdown budget.
pub async fn shutdown() {
    tokio::join!(mesh_llm_analytics::shutdown(), skippy_analytics::shutdown());
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn classify(error: anyhow::Error) -> &'static str {
        FailureKind::classify(&error).as_str()
    }

    #[test]
    fn failure_kind_reads_io_kinds_under_context() {
        let held = std::io::Error::from(std::io::ErrorKind::AddrInUse);
        assert_eq!(
            classify(anyhow::Error::new(held).context("bind API port 9337")),
            "port_in_use"
        );
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert_eq!(
            classify(anyhow::Error::new(denied).context("write config")),
            "permission_denied"
        );
        let other = std::io::Error::from(std::io::ErrorKind::NotFound);
        assert_eq!(classify(anyhow::Error::new(other)), "other");
    }

    #[test]
    fn failure_kind_recognises_runtime_download_and_config_errors() {
        let runtime = skippy_ffi::NativeRuntimeLoadError::Load("missing symbol".into());
        assert_eq!(
            classify(anyhow::Error::from(runtime).context("load native runtime")),
            "runtime_unavailable"
        );
        assert_eq!(
            classify(
                anyhow::Error::from(hf_hub::HFError::CacheNotEnabled)
                    .context(skippy_model_hf::ModelDownloadError)
            ),
            "model_download"
        );
        let toml = toml::from_str::<toml::Value>("not = = toml").unwrap_err();
        assert_eq!(
            classify(anyhow::Error::from(toml).context("Invalid config")),
            "config_invalid"
        );
    }

    #[test]
    fn failure_kind_ignores_error_text() {
        // Only types count: a message that names a port or a runtime is other.
        assert_eq!(
            classify(anyhow::anyhow!(
                "address already in use: native runtime load failed"
            )),
            "other"
        );
    }

    #[test]
    fn failure_kind_keeps_a_download_that_failed_on_io_a_download_failure() {
        // HFError::Io wraps the io error transparently, so the chain shows the
        // Hugging Face error, not a permission error.
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let error = anyhow::Error::from(hf_hub::HFError::from(denied))
            .context(skippy_model_hf::ModelDownloadError);
        assert_eq!(classify(error), "model_download");
    }

    #[test]
    fn failure_kind_reads_the_resolution_error_the_installer_attaches_as_context() {
        // install_native_runtime returns the resolver's error with the
        // explanation as its outermost context, which the source chain does
        // not show as a NativeRuntimeResolutionError.
        let explanation = skippy_runtime_install::NativeRuntimeResolutionError {
            summary: "no native runtime candidate qualifies".into(),
            selection: skippy_runtime_install::RuntimeSelection::Recommended,
            catalogs: Default::default(),
            candidates: Vec::new(),
            set_aside: 0,
            enumeration_failed: false,
        };
        let error = anyhow::anyhow!("no compatible native runtime").context(explanation);
        assert_eq!(classify(error.context("setup")), "runtime_unavailable");
    }

    #[test]
    fn failure_kind_reads_the_cause_of_a_resolution_that_could_not_enumerate() {
        // An unreadable runtime cache: the resolver keeps the io error below
        // its explanation and marks the enumeration as failed.
        let explanation = || skippy_runtime_install::NativeRuntimeResolutionError {
            summary: "native runtime candidates could not be enumerated".into(),
            selection: skippy_runtime_install::RuntimeSelection::Recommended,
            catalogs: Default::default(),
            candidates: Vec::new(),
            set_aside: 0,
            enumeration_failed: true,
        };
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let error = anyhow::Error::new(denied)
            .context("read native runtime cache")
            .context(explanation());
        assert_eq!(classify(error), "permission_denied");
        // With no io cause it is still a runtime the node could not get.
        let error = anyhow::anyhow!("cache index is corrupt").context(explanation());
        assert_eq!(classify(error), "runtime_unavailable");
    }

    #[test]
    fn failure_kind_reads_a_runtime_archive_that_could_not_be_fetched() {
        // download_runtime_archive attaches NativeRuntimeFetchError to the
        // HTTP failure, a 404 for a selected runtime's archive included.
        let error = anyhow::anyhow!("HTTP status client error (404 Not Found)").context(
            skippy_runtime_install::NativeRuntimeFetchError(
                "native runtime request failed for https://example.invalid/runtime.tar.gz".into(),
            ),
        );
        assert_eq!(
            classify(error.context("install runtime")),
            "runtime_unavailable"
        );
    }

    #[test]
    fn failure_kind_leaves_a_hub_metadata_lookup_out_of_model_downloads() {
        // `models show` gets a Hub error for repository metadata without
        // reaching a file download.
        let lookup = anyhow::Error::from(hf_hub::HFError::CacheNotEnabled).context("show model");
        assert_eq!(classify(lookup), "other");
    }

    #[test]
    fn serve_properties_describe_shape_without_naming_anything() {
        let cli = Cli::parse_from([
            "mesh-llm",
            "--auto",
            "--join",
            "some-secret-peer-token",
            "--model",
            "Qwen2.5-32B-Instruct",
        ]);
        let properties = serve_properties(&cli);
        let rendered = format!("{properties:?}");

        assert!(rendered.contains("joined_explicitly"));
        assert!(!rendered.contains("some-secret-peer-token"), "{rendered}");
        assert!(!rendered.contains("Qwen2.5-32B-Instruct"), "{rendered}");
    }

    #[test]
    fn an_internal_plugin_service_is_not_a_started_node() {
        // `serve` spawns `mesh-llm --log-format json --plugin blobstore`.
        // Observed against a local sink before this guard: one user `serve`
        // produced two `serve_started` (the second `model_requested: false`)
        // and two `hardware_profile`, against one `serve_stopped`.
        let plugin = Cli::parse_from(["mesh-llm", "--log-format", "json", "--plugin", "blobstore"]);
        assert!(is_internal_plugin_service(&plugin));

        let user_serve = Cli::parse_from(["mesh-llm", "--gguf", "/tmp/model.gguf"]);
        assert!(!is_internal_plugin_service(&user_serve));
    }

    #[test]
    fn gguf_paths_never_reach_the_properties() {
        let cli = Cli::parse_from(["mesh-llm", "--gguf", "/Users/dan/models/private.gguf"]);
        let rendered = format!("{:?}", serve_properties(&cli));
        assert!(!rendered.contains("/Users/dan"), "{rendered}");
        assert!(rendered.contains("model_requested"));
    }

    fn survey(
        gpu_name: Option<&str>,
        gpu_count: u8,
        vram_bytes: u64,
        is_soc: bool,
    ) -> mesh_llm_system::hardware::HardwareSurvey {
        // A real naming probe stands behind a name unless a test says otherwise.
        let source = gpu_name
            .is_some()
            .then_some(mesh_llm_system::hardware::GpuNameSource::NativeRuntimeDevice);
        survey_named_by(gpu_name, source, gpu_count, vram_bytes, is_soc)
    }

    fn survey_named_by(
        gpu_name: Option<&str>,
        gpu_name_source: Option<mesh_llm_system::hardware::GpuNameSource>,
        gpu_count: u8,
        vram_bytes: u64,
        is_soc: bool,
    ) -> mesh_llm_system::hardware::HardwareSurvey {
        mesh_llm_system::hardware::HardwareSurvey {
            gpu_name_source,
            vram_bytes,
            gpu_name: gpu_name.map(str::to_owned),
            gpu_count,
            // A real survey can carry this. The assertions below check it
            // never reaches the properties.
            hostname: Some("dans-macbook-pro.local".to_owned()),
            is_soc,
            gpu_vram: Vec::new(),
            gpu_reserved: Vec::new(),
            gpus: Vec::new(),
            system_ram_bytes: None,
            ram_offload_bytes: 0,
        }
    }

    fn metal_only() -> std::collections::BTreeSet<skippy_native_runtime::NativeRuntimeBackendKind> {
        std::collections::BTreeSet::from([skippy_native_runtime::NativeRuntimeBackendKind::Metal])
    }

    /// A Windows laptop iGPU served on Vulkan: Skippy's probe finds the name
    /// but no device or memory, and would rank ROCm first. `host_profile`
    /// must describe it as `generation` does, from the survey.
    #[test]
    fn skippy_host_profile_takes_the_machine_class_from_the_survey() {
        use skippy_native_runtime::{HostGpuProfile, HostRuntimeProfile, NativeRuntimeBackendKind};

        let mut survey = survey(Some("AMD Radeon 780M Graphics"), 1, 8 << 30, true);
        survey.gpus = vec![mesh_llm_system::hardware::GpuFacts {
            backend_device: Some("Vulkan0".to_string()),
            ..Default::default()
        }];
        let mut profile = HostRuntimeProfile {
            os: "windows".to_owned(),
            arch: "x86_64".to_owned(),
            target_triple: None,
            glibc_version: None,
            available_flavors: [
                NativeRuntimeBackendKind::Cpu,
                NativeRuntimeBackendKind::Rocm,
                NativeRuntimeBackendKind::Vulkan,
            ]
            .into_iter()
            .collect(),
            gpus: vec![HostGpuProfile {
                display_name: "AMD Radeon 780M Graphics".to_owned(),
                backend_device: None,
                stable_id: None,
                vram_bytes: None,
                unified_memory: false,
                probe: None,
                cuda_sm: None,
                rocm_gfx: None,
            }],
            cuda: None,
            rocm: None,
            vulkan: None,
        };
        let hardware = serving_hardware(&survey, &profile.available_flavors);
        let properties = skippy_host_profile(&profile, &survey, &hardware);

        assert_eq!(
            properties.get("backend"),
            Some(&skippy_analytics::Value::Static("vulkan"))
        );
        assert_eq!(
            properties.get("vram_gb"),
            Some(&skippy_analytics::Value::Int(8))
        );
        assert_eq!(
            properties.get("unified_memory"),
            Some(&skippy_analytics::Value::Bool(true))
        );

        // A probe may see memory even when the survey measured none.
        profile.gpus[0].vram_bytes = Some(8 << 30);
        survey.vram_bytes = 0;
        let hardware = serving_hardware(&survey, &profile.available_flavors);
        assert_eq!(hardware.vram_gb, None);
        assert_eq!(
            skippy_host_profile(&profile, &survey, &hardware).get("vram_gb"),
            None
        );
    }

    #[test]
    fn hardware_properties_slug_the_device_and_report_whole_gib() {
        const GB: u64 = 1024 * 1024 * 1024;
        let properties = hardware_properties(
            &survey(Some("Apple M1 Pro"), 1, 36 * GB + GB / 10, true),
            &metal_only(),
        );
        let rendered = format!("{properties:?}");

        assert!(rendered.contains("apple-m1-pro"), "{rendered}");
        assert!(rendered.contains("backend_metal"), "{rendered}");
        assert_eq!(
            properties.get("vram_gb"),
            Some(&mesh_llm_analytics::Value::Int(36))
        );
        // The byte count itself never goes out, only the rounded GiB.
        assert!(
            !rendered.contains(&(36 * GB + GB / 10).to_string()),
            "exact byte count leaked: {rendered}"
        );
    }

    #[test]
    fn gpu_families_collapse_variants_and_vendor_words() {
        for (slug, family) in [
            ("apple-m4-max", "apple-m4"),
            ("apple-m5-pro", "apple-m5"),
            ("apple-m4", "apple-m4"),
            ("nvidia-gb10", "gb10"),
            ("nvidia-geforce-rtx-4090", "rtx-4090"),
            ("nvidia-geforce-rtx-4090-laptop-gpu", "rtx-4090"),
            ("nvidia-geforce-rtx-3060-ti", "rtx-3060-ti"),
            ("2-nvidia-geforce-rtx-4090", "rtx-4090"),
            (
                "nvidia-geforce-rtx-5090-nvidia-geforce-rtx-3080",
                "rtx-5090",
            ),
            ("nvidia-rtx-2000-ada-generation-laptop-gpu", "rtx-2000-ada"),
            ("intel-r-iris-r-xe-graphics", "iris-xe"),
            ("tesla-t4", "tesla-t4"),
        ] {
            assert_eq!(
                gpu_family(slug).map(|label| label.as_str().to_owned()),
                Some(family.to_owned()),
                "{slug}"
            );
        }
    }

    #[test]
    fn serving_hardware_names_the_backend_in_use() {
        let mut survey = survey(Some("NVIDIA GB10"), 1, 120 << 30, true);
        survey.gpus = vec![mesh_llm_system::hardware::GpuFacts {
            backend_device: Some("CUDA0".to_string()),
            ..Default::default()
        }];
        let hardware = serving_hardware(&survey, &metal_only());

        assert_eq!(hardware.backend, "cuda");
        assert_eq!(
            hardware.gpu_family,
            skippy_analytics::Value::from(skippy_analytics::Label::sanitize("gb10").unwrap())
        );
        assert_eq!(hardware.vram_gb, Some(120));
    }

    #[test]
    fn serving_hardware_falls_back_to_the_best_available_backend() {
        let survey = survey(None, 0, 0, false);
        assert_eq!(serving_hardware(&survey, &metal_only()).backend, "metal");
        assert_eq!(
            serving_hardware(&survey, &std::collections::BTreeSet::new()).backend,
            "cpu"
        );
        let none = serving_hardware(&survey, &metal_only());
        assert_eq!(none.gpu_family, skippy_analytics::Value::from("none"));
        assert_eq!(none.vram_gb, None);
    }

    #[test]
    fn serving_hardware_vram_leaves_out_the_ram_offload_credit() {
        // A GPU-less host's whole budget is RAM credit: no GPU memory at all.
        let mut cpu_only = survey(None, 0, 12 << 30, false);
        cpu_only.ram_offload_bytes = 12 << 30;
        assert_eq!(serving_hardware(&cpu_only, &metal_only()).vram_gb, None);

        // A discrete GPU reports its own memory, not the budget RAM extends.
        let mut discrete = survey(Some("NVIDIA GeForce RTX 4090"), 1, 40 << 30, false);
        discrete.ram_offload_bytes = 16 << 30;
        assert_eq!(serving_hardware(&discrete, &metal_only()).vram_gb, Some(24));
    }

    #[test]
    fn hardware_properties_never_carry_the_hostname() {
        let rendered = format!(
            "{:?}",
            hardware_properties(
                &survey(Some("NVIDIA GeForce RTX 4090"), 1, 24 << 30, false),
                &metal_only(),
            )
        );
        assert!(
            !rendered.contains("dans-macbook"),
            "hostname leaked: {rendered}"
        );
        assert!(rendered.contains("nvidia-geforce-rtx-4090"), "{rendered}");
    }

    #[test]
    fn hardware_properties_bucket_multi_gpu_counts() {
        let rendered = format!(
            "{:?}",
            hardware_properties(
                &survey(Some("NVIDIA GeForce RTX 4090"), 6, 144 << 30, false),
                &metal_only(),
            )
        );
        // Six GPUs land in the 5-8 bucket, not as an exact count.
        assert!(rendered.contains("5-8"), "{rendered}");
    }

    /// A GPU-less machine reports `gpu_model: none` rather than omitting the
    /// property. An absent property groups every such install under one
    /// unlabelled bucket, which is indistinguishable from a probe failure.
    #[test]
    fn hardware_properties_tolerate_a_machine_with_no_gpu() {
        let rendered = format!(
            "{:?}",
            hardware_properties(&survey(None, 0, 0, false), &metal_only())
        );
        assert!(rendered.contains("gpu_count"), "{rendered}");
        assert!(
            rendered.contains("none"),
            "no explicit no-GPU value: {rendered}"
        );
        assert!(!rendered.contains("vram_gb"), "{rendered}");
    }

    /// A GPU that exists but was not named is a probe gap, not an absence of
    /// hardware, and the two must not collapse into the same bucket.
    #[test]
    fn an_unnamed_gpu_is_distinguished_from_having_no_gpu() {
        let unnamed = format!(
            "{:?}",
            hardware_properties(&survey(None, 2, 48 << 30, false), &metal_only())
        );
        assert!(unnamed.contains("unreported"), "{unnamed}");

        let absent = format!(
            "{:?}",
            hardware_properties(&survey(None, 0, 0, false), &metal_only())
        );
        assert!(!absent.contains("unreported"), "{absent}");
    }

    /// `hydrate_gpu_facts_with_identities` backfills placeholder `"GPU N"`
    /// names with no probe behind them. Slugging one would publish `gpu-0` as
    /// though it were a real device.
    #[test]
    fn a_placeholder_gpu_name_is_not_reported_as_a_device() {
        let rendered = format!(
            "{:?}",
            hardware_properties(
                &survey_named_by(
                    Some("GPU 0"),
                    Some(mesh_llm_system::hardware::GpuNameSource::Unknown),
                    1,
                    8 << 30,
                    false,
                ),
                &metal_only(),
            )
        );
        assert!(
            !rendered.contains("gpu-0"),
            "placeholder published: {rendered}"
        );
        assert!(rendered.contains("unreported"), "{rendered}");
    }

    /// `CpuBrandString` is a CPU string retained only so older surveys still
    /// deserialize. Reporting it would file a CPU model as a GPU.
    #[test]
    fn a_cpu_brand_string_is_not_reported_as_a_gpu() {
        let rendered = format!(
            "{:?}",
            hardware_properties(
                &survey_named_by(
                    Some("Apple M1 Pro"),
                    Some(mesh_llm_system::hardware::GpuNameSource::CpuBrandString),
                    1,
                    16 << 30,
                    true,
                ),
                &metal_only(),
            )
        );
        assert!(!rendered.contains("apple-m1-pro"), "{rendered}");
        assert!(rendered.contains("unreported"), "{rendered}");
    }

    /// The counting probe can fail while the per-device facts survive, so a
    /// zero count alone is not enough to claim there is no GPU.
    #[test]
    fn per_device_facts_outvote_a_zero_gpu_count() {
        let mut survey = survey(None, 0, 24 << 30, false);
        survey.gpu_vram = vec![24 << 30];
        let rendered = format!("{:?}", hardware_properties(&survey, &metal_only()));
        assert!(rendered.contains("unreported"), "{rendered}");
    }

    /// `vram_bytes` is a budget, not a device: on a GPU-less host it carries
    /// the RAM-offload credit. Treating it as evidence would report
    /// `unreported` for every CPU-only Linux box.
    #[test]
    fn a_ram_offload_budget_is_not_evidence_of_a_gpu() {
        let rendered = format!(
            "{:?}",
            hardware_properties(&survey(None, 0, 12 << 30, false), &metal_only())
        );
        assert!(rendered.contains("none"), "{rendered}");
        assert!(!rendered.contains("unreported"), "{rendered}");
    }

    /// The flag that decides whether a node upgrades itself has to be on the
    /// event, or an auto-updating fleet cannot be told from hand-run nodes.
    #[test]
    fn serve_properties_report_whether_the_node_self_updates() {
        let updating = format!(
            "{:?}",
            serve_properties(&Cli::parse_from(["mesh-llm", "--auto-update"]))
        );
        assert!(updating.contains("auto_update"), "{updating}");
        assert!(updating.contains("post_update_restart"), "{updating}");
    }

    /// `mesh-llm-analytics` reads the self-update marker by name rather than
    /// depending on `mesh-llm-system`, which would drag the release-fetch and
    /// hardware tree into a deliberately leaf crate. This crate sees both
    /// definitions, so it is where the two are held together.
    #[test]
    fn the_self_update_marker_name_agrees_across_crates() {
        assert_eq!(
            mesh_llm_analytics::ENV_SELF_UPDATE_MARKER,
            mesh_llm_system::autoupdate::SELF_UPDATE_ATTEMPTED_ENV,
        );
        assert_eq!(
            mesh_llm_analytics::ENV_INTERNAL_HELPER,
            mesh_llm_system::autoupdate::INTERNAL_HELPER_ENV,
        );
    }

    #[test]
    fn analytics_commands_do_not_start_reporting() {
        // `analytics disable` must be inert, so the opt-out is not itself an
        // event. This asserts the guard, not the global reporter.
        let cli = Cli::parse_from(["mesh-llm", "analytics", "disable"]);
        assert!(matches!(cli.command, Some(Command::Analytics { .. })));
        init_for_cli(&cli);
    }

    #[test]
    fn malformed_analytics_invocations_do_not_start_reporting() {
        // These never produce a parsed `Cli`, so they bypass the check above
        // and land on the parse-exit path instead.
        for raw in [
            &["mesh-llm", "analytics", "--typo"][..],
            &["mesh-llm", "analytics", "--help"][..],
            &["mesh-llm", "--debug", "analytics", "bogus"][..],
        ] {
            let args: Vec<OsString> = raw.iter().map(OsString::from).collect();
            assert!(
                mesh_llm_cli::raw_args_invoke_analytics(&args),
                "{raw:?} must be recognized as an analytics invocation",
            );
            init_for_unparsed(&args, None);
        }
    }
}
