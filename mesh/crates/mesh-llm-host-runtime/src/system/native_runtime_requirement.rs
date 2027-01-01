//! Native serving eligibility at the host startup and local-load boundaries.

use super::native_runtime_install::NativeRuntimeResolutionError;
use crate::{RuntimeOptions, plugin};
use anyhow::{Result, bail};
use std::sync::Mutex;

// The CLI initializes native libraries before installing its output surface.
// Retain the failure until a live provider handshake confirms the fallback.
static EXTERNAL_STARTUP_FAILURE: Mutex<Option<String>> = Mutex::new(None);

#[cfg(test)]
mod tests;
#[cfg(feature = "dynamic-native-runtime")]
mod unused_gpu;

pub(crate) fn ensure_native_runtime_available() -> Result<()> {
    if !skippy_runtime::native_runtime_loaded() {
        if crate::runtime::local_synthetic::is_active() {
            bail!(
                "Local non-synthetic model loading requires a MeshLLM native runtime, which was skipped because synthetic simulation env vars are active; unset MESH_LLM_SIM_RUNTIME / MESH_LLM_SIM_HARDWARE (or load a sim:// model) and restart this node"
            );
        }
        bail!(
            "Local model and split-stage loading require a MeshLLM native runtime; run `mesh-llm runtime install` and restart this node"
        );
    }
    Ok(())
}

#[cfg(any(feature = "dynamic-native-runtime", test))]
pub(crate) fn permits_external_startup(
    options: &RuntimeOptions,
    config: &plugin::MeshConfig,
) -> bool {
    !options.client
        && !options.local_model_only
        && options.model.is_empty()
        && options.gguf.is_empty()
        && options.mmproj.is_none()
        && options.draft.is_none()
        && !options.split
        && options.native_serving_plugin.is_none()
        // A model entry served by an inference plugin needs no native runtime;
        // only entries without a provider load through Skippy. Requiring the
        // runtime for every entry would block exactly the provider-only node
        // this fallback exists for.
        && !config
            .models
            .iter()
            .any(|model| model.provider.as_deref().is_none_or(str::is_empty))
        && options.llama_flavor.is_none()
        && config.runtime.native_runtime.selection.is_none()
        && config.runtime.native_runtime.mesh_version.is_none()
        && config.runtime.native_runtime.skippy_abi.is_none()
        && !client_audits_receipts(&config.receipts)
        && config.plugins.iter().any(is_external_startup_candidate)
}

#[cfg(any(feature = "dynamic-native-runtime", test))]
fn is_external_startup_candidate(entry: &plugin::PluginConfigEntry) -> bool {
    entry.enabled.unwrap_or(true) && entry.name.as_str() != plugin::BLOBSTORE_PLUGIN_ID
}

pub(crate) async fn initialize(options: &RuntimeOptions) -> Result<()> {
    *EXTERNAL_STARTUP_FAILURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    // First, so a typo in `--config` or `MESH_LLM_CONFIG` stops before a
    // runtime download: read as the defaults, it would put the node on the
    // public relays. `--local-model-only` joins no mesh.
    if !options.local_model_only {
        mesh_llm_config::ensure_explicit_config_exists(options.config.as_deref())?;
    }
    let config = plugin::load_config(options.config.as_deref())?;
    crate::initialize_logging_foundation(&config.logging).await;
    // a client loads no model, but its receipt audits run on the runtime
    if options.client && !client_audits_receipts(&config.receipts) {
        return Ok(());
    }
    if crate::runtime::local_synthetic::skips_native_runtime_init(options, &config) {
        return Ok(());
    }
    #[cfg(feature = "dynamic-native-runtime")]
    {
        let allow_external = permits_external_startup(options, &config);
        let selection = super::native_runtime::NativeRuntimeStartupSelection::from_config(
            config.runtime.native_runtime.clone(),
            options.llama_flavor,
        )?;
        let runtime_selection = selection.runtime_selection.clone();
        let mesh_version = selection.mesh_version.clone();
        match super::native_runtime::try_load_installed_native_runtime(selection).await {
            Ok(Some(runtime)) => {
                tracing::info!(
                    native_runtime_id = %runtime.native_runtime_id,
                    libraries = ?runtime.libraries,
                    "Loaded MeshLLM native runtime"
                );
                unused_gpu::record(&runtime_selection, &mesh_version, &runtime);
            }
            Ok(None) => {}
            Err(error) if allow_external && is_unavailable_runtime_error(&error, true)? => {
                // Resolve executables now. Missing/disabled optional packages must
                // never count as providers. Capabilities are checked after the
                // real authenticated handshake, using the serving manager.
                let resolved = plugin::resolve_plugins(
                    &config,
                    plugin::PluginHostMode {
                        mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
                    },
                )?;
                if !resolved.externals.iter().any(|spec| {
                    spec.serves_models_itself()
                        && config.plugins.iter().any(|entry| {
                            entry.name == spec.name && is_external_startup_candidate(entry)
                        })
                }) {
                    return give_up_start(options, error).await;
                }
                *EXTERNAL_STARTUP_FAILURE
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some(format!("{error:#}"));
            }
            Err(error) if options.client => {
                let error = error.context(
                    "[receipts] audit or require is set, and a client's audits of its peers' turns run on the native runtime",
                );
                return give_up_start(options, error).await;
            }
            Err(error) => return give_up_start(options, error).await,
        }
    }
    Ok(())
}

/// Ends a start whose native runtime did not load. The update check of a
/// normal start comes later, so `--auto-update` looks for a release that may
/// load here first: installing one restarts the process, which then checks no
/// more. `--local-model-only` never updates.
#[cfg(feature = "dynamic-native-runtime")]
async fn give_up_start(options: &RuntimeOptions, error: anyhow::Error) -> Result<()> {
    if options.local_model_only {
        return Err(error);
    }
    let update =
        crate::runtime::startup_update_check::auto_update_with_plugin_gate(options, Some(&error))
            .await;
    let error = load_error_after_update(error, update);
    if native_runtime_cannot_load(&error) {
        let mut text = "this machine can't load its native runtime".to_string();
        if cpu_cannot_run_native_runtime(&error) {
            text += ". A newer release may support its CPU: run `mesh-llm update`, then restart the service";
        }
        if !options.client {
            text += ". `mesh-llm client` joins a mesh without one";
        }
        return Err(error.context(text));
    }
    Err(error)
}

/// The reason the start failed stays the error; a failed update is shown
/// before it.
#[cfg(feature = "dynamic-native-runtime")]
fn load_error_after_update(error: anyhow::Error, update: Result<bool>) -> anyhow::Error {
    if let Err(update) = update {
        let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::AutoUpdate {
            message: format!("⚠️  Auto-update failed: {update:#}"),
            version: None,
        });
    }
    error
}

/// Whether a `client` node audits the receipts of the peers it sends turns
/// to (`network/request_trust.rs`), and so needs the native runtime an
/// audit checks a turn with. A request's `x-mesh-trust: receipts` alone
/// asks for audits too; a client without `audit` or `require` set reports
/// such a turn as not audited instead of loading the runtime for it.
pub(crate) fn client_audits_receipts(receipts: &mesh_llm_config::ReceiptsConfig) -> bool {
    (receipts.audit || receipts.require) && !receipts.offline
}

#[cfg(feature = "dynamic-native-runtime")]
fn is_unavailable_runtime_error(error: &anyhow::Error, runtime_is_unused: bool) -> Result<bool> {
    if !is_runtime_availability_error(error) {
        return Ok(false);
    }
    // A node whose every model is provider-served never loads a native runtime,
    // so an installed or bundled one this build rejects costs it nothing. That
    // is the common state of a workstation: an older runtime is still cached
    // from a previous version, and refusing to start would block exactly the
    // provider-only node this fallback exists for. Say so rather than fail.
    if runtime_is_unused {
        return Ok(true);
    }
    // For a node that does want local models an absent catalog is recoverable;
    // installed or bundled artifacts that cannot load are operator errors.
    // Preserve those errors, including cache entries the normal recommendation
    // path would skip leniently.
    let cache = super::native_runtime_install::default_native_runtime_cache()?;
    let scan = cache.installed_lenient()?;
    let bundles = super::native_runtime_install::discover_native_runtime_bundle_dirs(&[])?;
    Ok(runtime_artifacts_absent(
        scan.runtimes.len(),
        scan.skipped.len(),
        bundles.len(),
    ))
}

/// Whether a runtime was found and verified, but this machine can't load it,
/// as when a system library it needs is missing. Installing it again doesn't
/// change that, but a later start can work.
pub fn native_runtime_cannot_load(error: &anyhow::Error) -> bool {
    use skippy_ffi::NativeRuntimeLoadError::AlreadyLoaded;
    error
        .downcast_ref()
        .is_some_and(|error| !matches!(error, AlreadyLoaded))
        || cpu_cannot_run_native_runtime(error)
}

/// Whether the reason is this machine's CPU, so that every start of this
/// release fails the same way. Not if the release catalog couldn't be
/// fetched: it may have a runtime for this CPU.
pub fn cpu_cannot_run_native_runtime(error: &anyhow::Error) -> bool {
    use skippy_ffi::NativeRuntimeLoadError::CpuFeaturesMissing;
    matches!(error.downcast_ref(), Some(CpuFeaturesMissing(_)))
        || error
            .downcast_ref::<NativeRuntimeResolutionError>()
            .is_some_and(|error| {
                // A CPU-compatible alternative may work after a driver or toolkit install.
                // Other backends can lack both that toolkit and the same CPU features.
                error.catalogs.remote_error.is_none()
                    && error
                        .candidates
                        .iter()
                        .any(|one| one.missing_cpu_features().is_some())
                    && error.candidates.iter().all(|one| {
                        one.reasons.iter().any(|reason| {
                            matches!(
                                reason,
                                skippy_native_runtime::CandidateRejection::CpuFeaturesMissing { .. }
                            )
                        })
                    })
            })
}

#[cfg(feature = "dynamic-native-runtime")]
fn is_runtime_availability_error(error: &anyhow::Error) -> bool {
    native_runtime_cannot_load(error)
        || error
            .downcast_ref::<NativeRuntimeResolutionError>()
            .is_some_and(|error| !error.enumeration_failed)
        || error
            .downcast_ref::<reqwest::Error>()
            .is_some_and(|error| error.is_request() || error.is_connect() || error.is_timeout())
}

#[cfg(feature = "dynamic-native-runtime")]
fn runtime_artifacts_absent(installed: usize, skipped: usize, bundles: usize) -> bool {
    installed == 0 && skipped == 0 && bundles == 0
}

fn require_external_inference_provider(failure: &str, endpoint_count: usize) -> Result<()> {
    if endpoint_count == 0 {
        bail!("{failure}; no enabled plugin completed a compatible inference endpoint handshake");
    }
    Ok(())
}

/// Shows the warnings about detected GPUs the loaded runtime leaves unused;
/// called once the output surface exists.
pub(crate) fn emit_unused_gpu_warnings() {
    #[cfg(feature = "dynamic-native-runtime")]
    unused_gpu::emit_recorded();
}

pub(crate) async fn confirm_external_provider(manager: &plugin::PluginManager) -> Result<()> {
    let failure = EXTERNAL_STARTUP_FAILURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    let Some(failure) = failure else {
        return Ok(());
    };
    require_external_inference_provider(&failure, manager.inference_endpoints().await?.len())?;
    let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Warning {
        message: format!(
            "Serving external plugin inference without a native runtime. Local model and split-stage loading are disabled. Native runtime: {failure}"
        ),
        context: None,
    });
    Ok(())
}
