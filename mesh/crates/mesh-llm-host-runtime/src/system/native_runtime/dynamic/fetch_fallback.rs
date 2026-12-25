//! Local startup selection after an unavailable automatic runtime download.
use super::*;
use crate::system::native_runtime_install::NativeRuntimeFetchError;
use crate::system::native_runtime_requirement::cpu_cannot_run_native_runtime;

pub(super) fn resolve_after_install_error(
    err: anyhow::Error,
    cache: &NativeRuntimeCache,
    profile: &HostRuntimeProfile,
    options: &NativeRuntimeInstallOptions,
    startup: &NativeRuntimeStartupSelection,
) -> Result<Option<NativeRuntimeStartupLoadPlan>> {
    if let Some(mut plan) =
        resolve_local_after_fetch_failure(&err, cache, profile, options, startup)?
    {
        tracing::warn!(
            error = %err,
            native_runtime_id = %plan.native_runtime_id,
            "Recommended runtime download failed; using a compatible local runtime"
        );
        plan.download_error = Some(format!("{err:#}"));
        return Ok(Some(plan));
    }
    tracing::warn!(
        error = %err,
        cache_root = %cache.root().display(),
        mesh_version = %options.release_version,
        manifest_path = ?options.manifest_path,
        manifest_url = ?options.manifest_url,
        bundle_dirs = ?options.bundle_dirs,
        allow_download = options.allow_download,
        "Failed to install a compatible MeshLLM native runtime during startup; stopping before Skippy FFI load"
    );
    // The error names the missing features, and an install can't add them.
    if cpu_cannot_run_native_runtime(&err) {
        return Err(err);
    }
    Err(err.context(startup_missing_native_runtime_guidance(options)))
}

fn resolve_local_after_fetch_failure(
    error: &anyhow::Error,
    cache: &NativeRuntimeCache,
    profile: &HostRuntimeProfile,
    options: &NativeRuntimeInstallOptions,
    startup: &NativeRuntimeStartupSelection,
) -> Result<Option<NativeRuntimeStartupLoadPlan>> {
    if startup.runtime_selection != RuntimeSelection::Recommended
        || error.downcast_ref::<NativeRuntimeFetchError>().is_none()
    {
        return Ok(None);
    }
    let local = crate::system::native_runtime_install::discover_local_native_runtimes_with_filter(
        &options.bundle_dirs,
        cache,
        |runtime| startup_runtime_is_eligible(runtime, profile),
    )?;
    resolve_local_native_runtime_plan(
        &local,
        profile,
        crate::BUILD_VERSION,
        &startup.mesh_version,
        startup.skippy_abi.as_deref(),
        &startup.runtime_selection,
    )
}
