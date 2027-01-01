#[cfg(feature = "dynamic-native-runtime")]
mod dynamic {
    mod fetch_fallback;
    use crate::runtime_events::runtime_event_engine;
    use crate::system::native_runtime_events::{native_family_fact, submit_native_family_fact};
    use crate::system::native_runtime_install::{
        NativeRuntimeInstallOptions, NativeRuntimeInstallOutcome,
    };
    use anyhow::{Context, Result, bail};
    use skippy_native_runtime::{
        CandidateRejection, HostRuntimeProfile, InstalledNativeRuntime, NativeRuntimeArtifact,
        NativeRuntimeCache, NativeRuntimeLoadPlan, NativeRuntimeManifest,
        NativeRuntimeReleaseManifest, RuntimeSelection, evaluate_native_runtime_artifact,
        has_startup_compatibility_metadata,
    };
    use skippy_runtime::RuntimeEvent;
    use std::{
        future::Future,
        path::{Path, PathBuf},
    };

    #[derive(Clone, Debug)]
    pub(crate) struct LoadedNativeRuntime {
        pub(crate) native_runtime_id: String,
        /// The release the runtime was loaded from; ids repeat across releases.
        pub(crate) release_version: String,
        pub(crate) libraries: Vec<PathBuf>,
        /// Why the runtime catalog or a runtime could not be downloaded, when a
        /// local runtime was used instead.
        pub(crate) download_error: Option<String>,
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub(crate) enum NativeRuntimePlanSource {
        CacheHit,
        LocalDiscovery,
        PostInstall,
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub(crate) struct NativeRuntimeStartupLoadPlan {
        pub(crate) cache_mesh_version: String,
        pub(crate) native_runtime_id: String,
        pub(crate) root: PathBuf,
        pub(crate) selected_library_path: PathBuf,
        pub(crate) libraries: Vec<PathBuf>,
        pub(crate) source: NativeRuntimePlanSource,
        pub(crate) download_error: Option<String>,
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub(crate) struct NativeRuntimeStartupSelection {
        release_is_explicit: bool,
        pub(crate) mesh_version: String,
        pub(crate) skippy_abi: Option<String>,
        pub(crate) runtime_selection: RuntimeSelection,
        /// From `runtime.native_runtime.download`: off, startup uses only
        /// bundled and installed runtimes and never fetches the release catalog.
        pub(crate) allow_download: bool,
    }

    impl NativeRuntimeStartupSelection {
        pub(crate) fn current() -> Self {
            Self {
                release_is_explicit: false,
                mesh_version: skippy_native_runtime::runtime_release_version().to_string(),
                skippy_abi: Some(
                    crate::system::native_runtime_install::current_skippy_abi_version(),
                ),
                runtime_selection: RuntimeSelection::Recommended,
                allow_download: true,
            }
        }

        pub(crate) fn explicit(
            mesh_version: String,
            skippy_abi: Option<String>,
            runtime_selection: RuntimeSelection,
        ) -> Self {
            Self {
                release_is_explicit: true,
                mesh_version,
                skippy_abi,
                runtime_selection,
                allow_download: true,
            }
        }

        fn with_product_release(mut self, bundle_dirs: &[PathBuf]) -> Result<Self> {
            if !self.release_is_explicit {
                let required_abi =
                    crate::system::native_runtime_install::current_skippy_abi_version();
                if let Some(release) =
                    crate::system::native_runtime_install::product_runtime_release(
                        bundle_dirs,
                        &required_abi,
                    )?
                {
                    self.mesh_version = release;
                }
            }
            Ok(self)
        }

        pub(crate) fn from_config(
            config: mesh_llm_config::NativeRuntimeConfig,
            llama_flavor: Option<mesh_llm_system::backend::BinaryFlavor>,
        ) -> Result<Self> {
            let runtime_selection = RuntimeSelection::parse(
                llama_flavor
                    .map(mesh_llm_system::backend::BinaryFlavor::suffix)
                    .or(config.selection.as_deref()),
            )?;
            let allow_download = config.download_enabled();
            Ok(match config.mesh_version {
                Some(mesh_version) => Self {
                    allow_download,
                    ..Self::explicit(mesh_version, config.skippy_abi, runtime_selection)
                },
                None => Self {
                    runtime_selection,
                    allow_download,
                    ..Self::current()
                },
            })
        }

        /// The selection `serve` would load, restricted to bundled and installed
        /// runtimes, for a read-only command (`gpus`, model sizing) that must
        /// never download one, whatever `runtime.native_runtime.download` says.
        pub(crate) fn for_read_only_command(
            config: mesh_llm_config::NativeRuntimeConfig,
            llama_flavor: Option<mesh_llm_system::backend::BinaryFlavor>,
        ) -> Result<Self> {
            Ok(Self {
                allow_download: false,
                ..Self::from_config(config, llama_flavor)?
            })
        }
    }

    pub(crate) fn load_local_native_runtime_for_embedded_serving(
        startup_selection: &NativeRuntimeStartupSelection,
    ) -> Result<Option<LoadedNativeRuntime>> {
        if skippy_runtime::native_runtime_loaded() {
            return Ok(None);
        }
        // Reserved before any discovery/load work begins. A `?` failure
        // below drops the guard unresolved, which synthesizes
        // `RuntimeResolutionFailed`/`terminal_not_delivered` through the
        // engine's own Drop mechanism -- acceptable here since the actual
        // failure reason is already captured by the returned `anyhow::Error`
        // and the tracing/audit surfaces this function's callers already use.
        let mut resolution = crate::system::native_runtime_events::NativeRuntimeResolution::begin();
        let cache = default_native_runtime_cache()?;
        let profile = host_runtime_profile();
        let bundle_dirs =
            crate::system::native_runtime_install::discover_native_runtime_bundle_dirs_for_release(
                &[],
                &startup_selection.mesh_version,
            )?;
        let startup_selection = startup_selection
            .clone()
            .with_product_release(&bundle_dirs)?;
        let local_runtimes =
            crate::system::native_runtime_install::discover_local_native_runtimes_with_filter(
                &bundle_dirs,
                &cache,
                |runtime| startup_runtime_is_eligible(runtime, &profile),
            )?;
        let Some(plan) = resolve_local_native_runtime_plan(
            &local_runtimes,
            &profile,
            crate::BUILD_VERSION,
            &startup_selection.mesh_version,
            startup_selection.skippy_abi.as_deref(),
            &startup_selection.runtime_selection,
        )?
        else {
            // No compatible plan found at all -- a real
            // `NativeLibraryUnavailable`/`RuntimeResolutionFailed`, not a
            // no-op (the earlier `native_runtime_loaded()` check above is
            // the ONLY genuine "not needed" case in this function, and it
            // returns before `resolution` is even constructed).
            resolution.unavailable(mesh_llm_runtime_event_contracts::ReasonCode::MissingArtifact);
            return Ok(None);
        };
        unsafe { skippy_runtime::load_native_runtime_libraries(&plan.libraries) }
            .map_err(anyhow::Error::from)
            .with_context(|| {
                format!(
                    "load local native runtime {} from {} for embedded serving",
                    plan.native_runtime_id,
                    plan.root.display()
                )
            })?;
        resolution.library_loaded();
        install_runtime_scoped_event_reporter();
        resolution.initialized();
        resolution.completed();
        Ok(Some(LoadedNativeRuntime {
            native_runtime_id: plan.native_runtime_id,
            release_version: plan.cache_mesh_version,
            libraries: plan.libraries,
            download_error: plan.download_error,
        }))
    }

    /// Counts startup resolution attempts so tests can prove a mode never reaches the native loader.
    #[cfg(test)]
    pub(crate) static STARTUP_RESOLUTION_ATTEMPTS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    pub(crate) async fn try_load_installed_native_runtime(
        startup_selection: NativeRuntimeStartupSelection,
    ) -> Result<Option<LoadedNativeRuntime>> {
        #[cfg(test)]
        STARTUP_RESOLUTION_ATTEMPTS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut resolution = crate::system::native_runtime_events::NativeRuntimeResolution::begin();
        let outcome = try_load_installed_native_runtime_with(
            skippy_runtime::native_runtime_loaded,
            default_native_runtime_cache,
            host_runtime_profile,
            default_install_options,
            default_install_executor,
            startup_selection,
            |libraries| {
                let result = unsafe { skippy_runtime::load_native_runtime_libraries(libraries) }
                    .map_err(anyhow::Error::from);
                if result.is_ok() {
                    install_runtime_scoped_event_reporter();
                }
                result
            },
        )
        .await;
        match &outcome {
            Ok(Some(_)) => {
                resolution.initialized();
                resolution.completed();
            }
            Ok(None) => resolution.not_needed(),
            Err(_) => {
                resolution.failed(mesh_llm_runtime_event_contracts::ReasonCode::ArtifactIoFailure)
            }
        }
        outcome
    }

    /// Installs the process-global runtime-scoped event reporter right after
    /// a native runtime library loads. A no-op on a runtime that doesn't
    /// advertise the `runtime_event_reporter` family (probed by
    /// `skippy_runtime::probe_capabilities` internally) — older or
    /// differently-composed runtimes simply keep operating without this
    /// reporter, matching the model-open feature-probe fallback contract.
    fn install_runtime_scoped_event_reporter() {
        // Task 19's `off` selector: with no engine installed there is
        // nothing for these records to reach, so the native side is not
        // asked to produce them at all. Leaving the reporter installed
        // would leave every native thread still paying for a ring push
        // whose contents nobody would ever drain, which is exactly the
        // cost this mode exists to measure the absence of.
        if mesh_llm_config::event_system_off().unwrap_or(false) {
            return;
        }
        if !skippy_runtime::install_runtime_event_reporter() {
            return;
        }
        // The reporter's callback only copies records into a ring; this is
        // what moves them into the engine. Registering it here, next to the
        // install it belongs with, is what lets `runtime_events` stay
        // unaware that skippy exists.
        crate::runtime_events::driver::install_pre_drain_ingest(ingest_native_runtime_events);
    }

    /// The installed callback (D7, `.omo/plans/event-system-fixes.md` task
    /// 10). Runs on the engine driver thread inside the pre-drain ingest
    /// pass, never on a native thread (the native callback only copies into
    /// the ring). Maps each drained record to a `RuntimeFact` (`native_family_fact`, a pure function -- no
    /// I/O, no logging, every byte it allocates becomes part of the
    /// returned fact) and submits it (`submit_native_family_fact`). Kind
    /// values 1-5 (`SKIPPY_RUNTIME_EVENT_KIND_MODEL_OPEN_*`) belong to the
    /// separate per-call model-open reporter and structurally never reach
    /// this process-global one (`events_internal.h`'s `dispatch()` seam is
    /// only called by `skippy_emit_{kv,device,diagnostic,unload}_event`/
    /// `skippy_emit_model_load_event_v2`); `native_family_fact` still
    /// returns `None` for them defensively rather than assuming that holds
    /// forever.
    fn runtime_scoped_native_event_sink(event: &RuntimeEvent) {
        let Some(fact) = native_family_fact(event) else {
            return;
        };
        let Some(engine) = runtime_event_engine() else {
            return;
        };
        submit_native_family_fact(&engine, fact);
    }

    /// Move every buffered native record into the engine.
    ///
    /// Runs on the driver task, immediately before each drain pass. All the
    /// work the callback refused to do on a native worker thread happens
    /// here: expanding the record into an owned event, mapping native
    /// identifiers to opaque contract identities under the registry lock,
    /// building the fact, reserving, and submitting.
    ///
    /// Bounded per call by the ring's own capacity, so one pass cannot be
    /// held open indefinitely by a native thread producing faster than the
    /// driver ticks.
    fn ingest_native_runtime_events() {
        let mut records = Vec::new();
        skippy_runtime::drain_runtime_events(&mut records, skippy_runtime::RECORD_RING_CAPACITY);
        for record in records {
            runtime_scoped_native_event_sink(&record.to_event());
        }
        if let Some(engine) = runtime_event_engine() {
            fold_global_native_losses(engine.health());
        }
    }

    static GLOBAL_NATIVE_LOSSES: crate::runtime_events::health::NativeLossCursor =
        crate::runtime_events::health::NativeLossCursor::new();

    /// Credit engine health with records the process-global ring dropped or
    /// refused since the previous ingest pass.
    fn fold_global_native_losses(health: &crate::runtime_events::health::EngineHealth) {
        GLOBAL_NATIVE_LOSSES.fold(
            health,
            skippy_runtime::dropped_runtime_events(),
            skippy_runtime::rejected_runtime_events(),
        );
    }

    async fn try_load_installed_native_runtime_with<
        NativeRuntimeLoadedFn,
        CacheFn,
        ProfileFn,
        InstallOptionsFn,
        InstallExecutorFn,
        InstallFuture,
        LoadLibrariesFn,
    >(
        native_runtime_loaded: NativeRuntimeLoadedFn,
        cache: CacheFn,
        profile: ProfileFn,
        install_options: InstallOptionsFn,
        install_executor: InstallExecutorFn,
        startup_selection: NativeRuntimeStartupSelection,
        load_libraries: LoadLibrariesFn,
    ) -> Result<Option<LoadedNativeRuntime>>
    where
        NativeRuntimeLoadedFn: Fn() -> bool,
        CacheFn: Fn() -> Result<NativeRuntimeCache>,
        ProfileFn: Fn() -> HostRuntimeProfile,
        InstallOptionsFn: Fn() -> NativeRuntimeInstallOptions,
        InstallExecutorFn: Fn(NativeRuntimeInstallOptions) -> InstallFuture,
        InstallFuture: Future<Output = Result<NativeRuntimeInstallOutcome>>,
        LoadLibrariesFn: Fn(&[PathBuf]) -> Result<()>,
    {
        if native_runtime_loaded() {
            return Ok(None);
        }
        let Some(plan) = resolve_startup_native_runtime_plan_with(
            cache,
            profile,
            install_options,
            install_executor,
            startup_selection,
        )
        .await?
        else {
            return Ok(None);
        };
        load_libraries(&plan.libraries).with_context(|| {
            format!(
                "load native runtime {} from {}",
                plan.native_runtime_id,
                plan.root.display()
            )
        })?;
        Ok(Some(LoadedNativeRuntime {
            native_runtime_id: plan.native_runtime_id,
            release_version: plan.cache_mesh_version,
            libraries: plan.libraries,
            download_error: plan.download_error,
        }))
    }

    async fn resolve_startup_native_runtime_plan_with<
        CacheFn,
        ProfileFn,
        InstallOptionsFn,
        InstallExecutorFn,
        InstallFuture,
    >(
        cache: CacheFn,
        profile: ProfileFn,
        install_options: InstallOptionsFn,
        install_executor: InstallExecutorFn,
        startup_selection: NativeRuntimeStartupSelection,
    ) -> Result<Option<NativeRuntimeStartupLoadPlan>>
    where
        CacheFn: Fn() -> Result<NativeRuntimeCache>,
        ProfileFn: Fn() -> HostRuntimeProfile,
        InstallOptionsFn: Fn() -> NativeRuntimeInstallOptions,
        InstallExecutorFn: Fn(NativeRuntimeInstallOptions) -> InstallFuture,
        InstallFuture: Future<Output = Result<NativeRuntimeInstallOutcome>>,
    {
        let cache = cache()?;
        let profile = profile();
        let mut options = install_options();
        options.release_version = startup_selection.mesh_version.clone();
        options.skippy_abi_version = startup_selection.skippy_abi.clone();
        options.selection = startup_selection.runtime_selection.clone();
        options.allow_download &= startup_selection.allow_download;
        if options.cache_dir.is_none() {
            options.cache_dir = Some(cache.root().to_path_buf());
        }
        let discovered_bundle_dirs =
            crate::system::native_runtime_install::discover_native_runtime_bundle_dirs_for_release(
                &options.bundle_dirs,
                &startup_selection.mesh_version,
            )?;
        let startup_selection = startup_selection.with_product_release(&discovered_bundle_dirs)?;
        options.release_version = startup_selection.mesh_version.clone();
        let discovered_bundle_dirs =
            filter_startup_bundle_dirs(discovered_bundle_dirs, &profile, &startup_selection);
        // One for another CPU stays with the installer, which names the reason
        // if it finds nothing better.
        let no_usable_bundle = !discovered_bundle_dirs
            .iter()
            .any(|path| bundle_fits_cpu(path, &profile));
        options.bundle_dirs = discovered_bundle_dirs;
        if no_usable_bundle
            && let Some(plan) = resolve_installed_native_runtime_plan(
                &cache,
                &profile,
                crate::BUILD_VERSION,
                &startup_selection.mesh_version,
                startup_selection.skippy_abi.as_deref(),
                &startup_selection.runtime_selection,
            )?
        {
            return Ok(Some(plan));
        }

        tracing::info!(
            cache_root = %cache.root().display(),
            mesh_version = %options.release_version,
            "{}",
            startup_install_message(no_usable_bundle)
        );

        let install_result = install_executor(options.clone()).await;
        match install_result {
            Ok(outcome) => {
                if !startup_runtime_is_eligible(&outcome.runtime, &profile) {
                    bail!(
                        "installed native runtime {} is not eligible for startup on {}/{}",
                        outcome.runtime.native_runtime_id,
                        profile.os,
                        profile.arch
                    );
                }
                let evaluation = skippy_native_runtime::evaluate_native_runtime_artifact(
                    &outcome.runtime.manifest.runtime,
                    &profile,
                    &startup_selection.mesh_version,
                    startup_selection.skippy_abi.as_deref(),
                    &startup_selection.runtime_selection,
                );
                if !evaluation.compatible {
                    let reasons = evaluation
                        .rejection_reasons
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("; ");
                    bail!(
                        "installed native runtime {} is not compatible with startup on {}/{}: {reasons}",
                        outcome.runtime.native_runtime_id,
                        profile.os,
                        profile.arch
                    );
                }
                let load_plan = outcome.runtime.load_plan()?;
                Ok(Some(NativeRuntimeStartupLoadPlan {
                    download_error: outcome.sources.remote_error,
                    ..startup_load_plan_from_installed(
                        outcome.runtime.release_version,
                        load_plan,
                        NativeRuntimePlanSource::PostInstall,
                    )?
                }))
            }
            Err(err) => fetch_fallback::resolve_after_install_error(
                err,
                &cache,
                &profile,
                &options,
                &startup_selection,
            ),
        }
    }

    fn startup_missing_native_runtime_guidance(options: &NativeRuntimeInstallOptions) -> String {
        let abi = options
            .skippy_abi_version
            .as_deref()
            .unwrap_or("not configured");
        let downloads = if options.allow_download {
            ""
        } else {
            " (runtime downloads at startup are off: `runtime.native_runtime.download`, `MESH_LLM_NO_RUNTIME_DOWNLOAD` or this build's default)"
        };
        format!(
            "no compatible MeshLLM native runtime is installed or installable for Skippy runtime {} / ABI {abi}{downloads}; run `mesh-llm runtime install` or inspect available runtimes with `mesh-llm runtime list --available`",
            options.release_version
        )
    }

    const fn startup_install_message(no_usable_bundle: bool) -> &'static str {
        if no_usable_bundle {
            "No compatible installed MeshLLM native runtime found; attempting one-shot startup install"
        } else {
            "Discovered native runtime bundles take precedence over installed runtimes; attempting one-shot startup install"
        }
    }

    fn resolve_installed_native_runtime_plan(
        cache: &NativeRuntimeCache,
        profile: &HostRuntimeProfile,
        build_version: &str,
        target_mesh_version: &str,
        target_skippy_abi: Option<&str>,
        selection: &RuntimeSelection,
    ) -> Result<Option<NativeRuntimeStartupLoadPlan>> {
        let scan = cache.installed_lenient()?;
        for skipped in &scan.skipped {
            tracing::warn!(
                path = %skipped.path.display(),
                reason = %skipped.reason,
                "Skipping unusable native runtime cache entry during startup"
            );
        }
        let installed = scan
            .runtimes
            .into_iter()
            .filter(|runtime| startup_runtime_is_eligible(runtime, profile))
            .collect::<Vec<_>>();
        if installed.is_empty() {
            return Ok(None);
        }
        let initial_cache_version =
            startup_native_runtime_cache_version(build_version, target_mesh_version);
        let manifest = NativeRuntimeReleaseManifest {
            release_version: initial_cache_version.to_string(),
            skippy_abi: target_skippy_abi.unwrap_or_default().to_string(),
            artifacts: installed
                .iter()
                .map(|runtime| runtime.manifest.runtime.clone())
                .collect(),
        };
        let Some(candidate) = skippy_native_runtime::select_native_runtime_from_artifacts(
            &manifest.artifacts,
            profile,
            initial_cache_version,
            target_skippy_abi,
            selection,
        ) else {
            return Ok(None);
        };
        load_plan_from_candidate(cache, &manifest, candidate.artifact)
    }

    fn resolve_local_native_runtime_plan(
        runtimes: &[InstalledNativeRuntime],
        profile: &HostRuntimeProfile,
        build_version: &str,
        target_mesh_version: &str,
        target_skippy_abi: Option<&str>,
        selection: &RuntimeSelection,
    ) -> Result<Option<NativeRuntimeStartupLoadPlan>> {
        let release = startup_native_runtime_cache_version(build_version, target_mesh_version);
        let Some(plan) =
            crate::system::native_runtime_install::startup::select_local_native_runtime_plan(
                runtimes,
                profile,
                release,
                target_skippy_abi,
                selection,
            )?
        else {
            return Ok(None);
        };
        Ok(Some(startup_load_plan_from_installed(
            plan.release_version.clone(),
            plan,
            NativeRuntimePlanSource::LocalDiscovery,
        )?))
    }

    fn startup_runtime_is_eligible(
        runtime: &InstalledNativeRuntime,
        profile: &HostRuntimeProfile,
    ) -> bool {
        startup_artifact_is_eligible(
            &runtime.manifest.runtime,
            &runtime.path,
            &runtime.native_runtime_id,
            profile,
        )
    }

    fn filter_startup_bundle_dirs(
        bundle_dirs: Vec<PathBuf>,
        profile: &HostRuntimeProfile,
        startup_selection: &NativeRuntimeStartupSelection,
    ) -> Vec<PathBuf> {
        bundle_dirs
            .into_iter()
            .filter(|path| {
                let Ok(manifest) = NativeRuntimeManifest::read_from_dir(path) else {
                    // Bundle discovery already validated this path. Keep it
                    // in the installer input if it changes between discovery
                    // and this second read so the existing error path remains
                    // visible to the caller.
                    return true;
                };
                startup_bundle_is_eligible(
                    &manifest.runtime,
                    path,
                    &manifest.runtime.id,
                    profile,
                    startup_selection,
                )
            })
            .collect()
    }

    fn bundle_fits_cpu(path: &Path, profile: &HostRuntimeProfile) -> bool {
        let Ok(manifest) = NativeRuntimeManifest::read_from_dir(path) else {
            return true;
        };
        let platform = &manifest.runtime.platform;
        platform.cpu_variant(profile.cpu_features.as_ref()).is_ok()
    }

    fn startup_bundle_is_eligible(
        artifact: &NativeRuntimeArtifact,
        path: &Path,
        native_runtime_id: &str,
        profile: &HostRuntimeProfile,
        startup_selection: &NativeRuntimeStartupSelection,
    ) -> bool {
        if !startup_artifact_is_eligible(artifact, path, native_runtime_id, profile) {
            return false;
        }
        let evaluation = evaluate_native_runtime_artifact(
            artifact,
            profile,
            &startup_selection.mesh_version,
            startup_selection.skippy_abi.as_deref(),
            &startup_selection.runtime_selection,
        );
        if evaluation
            .rejection_reasons
            .iter()
            .any(|reason| matches!(reason, CandidateRejection::GlibcVersionTooOld { .. }))
        {
            tracing::warn!(
                path = %path.display(),
                native_runtime_id,
                required_glibc = ?artifact.platform.min_glibc,
                host_glibc = ?profile.glibc_version,
                "Skipping locally installed Linux native runtime bundle requiring newer glibc"
            );
            return false;
        }
        true
    }

    fn startup_artifact_is_eligible(
        artifact: &NativeRuntimeArtifact,
        path: &Path,
        native_runtime_id: &str,
        profile: &HostRuntimeProfile,
    ) -> bool {
        if !has_startup_compatibility_metadata(artifact, profile) {
            tracing::warn!(
                path = %path.display(),
                native_runtime_id,
                "Skipping locally installed Linux native runtime without platform.min_glibc metadata; reinstall or repackage it before startup"
            );
            return false;
        }
        true
    }

    fn startup_native_runtime_cache_version<'a>(
        _build_version: &'a str,
        release_version: &'a str,
    ) -> &'a str {
        release_version
    }

    fn load_plan_from_candidate(
        cache: &NativeRuntimeCache,
        manifest: &NativeRuntimeReleaseManifest,
        artifact: NativeRuntimeArtifact,
    ) -> Result<Option<NativeRuntimeStartupLoadPlan>> {
        let cache_mesh_version = artifact
            .release_version_or(manifest.release_version.as_str())
            .to_string();
        let Some(installed) =
            cache.find_installed(&cache_mesh_version, artifact.native_runtime_id())?
        else {
            return Ok(None);
        };
        let load_plan = installed.load_plan()?;
        Ok(Some(startup_load_plan_from_installed(
            cache_mesh_version,
            load_plan,
            NativeRuntimePlanSource::CacheHit,
        )?))
    }

    fn startup_load_plan_from_installed(
        cache_mesh_version: String,
        load_plan: NativeRuntimeLoadPlan,
        source: NativeRuntimePlanSource,
    ) -> Result<NativeRuntimeStartupLoadPlan> {
        let selected_library_path = load_plan
            .libraries
            .first()
            .cloned()
            .context("native runtime load plan did not include a library path")?;
        Ok(NativeRuntimeStartupLoadPlan {
            cache_mesh_version,
            native_runtime_id: load_plan.native_runtime_id,
            root: load_plan.root,
            selected_library_path,
            libraries: load_plan.libraries,
            source,
            download_error: None,
        })
    }

    fn default_native_runtime_cache() -> Result<NativeRuntimeCache> {
        crate::system::native_runtime_install::default_native_runtime_cache()
    }

    fn host_runtime_profile() -> HostRuntimeProfile {
        crate::system::native_runtime_install::host_runtime_profile()
    }

    fn default_install_options() -> NativeRuntimeInstallOptions {
        NativeRuntimeInstallOptions {
            release_version: skippy_native_runtime::runtime_release_version().to_string(),
            skippy_abi_version: Some(
                crate::system::native_runtime_install::current_skippy_abi_version(),
            ),
            selection: RuntimeSelection::Recommended,
            ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
        }
    }

    async fn default_install_executor(
        options: NativeRuntimeInstallOptions,
    ) -> Result<NativeRuntimeInstallOutcome> {
        crate::system::native_runtime_install::install_native_runtime(options).await
    }

    #[cfg(test)]
    mod tests;

    #[cfg(test)]
    mod download_tests;

    #[cfg(test)]
    mod fetch_fallback_tests;

    #[cfg(test)]
    mod native_runtime_event_sink_tests {
        use super::*;

        #[test]
        fn install_never_panics_without_a_confirmed_native_family() {
            install_runtime_scoped_event_reporter();
        }

        #[test]
        fn global_ring_rejections_are_folded_into_engine_health_once() {
            let health = crate::runtime_events::health::EngineHealth::default();
            fold_global_native_losses(&health);
            let baseline = health.snapshot().rejected_native;

            unsafe { skippy_runtime::deliver_runtime_event_for_test(std::ptr::null()) };
            fold_global_native_losses(&health);
            fold_global_native_losses(&health);

            assert_eq!(health.snapshot().rejected_native, baseline + 1);
        }

        #[test]
        fn the_removed_native_log_note_call_is_not_reachable_from_this_file() {
            let source = include_str!("native_runtime.rs");
            let removed_call = ["write_native", "_log_note("].concat();
            assert!(
                !source.contains(removed_call.as_str()),
                "system::native_runtime must not call the D7-era log-note symbol"
            );
        }
    }
}

#[cfg(feature = "dynamic-native-runtime")]
pub(crate) use dynamic::*;

#[cfg(not(feature = "dynamic-native-runtime"))]
pub(crate) fn try_load_installed_native_runtime() -> anyhow::Result<Option<()>> {
    Ok(None)
}
