use super::*;

#[test]
fn startup_cache_skips_linux_runtime_without_glibc_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    write_runtime_for_platform(
        &cache.runtime_dir(release_version, runtime_id),
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        None,
    );

    let plan = resolve_installed_native_runtime_plan(
        &cache,
        &linux_host_profile(Some("2.39")),
        release_version,
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap();

    assert!(plan.is_none());
}

#[test]
fn startup_bundle_skips_linux_runtime_without_glibc_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let bundled_runtime_dir = temp.path().join("native-runtimes").join(runtime_id);
    write_runtime_for_platform(
        &bundled_runtime_dir,
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        None,
    );
    let local_runtimes = crate::system::native_runtime_install::discover_local_native_runtimes(
        std::slice::from_ref(&bundled_runtime_dir),
        &NativeRuntimeCache::new(temp.path().join("cache")),
    )
    .unwrap();

    let plan = resolve_local_native_runtime_plan(
        &local_runtimes,
        &linux_host_profile(Some("2.39")),
        release_version,
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap();

    assert!(plan.is_none());
}

#[test]
fn startup_local_discovery_keeps_cached_fallback_after_legacy_bundle() {
    mesh_llm_system::rerun_without_bundle_env!(
        startup_local_discovery_keeps_cached_fallback_after_legacy_bundle
    );
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let cached_runtime_dir = cache.runtime_dir(release_version, runtime_id);
    write_runtime_for_platform(
        &cached_runtime_dir,
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        Some("2.38"),
    );
    let product_root = temp.path().join("mesh-bundle");
    let bundled_runtime_dir = product_root.join("native-runtimes").join(runtime_id);
    write_runtime_for_platform(
        &bundled_runtime_dir,
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        None,
    );
    let profile = linux_host_profile(Some("2.39"));
    let local_runtimes =
        crate::system::native_runtime_install::discover_local_native_runtimes_with_filter(
            std::slice::from_ref(&product_root),
            &cache,
            |runtime| startup_runtime_is_eligible(runtime, &profile),
        )
        .unwrap();

    assert_eq!(local_runtimes.len(), 1);
    assert_eq!(local_runtimes[0].path, cached_runtime_dir);
    let plan = resolve_local_native_runtime_plan(
        &local_runtimes,
        &profile,
        release_version,
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap()
    .expect("expected compatible cached fallback");

    assert_eq!(plan.root, cached_runtime_dir);
}

#[tokio::test]
async fn startup_bundle_with_newer_glibc_does_not_block_compatible_cache() {
    mesh_llm_system::rerun_without_bundle_env!(
        startup_bundle_with_newer_glibc_does_not_block_compatible_cache
    );
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let cached_runtime_dir = cache.runtime_dir(release_version, runtime_id);
    write_runtime_for_platform(
        &cached_runtime_dir,
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        Some("2.35"),
    );
    let product_root = temp.path().join("mesh-bundle");
    let bundled_runtime_dir = product_root.join("native-runtimes").join(runtime_id);
    write_runtime_for_platform(
        &bundled_runtime_dir,
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        Some("2.38"),
    );
    let install_calls = Arc::new(Mutex::new(0_usize));
    let options_product_root = product_root.clone();
    let options_cache_root = cache.root().to_path_buf();
    let install_calls_for_executor = Arc::clone(&install_calls);

    let plan = resolve_startup_native_runtime_plan_with(
        || Ok(cache.clone()),
        || linux_host_profile(Some("2.35")),
        move || NativeRuntimeInstallOptions {
            release_version: release_version.to_string(),
            skippy_abi_version: Some("0.1.25".to_string()),
            bundle_dirs: vec![options_product_root.clone()],
            cache_dir: Some(options_cache_root.clone()),
            allow_download: false,
            ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
        },
        move |_| {
            let install_calls = Arc::clone(&install_calls_for_executor);
            async move {
                *install_calls.lock().unwrap() += 1;
                anyhow::bail!("an incompatible bundle must not block the cache hit")
            }
        },
        NativeRuntimeStartupSelection::explicit(
            release_version.to_string(),
            Some("0.1.25".to_string()),
            RuntimeSelection::Recommended,
        ),
    )
    .await
    .unwrap()
    .expect("expected compatible cached runtime plan");

    assert_eq!(plan.source, NativeRuntimePlanSource::CacheHit);
    assert_eq!(plan.root, cached_runtime_dir);
    assert_eq!(*install_calls.lock().unwrap(), 0);
}

#[tokio::test]
async fn startup_does_not_pass_legacy_linux_bundle_to_installer() {
    mesh_llm_system::rerun_without_bundle_env!(
        startup_does_not_pass_legacy_linux_bundle_to_installer
    );
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let product_root = temp.path().join("mesh-bundle");
    let bundled_runtime_dir = product_root.join("native-runtimes").join(runtime_id);
    write_runtime_for_platform(
        &bundled_runtime_dir,
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        None,
    );
    let install_calls = Arc::new(Mutex::new(Vec::<NativeRuntimeInstallOptions>::new()));
    let install_options_root = product_root.clone();
    let install_options_cache = cache.root().to_path_buf();
    let install_calls_for_executor = Arc::clone(&install_calls);

    let result = resolve_startup_native_runtime_plan_with(
        || Ok(cache.clone()),
        || linux_host_profile(Some("2.39")),
        move || NativeRuntimeInstallOptions {
            release_version: release_version.to_string(),
            skippy_abi_version: Some("0.1.25".to_string()),
            bundle_dirs: vec![install_options_root.clone()],
            cache_dir: Some(install_options_cache.clone()),
            allow_download: false,
            ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
        },
        move |options| {
            let install_calls = Arc::clone(&install_calls_for_executor);
            async move {
                install_calls.lock().unwrap().push(options);
                anyhow::bail!("stop after observing startup install options")
            }
        },
        NativeRuntimeStartupSelection::explicit(
            release_version.to_string(),
            Some("0.1.25".to_string()),
            RuntimeSelection::Recommended,
        ),
    )
    .await;

    assert!(result.is_err());
    let recorded_options = install_calls.lock().unwrap();
    assert_eq!(recorded_options.len(), 1);
    assert!(recorded_options[0].bundle_dirs.is_empty());
}

#[tokio::test]
async fn startup_rejects_legacy_linux_runtime_after_install_before_ffi_load() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let legacy_runtime_dir = temp.path().join("legacy-runtime");
    write_runtime_for_platform(
        &legacy_runtime_dir,
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        None,
    );
    let install_calls = Arc::new(Mutex::new(0_usize));
    let load_calls = Arc::new(Mutex::new(0_usize));
    let legacy_runtime_dir_for_executor = legacy_runtime_dir.clone();
    let cache_for_executor = cache.clone();
    let install_calls_for_executor = Arc::clone(&install_calls);

    let result = try_load_installed_native_runtime_with(
        || false,
        || Ok(cache.clone()),
        || linux_host_profile(Some("2.39")),
        || NativeRuntimeInstallOptions {
            release_version: release_version.to_string(),
            skippy_abi_version: Some("0.1.25".to_string()),
            allow_download: true,
            ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
        },
        move |_options| {
            let install_calls = Arc::clone(&install_calls_for_executor);
            let cache = cache_for_executor.clone();
            let legacy_runtime_dir = legacy_runtime_dir_for_executor.clone();
            async move {
                *install_calls.lock().unwrap() += 1;
                let runtime = cache.install_from_dir(&legacy_runtime_dir)?;
                Ok(NativeRuntimeInstallOutcome {
                    status:
                        crate::system::native_runtime_install::NativeRuntimeInstallStatus::Installed,
                    resolution: skippy_native_runtime::NativeRuntimeResolution {
                        source: skippy_native_runtime::NativeRuntimeSource::Download {
                            url: "https://example.invalid/legacy-runtime.tar.gz".to_string(),
                        },
                        selected: runtime.manifest.runtime.clone(),
                        evaluated: Vec::new(),
                    },
                    runtime,
                    sources: Default::default(),
                })
            }
        },
        NativeRuntimeStartupSelection::explicit(
            release_version.to_string(),
            Some("0.1.25".to_string()),
            RuntimeSelection::Recommended,
        ),
        {
            let load_calls = Arc::clone(&load_calls);
            move |_libraries| {
                *load_calls.lock().unwrap() += 1;
                Ok(())
            }
        },
    )
    .await;

    let error = result.unwrap_err();
    assert!(error.to_string().contains("not eligible for startup"));
    assert_eq!(*install_calls.lock().unwrap(), 1);
    assert_eq!(*load_calls.lock().unwrap(), 0);
}

#[tokio::test]
async fn startup_rejects_post_install_runtime_with_newer_glibc_before_ffi_load() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let runtime_dir = temp.path().join("newer-glibc-runtime");
    write_runtime_for_platform(
        &runtime_dir,
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        Some("2.38"),
    );
    let load_calls = Arc::new(Mutex::new(0_usize));
    let cache_for_executor = cache.clone();
    let runtime_dir_for_executor = runtime_dir.clone();

    let result = try_load_installed_native_runtime_with(
        || false,
        || Ok(cache.clone()),
        || linux_host_profile(Some("2.35")),
        || NativeRuntimeInstallOptions {
            release_version: release_version.to_string(),
            skippy_abi_version: Some("0.1.25".to_string()),
            allow_download: true,
            ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
        },
        move |_options| {
            let cache = cache_for_executor.clone();
            let runtime_dir = runtime_dir_for_executor.clone();
            async move {
                let runtime = cache.install_from_dir(&runtime_dir)?;
                Ok(NativeRuntimeInstallOutcome {
                    status:
                        crate::system::native_runtime_install::NativeRuntimeInstallStatus::Installed,
                    resolution: skippy_native_runtime::NativeRuntimeResolution {
                        source: skippy_native_runtime::NativeRuntimeSource::Download {
                            url: "https://example.invalid/newer-glibc-runtime.tar.gz".to_string(),
                        },
                        selected: runtime.manifest.runtime.clone(),
                        evaluated: Vec::new(),
                    },
                    runtime,
                    sources: Default::default(),
                })
            }
        },
        NativeRuntimeStartupSelection::explicit(
            release_version.to_string(),
            Some("0.1.25".to_string()),
            RuntimeSelection::Recommended,
        ),
        {
            let load_calls = Arc::clone(&load_calls);
            move |_libraries| {
                *load_calls.lock().unwrap() += 1;
                Ok(())
            }
        },
    )
    .await;

    let error = result.unwrap_err();
    assert!(error.to_string().contains("glibc too old"), "{error:#}");
    assert_eq!(*load_calls.lock().unwrap(), 0);
}

#[test]
fn startup_cache_accepts_linux_runtime_with_glibc_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    write_runtime_for_platform(
        &cache.runtime_dir(release_version, runtime_id),
        Some(release_version),
        runtime_id,
        "linux",
        "x86_64",
        Some("2.38"),
    );

    let plan = resolve_installed_native_runtime_plan(
        &cache,
        &linux_host_profile(Some("2.39")),
        release_version,
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap();

    assert!(plan.is_some());
}
