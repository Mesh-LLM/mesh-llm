use super::*;
use skippy_native_runtime::{
    NativeRuntimeBackend, NativeRuntimeBackendKind, NativeRuntimeManifest, NativeRuntimePlatform,
};
use std::{
    collections::BTreeSet,
    fs,
    path::Path,
    sync::{Arc, Mutex},
};

mod backend_selection;
mod cpu_features;
mod glibc;

fn write_runtime(dir: &Path, version: &str, id: &str) {
    write_runtime_with_manifest_mesh_version(dir, Some(version), id);
}

fn write_runtime_without_mesh_version(dir: &Path, id: &str) {
    write_runtime_with_manifest_mesh_version(dir, None, id);
}

fn write_runtime_with_manifest_mesh_version(dir: &Path, version: Option<&str>, id: &str) {
    write_runtime_for_platform(
        dir,
        version,
        id,
        std::env::consts::OS,
        std::env::consts::ARCH,
        if cfg!(target_os = "linux") {
            Some("2.17")
        } else {
            None
        },
    );
}

fn write_runtime_for_platform(
    dir: &Path,
    version: Option<&str>,
    id: &str,
    os: &str,
    arch: &str,
    min_glibc: Option<&str>,
) {
    let library_rel_path = test_library_rel_path();
    fs::create_dir_all(dir.join(library_rel_path.parent().unwrap())).unwrap();
    fs::write(dir.join(&library_rel_path), b"native runtime").unwrap();
    let manifest = NativeRuntimeManifest {
        runtime: NativeRuntimeArtifact {
            id: id.to_string(),
            release_version: version.map(ToString::to_string),
            skippy_abi: "0.1.25".to_string(),
            platform: NativeRuntimePlatform {
                os: os.to_string(),
                arch: arch.to_string(),
                target: None,
                min_glibc: min_glibc.map(ToString::to_string),
                cpu_variants: Vec::new(),
            },
            backend: NativeRuntimeBackend::cpu(),
            rank: 0,
            libraries: vec![library_rel_path.to_string_lossy().to_string()],
            files: Default::default(),
            tools: Default::default(),
            url: None,
            sha256: None,
            signature: None,
        },
    };
    manifest.write_to_dir(dir).unwrap();
}

fn test_library_rel_path() -> PathBuf {
    let file = if cfg!(target_os = "windows") {
        "meshllm_ffi.dll"
    } else if cfg!(target_os = "macos") {
        "libmeshllm_ffi.dylib"
    } else {
        "libmeshllm_ffi.so"
    };
    PathBuf::from("lib").join(file)
}

fn write_product_runtime(root: &Path, release: &str) -> PathBuf {
    use sha2::{Digest, Sha256};
    let id = "meshllm-native-runtime-product-test";
    let dir = root.join("native-runtimes").join(id);
    write_runtime(&dir, release, id);
    let abi = crate::system::native_runtime_install::current_skippy_abi_version();
    let mut manifest = NativeRuntimeManifest::read_from_dir(&dir).unwrap();
    manifest.runtime.skippy_abi = abi.clone();
    manifest.write_to_dir(&dir).unwrap();
    let digest = hex::encode(Sha256::digest(fs::read(dir.join("manifest.json")).unwrap()));
    fs::write(
        root.join("product-manifest.json"),
        serde_json::to_vec(&serde_json::json!({
            "schema_version": 2, "contract": "mesh-llm-product-v2",
            "host": {"required_skippy_abi": abi},
            "runtime": {"id": id, "path": format!("native-runtimes/{id}"),
                "release_version": release, "skippy_abi": abi, "manifest_sha256": digest,
                "sha256": crate::system::native_runtime_install::product_runtime_tree_sha256(&dir).unwrap()}
        }))
        .unwrap(),
    )
    .unwrap();
    dir
}

#[tokio::test]
async fn default_startup_selects_the_verified_product_runtime_release() {
    mesh_llm_system::rerun_without_bundle_env!(
        default_startup_selects_the_verified_product_runtime_release
    );
    let temp = tempfile::tempdir().unwrap();
    let release = "99.123.456";
    assert_ne!(release, skippy_native_runtime::runtime_release_version());
    let bundle = write_product_runtime(temp.path(), release);
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let plan = resolve_startup_native_runtime_plan_with(
        || Ok(cache.clone()),
        host_runtime_profile,
        || NativeRuntimeInstallOptions {
            bundle_dirs: vec![bundle.clone()],
            allow_download: false,
            ..test_install_options()
        },
        default_install_executor,
        NativeRuntimeStartupSelection::current(),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(plan.cache_mesh_version, release);
    assert_eq!(
        plan.root.canonicalize().unwrap(),
        bundle.canonicalize().unwrap()
    );
}

#[test]
fn product_release_selection_preserves_pins_and_rejects_unverified_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let bundle = write_product_runtime(temp.path(), "99.123.456");
    let dirs = vec![bundle];
    let path = temp.path().join("product-manifest.json");
    let original: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for (pointer, value, expected) in [
        ("/schema_version", serde_json::json!(999), "generation"),
        (
            "/runtime/release_version",
            serde_json::json!("1.2.3"),
            "identity disagrees",
        ),
        ("/runtime/skippy_abi", serde_json::json!("0.0.0"), "ABI"),
        (
            "/runtime/sha256",
            serde_json::json!("0".repeat(64)),
            "tree checksum",
        ),
        ("/runtime/path", serde_json::json!("../elsewhere"), "unsafe"),
        (
            "/runtime/manifest_sha256",
            serde_json::json!("0".repeat(64)),
            "checksum",
        ),
    ] {
        let mut invalid = original.clone();
        *invalid.pointer_mut(pointer).unwrap() = value;
        fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
        let error = NativeRuntimeStartupSelection::current()
            .with_product_release(&dirs)
            .unwrap_err();
        assert!(format!("{error:#}").contains(expected), "{error:#}");
        let pinned = NativeRuntimeStartupSelection::explicit(
            "1.2.3".into(),
            None,
            RuntimeSelection::Recommended,
        )
        .with_product_release(&dirs)
        .unwrap();
        assert_eq!(pinned.mesh_version, "1.2.3");
    }
    fs::write(&path, serde_json::to_vec(&original).unwrap()).unwrap();
    let extra = dirs[0].join("unlisted-payload");
    fs::write(&extra, b"unexpected bytes").unwrap();
    let error = NativeRuntimeStartupSelection::current()
        .with_product_release(&dirs)
        .unwrap_err();
    assert!(format!("{error:#}").contains("tree checksum"));
    fs::remove_file(extra).unwrap();
    fs::remove_file(path).unwrap();
    assert_eq!(
        NativeRuntimeStartupSelection::current()
            .with_product_release(&dirs)
            .unwrap()
            .mesh_version,
        skippy_native_runtime::runtime_release_version()
    );
}

#[test]
fn conflicting_adjacent_products_do_not_choose_a_release_silently() {
    let temp = tempfile::tempdir().unwrap();
    let first = write_product_runtime(&temp.path().join("first"), "1.2.3");
    let second = write_product_runtime(&temp.path().join("second"), "2.3.4");
    let error = NativeRuntimeStartupSelection::current()
        .with_product_release(&[first, second])
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains("conflicting"));
    assert!(message.contains("first"));
    assert!(message.contains("second"));
}

fn test_install_options() -> NativeRuntimeInstallOptions {
    NativeRuntimeInstallOptions {
        release_version: "0.68.0".to_string(),
        allow_download: false,
        ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
    }
}

fn linux_host_profile(glibc_version: Option<&str>) -> HostRuntimeProfile {
    HostRuntimeProfile {
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        target_triple: None,
        glibc_version: glibc_version.map(ToString::to_string),
        cpu_features: None,
        available_flavors: BTreeSet::from([NativeRuntimeBackendKind::Cpu]),
        gpus: Vec::new(),
        cuda: None,
        rocm: None,
        vulkan: None,
    }
}

#[test]
fn sha_build_uses_release_cache_identity_for_installed_runtime_lookup() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let sha_build_version = "0.68.0+gAB131C";
    let runtime_dir = cache.runtime_dir(release_version, runtime_id);
    write_runtime(&runtime_dir, release_version, runtime_id);

    let plan = resolve_installed_native_runtime_plan(
        &cache,
        &HostRuntimeProfile::current_without_gpu_probe(),
        sha_build_version,
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap()
    .expect("expected cached runtime plan");

    assert_eq!(plan.cache_mesh_version, release_version);
    assert_eq!(plan.native_runtime_id, runtime_id);
    assert_eq!(plan.source, NativeRuntimePlanSource::CacheHit);
    assert_eq!(
        plan.selected_library_path,
        runtime_dir.join(test_library_rel_path())
    );
    assert_eq!(
        plan.libraries,
        vec![runtime_dir.join(test_library_rel_path())]
    );
}

#[test]
fn stale_pre_checksum_cache_entry_does_not_block_startup_plan() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.75.0";
    let runtime_dir = cache.runtime_dir(release_version, runtime_id);
    write_runtime(&runtime_dir, release_version, runtime_id);

    // Simulate a cache entry written by a pre-0.75 loader: the
    // manifest has no per-file checksums (issue #1162).
    let legacy_dir = cache.runtime_dir("0.74.0", runtime_id);
    let library_rel_path = test_library_rel_path();
    fs::create_dir_all(legacy_dir.join(library_rel_path.parent().unwrap())).unwrap();
    fs::write(legacy_dir.join(&library_rel_path), b"legacy runtime").unwrap();
    fs::write(
        legacy_dir.join("manifest.json"),
        format!(
            r#"{{
  "runtime": {{
    "id": "{runtime_id}",
    "mesh_version": "0.74.0",
    "skippy_abi": "0.1.25",
    "platform": {{"os": "{os}", "arch": "{arch}"}},
    "backend": {{"kind": "cpu"}},
    "libraries": ["{library}"]
  }}
}}"#,
            os = std::env::consts::OS,
            arch = std::env::consts::ARCH,
            library = library_rel_path.to_string_lossy().replace('\\', "/"),
        ),
    )
    .unwrap();

    let plan = resolve_installed_native_runtime_plan(
        &cache,
        &HostRuntimeProfile::current_without_gpu_probe(),
        release_version,
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap()
    .expect("a stale pre-checksum cache entry must not block the valid runtime");

    assert_eq!(plan.cache_mesh_version, release_version);
    assert_eq!(plan.native_runtime_id, runtime_id);
    assert_eq!(plan.source, NativeRuntimePlanSource::CacheHit);
}

#[test]
fn explicit_runtime_version_can_select_other_mesh_version() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let artifact_mesh_version = "0.69.0";
    let runtime_dir = cache.runtime_dir(artifact_mesh_version, runtime_id);
    write_runtime(&runtime_dir, artifact_mesh_version, runtime_id);

    let plan = resolve_installed_native_runtime_plan(
        &cache,
        &HostRuntimeProfile::current_without_gpu_probe(),
        "0.68.0+gAB131C.dirty",
        artifact_mesh_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap()
    .expect("expected cached runtime plan");

    assert_eq!(plan.cache_mesh_version, artifact_mesh_version);
    assert_eq!(plan.root, runtime_dir);
    assert_eq!(plan.source, NativeRuntimePlanSource::CacheHit);
}

#[test]
fn default_startup_plan_rejects_other_mesh_version() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let artifact_mesh_version = "0.69.0";
    let runtime_dir = cache.runtime_dir(artifact_mesh_version, runtime_id);
    write_runtime(&runtime_dir, artifact_mesh_version, runtime_id);

    let plan = resolve_installed_native_runtime_plan(
        &cache,
        &HostRuntimeProfile::current_without_gpu_probe(),
        "0.68.0+gAB131C.dirty",
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap();

    assert!(plan.is_none());
}

#[test]
fn startup_plan_rejects_installed_runtime_without_mesh_version() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let runtime_dir = cache.runtime_dir("unknown", runtime_id);
    write_runtime_without_mesh_version(&runtime_dir, runtime_id);

    let plan = resolve_installed_native_runtime_plan(
        &cache,
        &HostRuntimeProfile::current_without_gpu_probe(),
        "0.68.0+gAB131C.dirty",
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap();

    assert!(plan.is_none());
}

#[test]
fn startup_plan_can_represent_post_install_source_without_loading() {
    let temp = tempfile::tempdir().unwrap();
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let runtime_dir = temp.path().join(runtime_id);
    write_runtime(&runtime_dir, release_version, runtime_id);
    let load_plan = NativeRuntimeLoadPlan {
        release_version: release_version.to_string(),
        native_runtime_id: runtime_id.to_string(),
        root: runtime_dir.clone(),
        libraries: vec![runtime_dir.join(test_library_rel_path())],
    };

    let plan = startup_load_plan_from_installed(
        release_version.to_string(),
        load_plan,
        NativeRuntimePlanSource::PostInstall,
    )
    .unwrap();

    assert_eq!(plan.cache_mesh_version, release_version);
    assert_eq!(plan.root, runtime_dir);
    assert_eq!(plan.source, NativeRuntimePlanSource::PostInstall);
}

#[test]
fn local_discovery_prefers_bundle_over_identical_cached_runtime() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    write_runtime(
        &cache.runtime_dir(release_version, runtime_id),
        release_version,
        runtime_id,
    );
    let bundled_runtime_dir = temp
        .path()
        .join("product")
        .join("native-runtimes")
        .join(runtime_id);
    write_runtime(&bundled_runtime_dir, release_version, runtime_id);

    let local_runtimes = crate::system::native_runtime_install::discover_local_native_runtimes(
        std::slice::from_ref(&bundled_runtime_dir),
        &cache,
    )
    .unwrap();
    let plan = resolve_local_native_runtime_plan(
        &local_runtimes,
        &HostRuntimeProfile::current_without_gpu_probe(),
        release_version,
        release_version,
        Some("0.1.25"),
        &RuntimeSelection::Recommended,
    )
    .unwrap()
    .expect("expected bundled runtime plan");

    assert_eq!(plan.native_runtime_id, runtime_id);
    assert_eq!(plan.source, NativeRuntimePlanSource::LocalDiscovery);
    assert_eq!(plan.root, bundled_runtime_dir.canonicalize().unwrap());
}

#[test]
fn disappeared_cache_entry_is_treated_as_cache_miss() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let manifest = NativeRuntimeReleaseManifest {
        release_version: release_version.to_string(),
        skippy_abi: "0.1.25".to_string(),
        artifacts: Vec::new(),
    };
    let artifact = NativeRuntimeArtifact {
        id: runtime_id.to_string(),
        release_version: Some(release_version.to_string()),
        skippy_abi: "0.1.25".to_string(),
        platform: NativeRuntimePlatform {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            target: None,
            min_glibc: None,
            cpu_variants: Vec::new(),
        },
        backend: NativeRuntimeBackend::cpu(),
        rank: 0,
        libraries: vec![test_library_rel_path().to_string_lossy().to_string()],
        files: Default::default(),
        tools: Default::default(),
        url: None,
        sha256: None,
        signature: None,
    };

    let plan = load_plan_from_candidate(&cache, &manifest, artifact).unwrap();

    assert!(plan.is_none());
}

#[tokio::test]
async fn cache_hit_skips_install_and_loads_cached_runtime_once() {
    mesh_llm_system::rerun_without_bundle_env!(
        cache_hit_skips_install_and_loads_cached_runtime_once
    );
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let runtime_dir = cache.runtime_dir(release_version, runtime_id);
    write_runtime(&runtime_dir, release_version, runtime_id);

    let install_calls = Arc::new(Mutex::new(0_usize));
    let load_calls = Arc::new(Mutex::new(Vec::<Vec<PathBuf>>::new()));

    let runtime = try_load_installed_native_runtime_with(
        || false,
        || Ok(cache.clone()),
        HostRuntimeProfile::current_without_gpu_probe,
        test_install_options,
        {
            let install_calls = Arc::clone(&install_calls);
            move |_| {
                let install_calls = Arc::clone(&install_calls);
                async move {
                    *install_calls.lock().unwrap() += 1;
                    anyhow::bail!("install should not run on cache hit")
                }
            }
        },
        NativeRuntimeStartupSelection::explicit(
            release_version.to_string(),
            Some("0.1.25".to_string()),
            RuntimeSelection::Recommended,
        ),
        {
            let load_calls = Arc::clone(&load_calls);
            move |libraries| {
                load_calls.lock().unwrap().push(libraries.to_vec());
                Ok(())
            }
        },
    )
    .await
    .unwrap()
    .expect("expected cached runtime to load");

    assert_eq!(*install_calls.lock().unwrap(), 0);
    assert_eq!(runtime.native_runtime_id, runtime_id);
    assert_eq!(
        runtime.libraries,
        vec![runtime_dir.join(test_library_rel_path())]
    );
    assert_eq!(load_calls.lock().unwrap().as_slice(), &[runtime.libraries]);
}

#[tokio::test]
async fn bundled_runtime_precedes_identical_cache_entry_at_startup() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let release_version = "0.68.0";
    let cached_runtime_dir = cache.runtime_dir(release_version, runtime_id);
    write_runtime(&cached_runtime_dir, release_version, runtime_id);
    let product_root = temp.path().join("mesh-bundle");
    let bundled_runtime_dir = product_root.join("native-runtimes").join(runtime_id);
    write_runtime(&bundled_runtime_dir, release_version, runtime_id);

    let install_calls = Arc::new(Mutex::new(0_usize));
    let load_calls = Arc::new(Mutex::new(Vec::<Vec<PathBuf>>::new()));
    let options_product_root = product_root.clone();
    let options_cache_root = cache.root().to_path_buf();

    let runtime = try_load_installed_native_runtime_with(
        || false,
        || Ok(cache.clone()),
        HostRuntimeProfile::current_without_gpu_probe,
        move || NativeRuntimeInstallOptions {
            release_version: release_version.to_string(),
            skippy_abi_version: Some("0.1.25".to_string()),
            bundle_dirs: vec![options_product_root.clone()],
            cache_dir: Some(options_cache_root.clone()),
            allow_download: false,
            ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
        },
        {
            let install_calls = Arc::clone(&install_calls);
            move |options| {
                let install_calls = Arc::clone(&install_calls);
                async move {
                    *install_calls.lock().unwrap() += 1;
                    crate::system::native_runtime_install::install_native_runtime(options).await
                }
            }
        },
        NativeRuntimeStartupSelection::explicit(
            release_version.to_string(),
            Some("0.1.25".to_string()),
            RuntimeSelection::Recommended,
        ),
        {
            let load_calls = Arc::clone(&load_calls);
            move |libraries| {
                load_calls.lock().unwrap().push(libraries.to_vec());
                Ok(())
            }
        },
    )
    .await
    .unwrap()
    .expect("expected bundled runtime to load");

    assert_eq!(*install_calls.lock().unwrap(), 1);
    assert_eq!(runtime.native_runtime_id, runtime_id);
    assert_eq!(
        runtime.libraries,
        vec![
            bundled_runtime_dir
                .canonicalize()
                .unwrap()
                .join(test_library_rel_path())
        ]
    );
    assert_eq!(load_calls.lock().unwrap().as_slice(), &[runtime.libraries]);
}

#[tokio::test]
async fn cache_miss_installs_once_and_loads_post_install_runtime() {
    mesh_llm_system::rerun_without_bundle_env!(
        cache_miss_installs_once_and_loads_post_install_runtime
    );
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let bundle_dir = temp.path().join("bundle");
    let runtime_id = "meshllm-native-runtime-test-cpu";
    let manifest_mesh_version = "0.68.0";
    write_runtime(&bundle_dir, manifest_mesh_version, runtime_id);

    let install_calls = Arc::new(Mutex::new(Vec::<NativeRuntimeInstallOptions>::new()));
    let load_calls = Arc::new(Mutex::new(Vec::<Vec<PathBuf>>::new()));

    let runtime = try_load_installed_native_runtime_with(
        || false,
        || Ok(cache.clone()),
        HostRuntimeProfile::current_without_gpu_probe,
        test_install_options,
        {
            let install_calls = Arc::clone(&install_calls);
            let bundle_dir = bundle_dir.clone();
            let cache = cache.clone();
            move |mut options| {
                let install_calls = Arc::clone(&install_calls);
                let bundle_dir = bundle_dir.clone();
                let cache = cache.clone();
                async move {
                    install_calls.lock().unwrap().push(options.clone());
                    let source = options.bundle_dirs.pop().unwrap_or(bundle_dir.clone());
                    let runtime = cache.install_from_dir(&source)?;
                    Ok(NativeRuntimeInstallOutcome {
                        status: crate::system::native_runtime_install::NativeRuntimeInstallStatus::Installed,
                        runtime,
                        resolution: skippy_native_runtime::NativeRuntimeResolution {
                            source: skippy_native_runtime::NativeRuntimeSource::Bundle {
                                path: source,
                            },
                            selected: NativeRuntimeManifest::read_from_dir(&bundle_dir)?
                                .runtime,
                            evaluated: Vec::new(),
                        },
                        sources: crate::system::native_runtime_install::NativeRuntimeCatalogSources {
                            remote_error: Some("404 Not Found".to_string()),
                            ..Default::default()
                        },
                    })
                }
            }
        },
        NativeRuntimeStartupSelection::explicit(
            "0.68.0".to_string(),
            Some("0.1.25".to_string()),
            RuntimeSelection::Recommended,
        ),
        {
            let load_calls = Arc::clone(&load_calls);
            move |libraries| {
                load_calls.lock().unwrap().push(libraries.to_vec());
                Ok(())
            }
        },
    )
    .await
    .unwrap()
    .expect("expected installed runtime to load");

    let recorded_options = install_calls.lock().unwrap();
    assert_eq!(recorded_options.len(), 1);
    assert_eq!(recorded_options[0].release_version, "0.68.0");
    assert_eq!(
        recorded_options[0].skippy_abi_version.as_deref(),
        Some("0.1.25")
    );
    assert_eq!(recorded_options[0].cache_dir.as_deref(), Some(cache.root()));
    assert_eq!(runtime.native_runtime_id, runtime_id);
    assert_eq!(runtime.download_error.as_deref(), Some("404 Not Found"));
    assert_eq!(
        runtime.libraries,
        vec![
            cache
                .runtime_dir(manifest_mesh_version, runtime_id)
                .join(test_library_rel_path())
        ]
    );
    assert_eq!(load_calls.lock().unwrap().as_slice(), &[runtime.libraries]);
}

#[tokio::test]
async fn cache_miss_install_failure_stops_startup_before_ffi_load() {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let install_calls = Arc::new(Mutex::new(Vec::<NativeRuntimeInstallOptions>::new()));
    let load_calls = Arc::new(Mutex::new(0_usize));

    let error = try_load_installed_native_runtime_with(
        || false,
        || Ok(cache.clone()),
        HostRuntimeProfile::current_without_gpu_probe,
        test_install_options,
        {
            let install_calls = Arc::clone(&install_calls);
            move |options| {
                let install_calls = Arc::clone(&install_calls);
                async move {
                    install_calls.lock().unwrap().push(options);
                    anyhow::bail!(
                        "no compatible native runtime found for Skippy ABI 0.1.25 on test/test"
                    )
                }
            }
        },
        NativeRuntimeStartupSelection::explicit(
            "0.68.0".to_string(),
            Some("0.1.25".to_string()),
            RuntimeSelection::Recommended,
        ),
        {
            let load_calls = Arc::clone(&load_calls);
            move |_| {
                *load_calls.lock().unwrap() += 1;
                Ok(())
            }
        },
    )
    .await
    .expect_err("missing native runtime should stop startup");

    let message = error.to_string();
    assert!(message.contains("no compatible MeshLLM native runtime"));
    assert!(message.contains("for Skippy runtime 0.68.0 / ABI 0.1.25"));
    assert!(message.contains("mesh-llm runtime install"));
    assert!(message.contains("mesh-llm runtime list --available"));
    assert_eq!(install_calls.lock().unwrap().len(), 1);
    assert_eq!(*load_calls.lock().unwrap(), 0);
}

#[test]
fn startup_install_message_distinguishes_empty_and_nonempty_discovery() {
    assert_eq!(
        startup_install_message(true),
        "No compatible installed MeshLLM native runtime found; attempting one-shot startup install"
    );
    assert_eq!(
        startup_install_message(false),
        "Discovered native runtime bundles take precedence over installed runtimes; attempting one-shot startup install"
    );
}

pub(super) fn vulkan_capable_profile() -> HostRuntimeProfile {
    let mut profile = HostRuntimeProfile::current_without_gpu_probe();
    profile
        .available_flavors
        .insert(skippy_native_runtime::NativeRuntimeBackendKind::Cuda);
    profile
        .available_flavors
        .insert(skippy_native_runtime::NativeRuntimeBackendKind::Vulkan);
    profile.cuda = Some(skippy_native_runtime::HostCudaProfile {
        toolkit_majors: std::collections::BTreeSet::from([12]),
        driver_max_major: Some(12),
        driver_version: None,
        gpu_arches: std::collections::BTreeSet::from(["sm_90".to_string()]),
    });
    profile.vulkan = Some(skippy_native_runtime::HostVulkanProfile::default());
    profile
}

pub(super) fn write_runtime_with_backend(
    dir: &Path,
    version: Option<&str>,
    id: &str,
    edit: impl FnOnce(&mut NativeRuntimeBackend),
) {
    let library_rel_path = test_library_rel_path();
    fs::create_dir_all(dir.join(library_rel_path.parent().unwrap())).unwrap();
    fs::write(dir.join(&library_rel_path), b"native runtime").unwrap();
    let mut backend = NativeRuntimeBackend::cpu();
    edit(&mut backend);
    let manifest = NativeRuntimeManifest {
        runtime: NativeRuntimeArtifact {
            id: id.to_string(),
            release_version: version.map(ToString::to_string),
            // Match the ABI the flavor-derived startup selection
            // requests so the fixture is loadable in this build.
            skippy_abi: crate::system::native_runtime_install::current_skippy_abi_version(),
            platform: NativeRuntimePlatform {
                os: std::env::consts::OS.to_string(),
                arch: std::env::consts::ARCH.to_string(),
                target: None,
                min_glibc: if cfg!(target_os = "linux") {
                    Some("2.17".to_string())
                } else {
                    None
                },
                cpu_variants: Vec::new(),
            },
            backend,
            rank: 0,
            libraries: vec![library_rel_path.to_string_lossy().to_string()],
            files: Default::default(),
            tools: Default::default(),
            url: None,
            sha256: None,
            signature: None,
        },
    };
    manifest.write_to_dir(dir).unwrap();
}
