use super::*;

#[test]
fn cli_llama_flavor_selects_the_current_native_runtime_backend() {
    let selection = NativeRuntimeStartupSelection::from_config(
        mesh_llm_config::NativeRuntimeConfig::default(),
        Some(mesh_llm_system::backend::BinaryFlavor::Vulkan),
    )
    .expect("Vulkan CLI flavor should resolve");

    assert_eq!(
        selection.mesh_version,
        skippy_native_runtime::runtime_release_version()
    );
    assert_eq!(
        selection.skippy_abi.as_deref(),
        Some(crate::system::native_runtime_install::current_skippy_abi_version().as_str())
    );
    assert_eq!(
        selection.runtime_selection,
        RuntimeSelection::Backend {
            kind: skippy_native_runtime::NativeRuntimeBackendKind::Vulkan,
            cuda_toolkit_major: None,
        }
    );
}

#[test]
fn cli_llama_flavor_overrides_configured_backend_without_changing_version() {
    let selection = NativeRuntimeStartupSelection::from_config(
        mesh_llm_config::NativeRuntimeConfig {
            mesh_version: Some("0.75.0".to_string()),
            skippy_abi: Some("0.1.52".to_string()),
            selection: Some("cuda13".to_string()),
            ..Default::default()
        },
        Some(mesh_llm_system::backend::BinaryFlavor::Vulkan),
    )
    .expect("Vulkan CLI flavor should override the configured backend");

    assert_eq!(selection.mesh_version, "0.75.0");
    assert_eq!(selection.skippy_abi.as_deref(), Some("0.1.52"));
    assert_eq!(
        selection.runtime_selection,
        RuntimeSelection::Backend {
            kind: skippy_native_runtime::NativeRuntimeBackendKind::Vulkan,
            cuda_toolkit_major: None,
        }
    );
}

#[test]
fn read_only_command_selection_never_downloads_but_keeps_the_serve_selection() {
    for download in [None, Some(true), Some(false)] {
        let config = mesh_llm_config::NativeRuntimeConfig {
            mesh_version: Some("0.75.0".to_string()),
            skippy_abi: Some("0.1.52".to_string()),
            selection: Some("cuda13".to_string()),
            download,
            ..Default::default()
        };
        let serve = NativeRuntimeStartupSelection::from_config(config.clone(), None)
            .expect("configured selection should resolve");
        let read_only = NativeRuntimeStartupSelection::for_read_only_command(config, None)
            .expect("configured selection should resolve");

        assert!(!read_only.allow_download, "download = {download:?}");
        assert_eq!(read_only.mesh_version, serve.mesh_version);
        assert_eq!(read_only.skippy_abi, serve.skippy_abi);
        assert_eq!(read_only.runtime_selection, serve.runtime_selection);
    }
}

#[test]
fn configured_native_runtime_selection_is_used_without_cli_override() {
    let selection = NativeRuntimeStartupSelection::from_config(
        mesh_llm_config::NativeRuntimeConfig {
            mesh_version: Some("0.75.0".to_string()),
            skippy_abi: Some("0.1.52".to_string()),
            selection: Some("cuda13".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("configured CUDA selection should resolve");

    assert_eq!(
        selection.runtime_selection,
        RuntimeSelection::Backend {
            kind: skippy_native_runtime::NativeRuntimeBackendKind::Cuda,
            cuda_toolkit_major: Some(13),
        }
    );
}

// Ported from the duplicate PR branch (jian yang's
// jy/native-runtime-flavor-selection): end-to-end startup coverage that
// the flavor request survives the full resolver, not just
// `from_config`. Regression for the white.local scenario where
// `--llama-flavor vulkan` loaded the CUDA runtime because startup
// never consulted the flavor.
#[tokio::test]
async fn vulkan_flavor_loads_vulkan_runtime_over_higher_ranked_cuda() {
    mesh_llm_system::rerun_without_bundle_env!(
        vulkan_flavor_loads_vulkan_runtime_over_higher_ranked_cuda
    );
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let release_version = skippy_native_runtime::runtime_release_version().to_string();
    let vulkan_id = "meshllm-native-runtime-test-vulkan";
    let cuda_id = "meshllm-native-runtime-test-cuda";
    let vulkan_dir = cache.runtime_dir(&release_version, vulkan_id);
    let cuda_dir = cache.runtime_dir(&release_version, cuda_id);
    write_runtime_with_backend(&vulkan_dir, Some(&release_version), vulkan_id, |backend| {
        backend.kind = skippy_native_runtime::NativeRuntimeBackendKind::Vulkan;
    });
    write_runtime_with_backend(&cuda_dir, Some(&release_version), cuda_id, |backend| {
        backend.kind = skippy_native_runtime::NativeRuntimeBackendKind::Cuda;
        backend.cuda = Some(skippy_native_runtime::CudaRuntimeRequirements {
            toolkit_major: 12,
            min_driver: None,
            gpu_arches: Vec::new(),
        });
    });

    let startup_selection = NativeRuntimeStartupSelection::from_config(
        mesh_llm_config::NativeRuntimeConfig::default(),
        Some(mesh_llm_system::backend::BinaryFlavor::Vulkan),
    )
    .expect("Vulkan CLI flavor should resolve");

    let install_calls = Arc::new(Mutex::new(0_usize));
    let runtime = try_load_installed_native_runtime_with(
        || false,
        || Ok(cache.clone()),
        vulkan_capable_profile,
        test_install_options,
        {
            let install_calls = Arc::clone(&install_calls);
            move |_| {
                let install_calls = Arc::clone(&install_calls);
                async move {
                    *install_calls.lock().unwrap() += 1;
                    anyhow::bail!("selection must resolve from the cache")
                }
            }
        },
        startup_selection,
        |libraries| {
            let _ = libraries;
            Ok(())
        },
    )
    .await
    .unwrap()
    .expect("expected the Vulkan runtime to load");

    assert_eq!(runtime.native_runtime_id, vulkan_id);
    assert_eq!(
        runtime.libraries,
        vec![vulkan_dir.join(test_library_rel_path())]
    );
    assert_eq!(*install_calls.lock().unwrap(), 0);
}

#[test]
fn recommended_selection_still_prefers_cuda_over_vulkan() {
    // Guards the premise of the regression above: the recommended
    // ranking selects CUDA (650) over Vulkan (350), which is exactly
    // why an ignored flavor loaded CUDA on white.local. If this
    // ranking ever changes, revisit the regression's expectations.
    let profile = vulkan_capable_profile();
    let recommended = skippy_native_runtime::select_native_runtime_from_artifacts(
        &[
            candidate_with_backend("meshllm-native-runtime-test-vulkan", {
                let mut backend = NativeRuntimeBackend::cpu();
                backend.kind = skippy_native_runtime::NativeRuntimeBackendKind::Vulkan;
                backend
            }),
            candidate_with_backend("meshllm-native-runtime-test-cuda", {
                let mut backend = NativeRuntimeBackend::cpu();
                backend.kind = skippy_native_runtime::NativeRuntimeBackendKind::Cuda;
                backend.cuda = Some(skippy_native_runtime::CudaRuntimeRequirements {
                    toolkit_major: 12,
                    min_driver: None,
                    gpu_arches: Vec::new(),
                });
                backend
            }),
        ],
        &profile,
        skippy_native_runtime::runtime_release_version(),
        None,
        &RuntimeSelection::Recommended,
    )
    .expect("recommended selection");
    let vulkan = skippy_native_runtime::select_native_runtime_from_artifacts(
        &[candidate_with_backend(
            "meshllm-native-runtime-test-vulkan",
            {
                let mut backend = NativeRuntimeBackend::cpu();
                backend.kind = skippy_native_runtime::NativeRuntimeBackendKind::Vulkan;
                backend
            },
        )],
        &profile,
        skippy_native_runtime::runtime_release_version(),
        None,
        &RuntimeSelection::Backend {
            kind: skippy_native_runtime::NativeRuntimeBackendKind::Vulkan,
            cuda_toolkit_major: None,
        },
    )
    .expect("vulkan selection");

    assert_eq!(
        recommended.artifact.id, "meshllm-native-runtime-test-cuda",
        "recommended ranking must still prefer CUDA"
    );
    assert_eq!(
        vulkan.artifact.id, "meshllm-native-runtime-test-vulkan",
        "explicit backend selection must choose Vulkan"
    );
}

fn candidate_with_backend(
    id: &str,
    backend: NativeRuntimeBackend,
) -> skippy_native_runtime::NativeRuntimeArtifact {
    skippy_native_runtime::NativeRuntimeArtifact {
        id: id.to_string(),
        release_version: Some(skippy_native_runtime::runtime_release_version().to_string()),
        skippy_abi: crate::system::native_runtime_install::current_skippy_abi_version(),
        platform: NativeRuntimePlatform {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            target: None,
            min_glibc: None,
            cpu_variants: Vec::new(),
        },
        backend,
        rank: 0,
        libraries: vec![test_library_rel_path().to_string_lossy().to_string()],
        files: Default::default(),
        tools: Default::default(),
        url: None,
        sha256: None,
        signature: None,
    }
}
