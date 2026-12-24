use super::tests::{vulkan_capable_profile, write_runtime_with_backend};
use super::*;
use crate::system::native_runtime_install::NativeRuntimeFetchError;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test]
async fn unavailable_recommended_download_uses_bundled_cpu() {
    mesh_llm_system::rerun_without_bundle_env!(unavailable_recommended_download_uses_bundled_cpu);
    let temp = tempfile::tempdir().unwrap();
    let release = skippy_native_runtime::runtime_release_version();
    let abi = crate::system::native_runtime_install::current_skippy_abi_version();
    let cpu = temp.path().join("cpu");
    write_runtime_with_backend(&cpu, Some(release), "test-cpu", |_| {});
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://{}/unavailable.tar.gz",
        listener.local_addr().unwrap()
    );
    let mut server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0; 4096];
        assert!(socket.read(&mut request).await.unwrap() > 0);
        socket
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
    });
    let mut artifact = NativeRuntimeManifest::read_from_dir(&cpu).unwrap().runtime;
    artifact.id = "test-preferred-cpu".into();
    artifact.rank = 100;
    // The installer probes the real host independently of the startup profile.
    // Use a higher-ranked CPU download so this transport fixture is portable.
    artifact.url = Some(url);
    artifact.sha256 = Some("0".repeat(64));
    let manifest = temp.path().join("catalog.json");
    std::fs::write(
        &manifest,
        serde_json::to_vec(&NativeRuntimeReleaseManifest {
            release_version: release.into(),
            skippy_abi: abi.clone(),
            artifacts: vec![artifact],
        })
        .unwrap(),
    )
    .unwrap();
    let result = resolve_startup_native_runtime_plan_with(
        || Ok(cache.clone()),
        vulkan_capable_profile,
        || NativeRuntimeInstallOptions {
            release_version: release.into(),
            skippy_abi_version: Some(abi.clone()),
            manifest_path: Some(manifest.clone()),
            bundle_dirs: vec![cpu.clone()],
            cache_dir: Some(cache.root().to_path_buf()),
            ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
        },
        crate::system::native_runtime_install::install_native_runtime,
        NativeRuntimeStartupSelection::explicit(
            release.into(),
            Some(abi.clone()),
            RuntimeSelection::Recommended,
        ),
    )
    .await;
    if let Err(error) = &result
        && error.downcast_ref::<NativeRuntimeFetchError>().is_none()
    {
        server.abort();
        panic!("expected the selected catalog download to fail with a fetch error: {error:#}");
    }
    match tokio::time::timeout(std::time::Duration::from_secs(5), &mut server).await {
        Ok(joined) => joined.unwrap(),
        Err(_) => {
            server.abort();
            panic!("catalog download never reached the fixture: {result:?}");
        }
    }
    let plan = result.unwrap().unwrap();
    assert_eq!(plan.native_runtime_id, "test-cpu");
    assert_eq!(plan.root, cpu.canonicalize().unwrap());
    assert_eq!(plan.source, NativeRuntimePlanSource::LocalDiscovery);
    let error = plan.download_error.unwrap_or_default();
    assert!(error.contains("404 Not Found"), "{error:?}");
}

#[tokio::test]
async fn unrelated_install_error_is_not_a_local_fallback() {
    mesh_llm_system::rerun_without_bundle_env!(unrelated_install_error_is_not_a_local_fallback);
    let temp = tempfile::tempdir().unwrap();
    let release = skippy_native_runtime::runtime_release_version();
    let abi = crate::system::native_runtime_install::current_skippy_abi_version();
    let cpu = temp.path().join("cpu");
    write_runtime_with_backend(&cpu, Some(release), "test-cpu", |_| {});
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let result = resolve_startup_native_runtime_plan_with(
        || Ok(cache.clone()),
        vulkan_capable_profile,
        || NativeRuntimeInstallOptions {
            bundle_dirs: vec![cpu.clone()],
            cache_dir: Some(cache.root().to_path_buf()),
            ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
        },
        |_| async { anyhow::bail!("archive verification failed") },
        NativeRuntimeStartupSelection::explicit(
            release.into(),
            Some(abi.clone()),
            RuntimeSelection::Recommended,
        ),
    )
    .await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .downcast_ref::<NativeRuntimeFetchError>()
            .is_none()
    );
}

#[tokio::test]
async fn fetch_failure_keeps_explicit_selection_and_abi_requirements() {
    mesh_llm_system::rerun_without_bundle_env!(
        fetch_failure_keeps_explicit_selection_and_abi_requirements
    );
    let temp = tempfile::tempdir().unwrap();
    let release = skippy_native_runtime::runtime_release_version();
    let abi = crate::system::native_runtime_install::current_skippy_abi_version();
    let cpu = temp.path().join("cpu");
    write_runtime_with_backend(&cpu, Some(release), "test-cpu", |_| {});
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    for (selection, required_abi) in [
        (
            RuntimeSelection::Backend {
                kind: skippy_native_runtime::NativeRuntimeBackendKind::Cuda,
                cuda_toolkit_major: Some(12),
            },
            abi,
        ),
        (RuntimeSelection::Recommended, "unavailable-abi".into()),
    ] {
        let result = resolve_startup_native_runtime_plan_with(
            || Ok(cache.clone()),
            vulkan_capable_profile,
            || NativeRuntimeInstallOptions {
                bundle_dirs: vec![cpu.clone()],
                cache_dir: Some(cache.root().to_path_buf()),
                ..crate::system::native_runtime_install::mesh_native_runtime_install_options()
            },
            |_| async {
                Err(anyhow::Error::new(NativeRuntimeFetchError(
                    "local fixture unavailable".into(),
                )))
            },
            NativeRuntimeStartupSelection::explicit(release.into(), Some(required_abi), selection),
        )
        .await;
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .downcast_ref::<NativeRuntimeFetchError>()
                .is_some()
        );
    }
}
