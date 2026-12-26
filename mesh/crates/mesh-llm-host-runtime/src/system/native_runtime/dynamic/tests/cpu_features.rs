use super::*;
use crate::system::native_runtime_install::{NativeRuntimeResolutionError, RejectedCandidate};
use crate::system::native_runtime_requirement::cpu_cannot_run_native_runtime;
use skippy_native_runtime::CpuVariant;

const RELEASE: &str = "0.68.0";
const BUNDLED: &str = "meshllm-native-runtime-bundled";
const CACHED: &str = "meshllm-native-runtime-cached";
const NORMAL: &[&str] = &["avx", "avx2", "bmi2", "f16c", "fma", "sse4.2"];
const SANDY_BRIDGE: &[&str] = &["avx", "sse4.2"];
const NO_AVX: &[&str] = &["sse4.2"];
const BUILDS: &[&[&str]] = &[NORMAL, SANDY_BRIDGE];

fn write_runtime_for_cpu(dir: &Path, id: &str, builds: &[&[&str]]) {
    write_runtime_for_platform(dir, Some(RELEASE), id, "linux", "x86_64", Some("2.35"));
    let mut manifest = NativeRuntimeManifest::read_from_dir(dir).unwrap();
    manifest.runtime.platform.cpu_variants = builds
        .iter()
        .map(|features| CpuVariant {
            features: features.iter().map(ToString::to_string).collect(),
            libraries: Default::default(),
        })
        .collect();
    manifest.write_to_dir(dir).unwrap();
}

fn machine(cpu: &[&str]) -> HostRuntimeProfile {
    HostRuntimeProfile {
        cpu_features: Some(cpu.iter().map(ToString::to_string).collect()),
        ..linux_host_profile(Some("2.39"))
    }
}

/// What the installer does with bundles and no downloads, but for `machine`
/// instead of the one that runs the test.
fn install(machine: &HostRuntimeProfile, options: &NativeRuntimeInstallOptions) -> anyhow::Error {
    let candidates = options.bundle_dirs.iter().map(|dir| {
        let runtime = NativeRuntimeManifest::read_from_dir(dir).unwrap().runtime;
        let reasons = evaluate_native_runtime_artifact(
            &runtime,
            machine,
            &options.release_version,
            options.skippy_abi_version.as_deref(),
            &options.selection,
        )
        .rejection_reasons;
        RejectedCandidate {
            id: runtime.id,
            reasons,
        }
    });
    let candidates = candidates.collect::<Vec<_>>();
    if let Some(fits) = candidates.iter().find(|one| one.reasons.is_empty()) {
        return anyhow::anyhow!("installs {}", fits.id);
    }
    anyhow::Error::new(NativeRuntimeResolutionError {
        summary: "no compatible native runtime".to_string(),
        selection: options.selection.clone(),
        catalogs: Default::default(),
        candidates,
        set_aside: 0,
        enumeration_failed: false,
    })
}

/// Starts on a machine with `cpu`, next to a bundle for a normal CPU, and with
/// a cached runtime that has the builds `cached`, if any.
async fn start(cpu: &[&str], cached: &[&[&str]], selection: RuntimeSelection) -> Result<String> {
    let temp = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(temp.path().join("cache"));
    let root = temp.path().join("mesh-bundle");
    let bundle = root.join("native-runtimes").join(BUNDLED);
    write_runtime_for_cpu(&bundle, BUNDLED, &[NORMAL]);
    if !cached.is_empty() {
        write_runtime_for_cpu(&cache.runtime_dir(RELEASE, CACHED), CACHED, cached);
    }
    let plan = resolve_startup_native_runtime_plan_with(
        || Ok(cache.clone()),
        || machine(cpu),
        || NativeRuntimeInstallOptions {
            bundle_dirs: vec![root.clone()],
            ..test_install_options()
        },
        |options| std::future::ready(Err(install(&machine(cpu), &options))),
        NativeRuntimeStartupSelection::explicit(
            RELEASE.to_string(),
            Some("0.1.25".to_string()),
            selection,
        ),
    )
    .await?;
    Ok(plan.expect("a plan or an error").native_runtime_id)
}

#[tokio::test]
async fn startup_uses_a_runtime_this_cpu_can_run_or_says_which_features_it_lacks() {
    mesh_llm_system::rerun_without_bundle_env!(
        startup_uses_a_runtime_this_cpu_can_run_or_says_which_features_it_lacks
    );
    let recommended = || RuntimeSelection::Recommended;

    // A normal machine takes the bundle, as before.
    let error = start(NORMAL, BUILDS, recommended()).await.unwrap_err();
    assert!(format!("{error:#}").contains(&format!("installs {BUNDLED}")));
    assert!(!cpu_cannot_run_native_runtime(&error), "{error:#}");
    // The load plan looks at the CPU that runs the test, so one build needs nothing.
    let cached = &[NORMAL, SANDY_BRIDGE, &[]];
    let id = start(SANDY_BRIDGE, cached, recommended()).await.unwrap();
    assert_eq!(id, CACHED);

    for refused in [
        start(SANDY_BRIDGE, &[], recommended()).await,
        start(NO_AVX, BUILDS, recommended()).await,
        // A pinned runtime isn't replaced, though the cached one would run.
        start(SANDY_BRIDGE, BUILDS, RuntimeSelection::Id(BUNDLED.into())).await,
    ] {
        let error = refused.unwrap_err();
        assert!(cpu_cannot_run_native_runtime(&error), "{error:#}");
        // Nothing is added to the installer's error, such as to install one.
        assert_eq!(format!("{error:#}"), "no compatible native runtime");
    }
}
