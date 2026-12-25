mod formatters;
mod setup_helpers;

use anyhow::Result;
use mesh_llm_system::backend::BinaryFlavor;
use mesh_llm_system::native_runtime_install::{
    CURRENT_MESH_VERSION, NativeRuntimeBundleInstallPolicy, NativeRuntimeDownloadProgressCallback,
    NativeRuntimeInstallOptions, NativeRuntimeManifestOptions, current_runtime_release,
    current_skippy_abi_version, discover_local_native_runtimes,
    discover_local_native_runtimes_with_filter, host_runtime_profile, install_native_runtime,
    load_release_manifest_with_sources, native_runtime_cache,
};
use mesh_llm_tui::terminal_progress::{
    ratio_complete_u64, render_inline_gauge_with_reserved_width,
};
use skippy_native_runtime::{
    CandidateEvaluation, NativeRuntimeArtifact, NativeRuntimePruneMode,
    NativeRuntimeReleaseManifest, NativeRuntimeResolver, RuntimeSelection,
    has_startup_compatibility_metadata,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use formatters::{AvailableRuntimeRow, NativeRuntimeDoctorReport, runtime_native_formatter};
pub use setup_helpers::{
    SetupNativeRuntimeOptions, SetupNativeRuntimeOutcome, SetupNativeRuntimePruneResult,
    SetupNativeRuntimeStatus, install_and_prune_native_runtime_for_setup,
};
use setup_helpers::{
    native_runtime_install_options, prune_native_runtime_cache, resolve_runtime_selection,
};

#[derive(Clone, Debug, Eq, PartialEq)]
struct NativeRuntimeDoctorReadiness {
    healthy: bool,
    status: String,
    blockers: Vec<String>,
    recommendations: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NativeRuntimeConfigSelection<'a> {
    pub mesh_version: Option<&'a str>,
    pub skippy_abi_version: Option<&'a str>,
    pub selection: Option<&'a str>,
}

impl<'a> NativeRuntimeConfigSelection<'a> {
    fn mesh_version_or_current(self) -> &'a str {
        self.mesh_version.unwrap_or(current_runtime_release())
    }
}

/// Report the requirements compiled into this executable without runtime discovery.
/// Packaging reads this from the exact host bytes it composes, not its checkout.
pub fn print_build_contract() -> Result<()> {
    let contract = serde_json::json!({
        "schema_version": 1,
        "product_version": mesh_llm_build_info::RELEASE_VERSION,
        "skippy_abi": current_skippy_abi_version(),
        "runtime_release": skippy_native_runtime::runtime_release_version(),
    });
    let mut out = mesh_llm_events::machine_out();
    writeln!(out, "{}", serde_json::to_string(&contract)?)?;
    Ok(())
}

pub async fn run_native_runtime_list(
    available: bool,
    manifest_path: Option<&Path>,
    bundle_dirs: &[PathBuf],
    cache_dir: Option<&Path>,
    configured: NativeRuntimeConfigSelection<'_>,
    json_output: bool,
) -> Result<()> {
    let mesh_version = configured.mesh_version_or_current();
    let selection = RuntimeSelection::parse(configured.selection)?;
    let cache = native_runtime_cache(cache_dir)?;
    let formatter = runtime_native_formatter(json_output);
    if available {
        print_configured_selector(configured, json_output);
        if !json_output && manifest_path.is_none() {
            let mut err = mesh_llm_events::console_err();
            writeln!(err, "🔎 Loading native runtime release manifest")?;
        }
        let (manifest, sources) =
            load_release_manifest_with_sources(NativeRuntimeManifestOptions {
                release_version: mesh_version.to_string(),
                manifest_path: manifest_path.map(Path::to_path_buf),
                bundle_dirs: bundle_dirs.to_vec(),
                ..mesh_llm_system::native_runtime_install::mesh_native_runtime_manifest_options()
            })
            .await?;
        let profile = host_runtime_profile();
        let cache = native_runtime_cache(cache_dir)?;
        let resolver =
            NativeRuntimeResolver::new(mesh_version, profile.clone(), manifest.clone(), cache)
                .with_bundle_dirs(sources.bundle_dirs.clone())
                .with_skippy_abi_version(listing_skippy_abi_version(
                    configured,
                    mesh_version,
                    &manifest,
                ));
        let evaluated = resolver.evaluate(&selection)?;
        let rows = available_runtime_rows(&manifest, &evaluated);
        return formatter.render_available(&rows, &sources);
    }

    let installed =
        mesh_llm_system::native_runtime_install::discover_local_native_runtimes_for_release(
            bundle_dirs,
            &cache,
            mesh_version,
        )?;
    formatter.render_installed(&installed, cache.root())
}

fn listing_skippy_abi_version(
    configured: NativeRuntimeConfigSelection<'_>,
    mesh_version: &str,
    manifest: &NativeRuntimeReleaseManifest,
) -> String {
    configured
        .skippy_abi_version
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            if mesh_version == current_runtime_release() {
                current_skippy_abi_version()
            } else {
                manifest.skippy_abi.clone()
            }
        })
}

fn available_runtime_rows(
    manifest: &NativeRuntimeReleaseManifest,
    evaluated: &[CandidateEvaluation],
) -> Vec<AvailableRuntimeRow> {
    manifest
        .artifacts
        .iter()
        .map(|artifact| {
            let evaluation = evaluated.iter().find(|candidate| {
                runtime_artifact_identity(&candidate.artifact, &manifest.release_version)
                    == runtime_artifact_identity(artifact, &manifest.release_version)
            });
            AvailableRuntimeRow {
                id: artifact.id.clone(),
                mesh_version: artifact.release_version.clone(),
                skippy_abi: artifact.skippy_abi.clone(),
                backend: artifact.backend.kind.to_string(),
                os: artifact.platform.os.clone(),
                arch: artifact.platform.arch.clone(),
                supported: evaluation.is_some_and(|candidate| candidate.compatible),
                rejection_reasons: evaluation
                    .map(|candidate| candidate.rejection_reasons.clone())
                    .unwrap_or_default(),
                url: artifact.url.clone(),
            }
        })
        .collect()
}

fn runtime_artifact_identity<'a>(
    artifact: &'a NativeRuntimeArtifact,
    manifest_mesh_version: &'a str,
) -> (&'a str, &'a str, &'a str) {
    (
        artifact.id.as_str(),
        artifact
            .release_version
            .as_deref()
            .unwrap_or(manifest_mesh_version),
        artifact.skippy_abi.as_str(),
    )
}

pub async fn run_native_runtime_install(
    requested_runtime: Option<&str>,
    manifest_path: Option<&Path>,
    bundle_dirs: &[PathBuf],
    cache_dir: Option<&Path>,
    configured: NativeRuntimeConfigSelection<'_>,
    json_output: bool,
) -> Result<()> {
    let resolved_selection = resolve_runtime_selection(requested_runtime, configured)?;
    let mut err = mesh_llm_events::console_err();
    if !json_output && manifest_path.is_none() {
        writeln!(err, "🔎 Loading native runtime release manifest")?;
    }
    if !json_output {
        writeln!(err, "🔎 Detecting host runtime profile")?;
    }
    print_configured_selector(
        NativeRuntimeConfigSelection {
            selection: resolved_selection.configured_selection,
            ..configured
        },
        json_output,
    );
    let formatter = runtime_native_formatter(json_output);
    let install_options = cli_native_runtime_install_options(native_runtime_install_options(
        resolved_selection.selection,
        manifest_path,
        bundle_dirs,
        cache_dir,
        configured,
        cli_download_progress(json_output),
    ));
    let outcome = match install_native_runtime(install_options).await {
        Ok(outcome) => outcome,
        Err(error) => {
            formatter.render_install_error(&error)?;
            return Err(error);
        }
    };
    formatter.render_install(&outcome)
}

fn cli_native_runtime_install_options(
    mut options: NativeRuntimeInstallOptions,
) -> NativeRuntimeInstallOptions {
    options.bundle_install_policy =
        NativeRuntimeBundleInstallPolicy::InstallExplicitBundlesIntoCache;
    options
}

fn print_configured_selector(configured: NativeRuntimeConfigSelection<'_>, json_output: bool) {
    if json_output
        || (configured.mesh_version.is_none()
            && configured.skippy_abi_version.is_none()
            && configured.selection.is_none())
    {
        return;
    }
    let mesh_version = configured.mesh_version_or_current();
    let mut err = mesh_llm_events::console_err();
    let _ = writeln!(err, "🔒 Using native runtime selector");
    let _ = writeln!(err, "   mesh version: {mesh_version}");
    if let Some(skippy_abi_version) = configured.skippy_abi_version {
        let _ = writeln!(err, "   Skippy ABI: {skippy_abi_version}");
    }
    if let Some(configured_selection) = configured.selection {
        let _ = writeln!(err, "   selection: {configured_selection}");
    }
}

struct DownloadProgress {
    native_runtime_id: Option<String>,
    last_percent: Option<u64>,
    last_tick: Instant,
}

impl DownloadProgress {
    fn new() -> Self {
        Self {
            native_runtime_id: None,
            last_percent: None,
            last_tick: Instant::now(),
        }
    }

    fn tick(
        &mut self,
        native_runtime_id: &str,
        downloaded: u64,
        total: Option<u64>,
        finished: bool,
    ) {
        let mut err = mesh_llm_events::console_err();
        if self.native_runtime_id.is_none() {
            self.native_runtime_id = Some(native_runtime_id.to_string());
            let _ = writeln!(err, "⬇️  Downloading native runtime {native_runtime_id}");
        }
        if finished {
            self.finish(downloaded);
            return;
        }
        let should_print = match total {
            Some(total) if total > 0 => {
                let percent = downloaded.saturating_mul(100) / total;
                let crossed_step = self
                    .last_percent
                    .map(|last| percent >= last.saturating_add(5))
                    .unwrap_or(true);
                if crossed_step || percent == 100 {
                    self.last_percent = Some(percent);
                    true
                } else {
                    false
                }
            }
            _ => self.last_tick.elapsed() >= Duration::from_secs(1),
        };
        if should_print {
            self.last_tick = Instant::now();
            match total {
                Some(total) if total > 0 => {
                    let gauge = render_inline_gauge_with_reserved_width(
                        ratio_complete_u64(downloaded, total),
                        &format!(
                            "downloaded {} / {} ({}%)",
                            human_bytes(downloaded),
                            human_bytes(total),
                            self.last_percent.unwrap_or(0)
                        ),
                        3,
                    );
                    let _ = write!(err, "\r\x1b[2K   {gauge}");
                    let _ = err.flush();
                }
                _ => {
                    let _ = write!(err, "\r\x1b[2K   downloaded {}", human_bytes(downloaded));
                    let _ = err.flush();
                }
            }
        }
    }

    fn finish(&mut self, downloaded: u64) {
        let mut err = mesh_llm_events::console_err();
        let _ = writeln!(err, "\r\x1b[2K   downloaded {}", human_bytes(downloaded));
    }
}

pub(crate) fn cli_download_progress(
    json_output: bool,
) -> Option<NativeRuntimeDownloadProgressCallback> {
    if json_output {
        return None;
    }
    let progress = Arc::new(Mutex::new(DownloadProgress::new()));
    Some(Arc::new(move |event| {
        let Ok(mut progress) = progress.lock() else {
            return;
        };
        progress.tick(
            &event.native_runtime_id,
            event.downloaded_bytes,
            event.total_bytes,
            event.finished,
        );
    }))
}

/// Formats a byte count with binary units (B, KiB, MiB, GiB), one decimal above bytes.
pub(crate) fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut value = bytes as f64;
    let mut unit = UNITS[0];
    for candidate in UNITS.iter().skip(1) {
        if value < 1024.0 {
            break;
        }
        value /= 1024.0;
        unit = candidate;
    }
    if unit == "B" {
        format!("{bytes} {unit}")
    } else {
        format!("{value:.1} {unit}")
    }
}

pub fn run_native_runtime_remove(
    native_runtime_id: &str,
    mesh_version: Option<&str>,
    cache_dir: Option<&Path>,
    json_output: bool,
) -> Result<()> {
    let version = mesh_version.unwrap_or(current_runtime_release());
    let cache = native_runtime_cache(cache_dir)?;
    let removed = cache.remove(version, native_runtime_id)?;
    runtime_native_formatter(json_output).render_remove(native_runtime_id, version, removed)
}

pub fn run_native_runtime_prune(
    active_only: bool,
    mesh_version: Option<&str>,
    cache_dir: Option<&Path>,
    json_output: bool,
) -> Result<()> {
    let version = mesh_version.unwrap_or(current_runtime_release());
    let mode = if active_only {
        NativeRuntimePruneMode::ActiveOnly
    } else {
        NativeRuntimePruneMode::KeepActiveAndPrevious
    };
    let plan = prune_native_runtime_cache(version, mode, cache_dir)?;
    runtime_native_formatter(json_output).render_prune(&plan)
}

pub fn run_native_runtime_doctor(
    mesh_version: Option<&str>,
    skippy_abi_version: Option<&str>,
    llama_flavor: Option<BinaryFlavor>,
    configured_selection: Option<&str>,
    json_output: bool,
) -> Result<()> {
    let effective_selection = native_runtime_selection(llama_flavor, configured_selection);
    let cache = native_runtime_cache(None)?;
    let profile = host_runtime_profile();
    let installed = discover_local_native_runtimes(&[], &cache)?;
    let eligible_installed = discover_local_native_runtimes_with_filter(&[], &cache, |runtime| {
        has_startup_compatibility_metadata(&runtime.manifest.runtime, &profile)
    })?;
    let selected_mesh_version = mesh_version.unwrap_or(current_runtime_release());
    let runtime_selection = RuntimeSelection::parse(effective_selection)?;
    let selected_version_runtimes = eligible_installed
        .iter()
        .filter(|runtime| runtime.release_version == selected_mesh_version)
        .collect::<Vec<_>>();
    let installed_artifacts = selected_version_runtimes
        .iter()
        .map(|runtime| runtime.manifest.runtime.clone())
        .collect::<Vec<_>>();
    let selected_candidate = skippy_native_runtime::select_native_runtime_from_artifacts(
        &installed_artifacts,
        &profile,
        selected_mesh_version,
        skippy_abi_version,
        &runtime_selection,
    );
    let selected = selected_candidate.as_ref().and_then(|candidate| {
        selected_version_runtimes.iter().find(|runtime| {
            runtime.native_runtime_id == candidate.artifact.id
                && runtime.manifest.runtime.skippy_abi == candidate.artifact.skippy_abi
        })
    });
    let selected_version_installed_count = installed
        .iter()
        .filter(|runtime| runtime.release_version == selected_mesh_version)
        .count();
    let readiness =
        native_runtime_doctor_readiness(selected.map(|runtime| runtime.native_runtime_id.as_str()));
    let warnings = selected_candidate
        .as_ref()
        .map(|candidate| {
            unused_gpu_warnings(
                &installed,
                &profile,
                selected_mesh_version,
                skippy_abi_version,
                &runtime_selection,
                &candidate.artifact,
            )
        })
        .unwrap_or_default();

    let report = NativeRuntimeDoctorReport {
        healthy: readiness.healthy,
        status: readiness.status,
        blockers: readiness.blockers,
        warnings,
        recommendations: readiness.recommendations,
        running_mesh_version: CURRENT_MESH_VERSION.to_string(),
        selected_mesh_version: selected_mesh_version.to_string(),
        runtime_version_pinned: mesh_version.is_some(),
        configured_skippy_abi: skippy_abi_version.map(ToString::to_string),
        configured_selection: configured_selection.map(ToString::to_string),
        effective_selection: effective_selection.map(ToString::to_string),
        host: profile,
        cache_path: cache.root().to_path_buf(),
        selected_runtime_id: selected.map(|runtime| runtime.native_runtime_id.clone()),
        selected_runtime_flavor: selected.map(|runtime| runtime.flavor.clone()),
        selected_runtime_path: selected.map(|runtime| runtime.path.clone()),
        installed_count: installed.len(),
        selected_version_installed_count,
    };

    runtime_native_formatter(json_output).render_doctor(&report)?;
    if !report.healthy {
        anyhow::bail!(
            "{}",
            report
                .blockers
                .first()
                .map(String::as_str)
                .unwrap_or("native runtime doctor found a blocking readiness issue")
        );
    }
    Ok(())
}

/// Detected GPU backends that the `selected` runtime leaves unused, naming the
/// runtimes of the selected version that don't fit and why, including those
/// startup skips for missing compatibility metadata.
fn unused_gpu_warnings(
    installed: &[skippy_native_runtime::InstalledNativeRuntime],
    profile: &skippy_native_runtime::HostRuntimeProfile,
    mesh_version: &str,
    skippy_abi_version: Option<&str>,
    selection: &RuntimeSelection,
    selected: &skippy_native_runtime::NativeRuntimeArtifact,
) -> Vec<String> {
    let artifacts = installed
        .iter()
        .filter(|runtime| runtime.release_version == mesh_version)
        .map(|runtime| runtime.manifest.runtime.clone())
        .collect::<Vec<_>>();
    skippy_native_runtime::describe_unused_gpus(
        &artifacts,
        profile,
        mesh_version,
        skippy_abi_version,
        selection,
        selected,
    )
    .into_iter()
    .collect()
}

pub fn native_runtime_selection(
    llama_flavor: Option<BinaryFlavor>,
    configured_selection: Option<&str>,
) -> Option<&str> {
    llama_flavor
        .map(BinaryFlavor::suffix)
        .or(configured_selection)
}

fn native_runtime_doctor_readiness(
    selected_runtime_id: Option<&str>,
) -> NativeRuntimeDoctorReadiness {
    if selected_runtime_id.is_some() {
        return NativeRuntimeDoctorReadiness {
            healthy: true,
            status: "ok".to_string(),
            blockers: Vec::new(),
            recommendations: Vec::new(),
        };
    }
    NativeRuntimeDoctorReadiness {
        healthy: false,
        status: "unhealthy".to_string(),
        blockers: vec![
            "No compatible native runtime is installed for the selected MeshLLM version and host."
                .to_string(),
        ],
        recommendations: vec![
            "Run `mesh-llm runtime install` to install the recommended native runtime.".to_string(),
            "Run `mesh-llm runtime list --available` to inspect compatible and rejected runtimes."
                .to_string(),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_bytes_uses_binary_units() {
        assert_eq!(human_bytes(1023), "1023 B");
        assert_eq!(human_bytes(1024), "1.0 KiB");
        assert_eq!(human_bytes(3 * 1024 * 1024 + 512 * 1024), "3.5 MiB");
        assert_eq!(human_bytes(2 * 1024 * 1024 * 1024), "2.0 GiB");
        // One byte below a threshold keeps the lower unit (rounds up to 1024.0).
        assert_eq!(human_bytes(1024 * 1024 - 1), "1024.0 KiB");
        assert_eq!(human_bytes(1024 * 1024 * 1024 - 1), "1024.0 MiB");
    }
    use skippy_native_runtime::{
        CandidateEvaluation, CandidateRejection, NativeRuntimeArtifact, NativeRuntimeBackend,
        NativeRuntimeCache, NativeRuntimeManifest, NativeRuntimePlatform,
    };

    fn available_runtime_artifact(
        runtime_id: &str,
        mesh_version: Option<&str>,
        skippy_abi: &str,
    ) -> NativeRuntimeArtifact {
        NativeRuntimeArtifact {
            id: runtime_id.to_string(),
            release_version: mesh_version.map(ToString::to_string),
            skippy_abi: skippy_abi.to_string(),
            platform: NativeRuntimePlatform {
                os: std::env::consts::OS.to_string(),
                arch: std::env::consts::ARCH.to_string(),
                target: None,
                min_glibc: None,
                cpu_variants: Vec::new(),
            },
            backend: NativeRuntimeBackend::cpu(),
            rank: 0,
            libraries: vec!["lib/libllama.so".to_string()],
            files: Default::default(),
            tools: Default::default(),
            url: None,
            sha256: None,
            signature: None,
        }
    }

    #[test]
    fn doctor_names_the_rejected_cuda_runtime_beside_the_cpu_fallback() {
        let profile = skippy_native_runtime::HostRuntimeProfile {
            os: "linux".to_string(),
            arch: "aarch64".to_string(),
            target_triple: None,
            glibc_version: Some("2.39".to_string()),
            cpu_features: None,
            available_flavors: std::collections::BTreeSet::from([
                skippy_native_runtime::NativeRuntimeBackendKind::Cpu,
                skippy_native_runtime::NativeRuntimeBackendKind::Cuda,
            ]),
            gpus: Vec::new(),
            cuda: Some(skippy_native_runtime::HostCudaProfile {
                driver_max_major: Some(12),
                ..Default::default()
            }),
            rocm: None,
            vulkan: None,
        };
        let installed = |id: &str, backend: NativeRuntimeBackend| {
            let mut runtime = available_runtime_artifact(id, Some("0.76.1"), "0.1.71");
            runtime.platform.os = "linux".to_string();
            runtime.platform.arch = "aarch64".to_string();
            runtime.platform.min_glibc = Some("2.17".to_string());
            runtime.backend = backend;
            skippy_native_runtime::InstalledNativeRuntime {
                release_version: "0.76.1".to_string(),
                native_runtime_id: id.to_string(),
                flavor: runtime.backend.kind.to_string(),
                path: format!("/cache/0.76.1/{id}").into(),
                manifest: NativeRuntimeManifest { runtime },
            }
        };
        let cuda13 = NativeRuntimeBackend {
            kind: skippy_native_runtime::NativeRuntimeBackendKind::Cuda,
            cuda: Some(skippy_native_runtime::CudaRuntimeRequirements {
                toolkit_major: 13,
                min_driver: None,
                gpu_arches: Vec::new(),
            }),
            rocm: None,
            vulkan: None,
        };
        let runtimes = [
            installed("cpu", NativeRuntimeBackend::cpu()),
            installed("cuda13", cuda13),
        ];

        let warnings = unused_gpu_warnings(
            &runtimes,
            &profile,
            "0.76.1",
            Some("0.1.71"),
            &RuntimeSelection::Recommended,
            &runtimes[0].manifest.runtime,
        );

        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].starts_with("cuda GPU detected, but its runtimes don't fit: cuda13 ("),
            "{}",
            warnings[0]
        );
        assert!(
            warnings[0].contains("CUDA driver too old"),
            "{}",
            warnings[0]
        );
    }

    fn write_test_runtime(path: &Path, runtime_id: &str) {
        std::fs::create_dir_all(path.join("lib")).unwrap();
        std::fs::write(path.join("lib/libllama.so"), b"native runtime").unwrap();
        NativeRuntimeManifest {
            runtime: NativeRuntimeArtifact {
                id: runtime_id.to_string(),
                release_version: Some(current_runtime_release().to_string()),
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
                libraries: vec!["lib/libllama.so".to_string()],
                files: Default::default(),
                tools: Default::default(),
                url: None,
                sha256: None,
                signature: None,
            },
        }
        .write_to_dir(path)
        .unwrap();
    }

    fn test_artifact(
        runtime_id: &str,
        mesh_version: &str,
        skippy_abi: &str,
    ) -> NativeRuntimeArtifact {
        NativeRuntimeArtifact {
            id: runtime_id.to_string(),
            release_version: Some(mesh_version.to_string()),
            skippy_abi: skippy_abi.to_string(),
            platform: NativeRuntimePlatform {
                os: std::env::consts::OS.to_string(),
                arch: std::env::consts::ARCH.to_string(),
                target: None,
                min_glibc: None,
                cpu_variants: Vec::new(),
            },
            backend: NativeRuntimeBackend::cpu(),
            rank: 0,
            libraries: vec!["lib/libllama.so".to_string()],
            files: Default::default(),
            tools: Default::default(),
            url: None,
            sha256: None,
            signature: None,
        }
    }

    #[test]
    fn current_listing_defaults_to_the_build_skippy_abi() {
        let manifest = NativeRuntimeReleaseManifest {
            release_version: current_runtime_release().to_string(),
            skippy_abi: "0.1.44".to_string(),
            artifacts: Vec::new(),
        };

        assert_eq!(
            listing_skippy_abi_version(
                NativeRuntimeConfigSelection::default(),
                current_runtime_release(),
                &manifest,
            ),
            current_skippy_abi_version()
        );
    }

    #[test]
    fn explicitly_selected_other_mesh_version_keeps_manifest_abi_default() {
        let manifest = NativeRuntimeReleaseManifest {
            release_version: "0.75.0".to_string(),
            skippy_abi: "0.1.44".to_string(),
            artifacts: Vec::new(),
        };

        assert_eq!(
            listing_skippy_abi_version(
                NativeRuntimeConfigSelection {
                    mesh_version: Some("0.75.0"),
                    ..Default::default()
                },
                "0.75.0",
                &manifest,
            ),
            "0.1.44"
        );
    }

    #[test]
    fn available_rows_match_same_id_by_mesh_version_and_skippy_abi() {
        let current_abi = current_skippy_abi_version();
        let stale_abi = "0.1.44";
        let runtime_id = "meshllm-runtime-macos-arm64-cpu";
        let current = test_artifact(runtime_id, current_runtime_release(), &current_abi);
        let stale = test_artifact(runtime_id, current_runtime_release(), stale_abi);
        let manifest = NativeRuntimeReleaseManifest {
            release_version: current_runtime_release().to_string(),
            skippy_abi: stale_abi.to_string(),
            artifacts: vec![stale.clone(), current.clone()],
        };
        let cache = tempfile::tempdir().unwrap();
        let evaluated = NativeRuntimeResolver::new(
            current_runtime_release(),
            host_runtime_profile(),
            manifest.clone(),
            NativeRuntimeCache::new(cache.path()),
        )
        .with_skippy_abi_version(current_abi.clone())
        .evaluate(&RuntimeSelection::Recommended)
        .unwrap();

        let rows = available_runtime_rows(&manifest, &evaluated);
        assert_eq!(rows.len(), 2);
        let current_row = rows
            .iter()
            .find(|row| row.skippy_abi == current_abi)
            .expect("current ABI row should be listed");
        assert!(current_row.supported);
        assert!(current_row.rejection_reasons.is_empty());

        let stale_row = rows
            .iter()
            .find(|row| row.skippy_abi == stale_abi)
            .expect("stale ABI row should be listed");
        assert!(!stale_row.supported);
        assert!(stale_row.rejection_reasons.iter().any(|reason| matches!(
            reason,
            skippy_native_runtime::CandidateRejection::SkippyAbiMismatch { expected, actual }
                if expected == &current_abi && actual == stale_abi
        )));
    }

    #[test]
    fn doctor_prefers_cli_flavor_over_configured_runtime_selection() {
        assert_eq!(
            native_runtime_selection(Some(BinaryFlavor::Vulkan), Some("cuda")),
            Some("vulkan")
        );
    }

    #[test]
    fn doctor_uses_configured_runtime_selection_without_cli_flavor() {
        assert_eq!(native_runtime_selection(None, Some("cuda")), Some("cuda"));
    }

    #[test]
    fn runtime_install_prefers_cli_flavor_over_configured_backend() {
        let resolved = resolve_runtime_selection(
            None,
            NativeRuntimeConfigSelection {
                mesh_version: None,
                skippy_abi_version: None,
                selection: native_runtime_selection(Some(BinaryFlavor::Vulkan), Some("rocm")),
            },
        )
        .expect("runtime install selection should resolve");

        assert_eq!(
            resolved.selection,
            RuntimeSelection::Backend {
                kind: skippy_native_runtime::NativeRuntimeBackendKind::Vulkan,
                cuda_toolkit_major: None,
            }
        );
    }

    #[test]
    fn doctor_readiness_blocks_missing_selected_runtime() {
        let readiness = native_runtime_doctor_readiness(None);

        assert!(!readiness.healthy);
        assert_eq!(readiness.status, "unhealthy");
        assert!(
            readiness
                .blockers
                .iter()
                .any(|item| item.contains("No compatible native runtime"))
        );
        assert!(
            readiness
                .recommendations
                .iter()
                .any(|item| item.contains("mesh-llm runtime install"))
        );
        assert!(
            readiness
                .recommendations
                .iter()
                .any(|item| item.contains("mesh-llm runtime list --available"))
        );
    }

    #[test]
    fn doctor_readiness_accepts_selected_runtime() {
        let readiness = native_runtime_doctor_readiness(Some("meshllm-native-runtime-test-cpu"));

        assert!(readiness.healthy);
        assert_eq!(readiness.status, "ok");
        assert!(readiness.blockers.is_empty());
    }

    #[test]
    fn available_runtime_rows_match_runtime_identity_not_id_only() {
        let release_artifact = available_runtime_artifact("runtime", None, "0.1.44");
        let bundled_artifact =
            available_runtime_artifact("runtime", Some(current_runtime_release()), "0.1.49");
        let manifest = NativeRuntimeReleaseManifest {
            release_version: current_runtime_release().to_string(),
            skippy_abi: "0.1.44".to_string(),
            artifacts: vec![release_artifact.clone(), bundled_artifact.clone()],
        };
        let mut evaluated_release_artifact = release_artifact;
        evaluated_release_artifact.release_version = Some(current_runtime_release().to_string());
        let evaluated = vec![
            CandidateEvaluation {
                artifact: evaluated_release_artifact,
                compatible: true,
                rank: 0,
                rejection_reasons: Vec::new(),
            },
            CandidateEvaluation {
                artifact: bundled_artifact,
                compatible: false,
                rank: 0,
                rejection_reasons: vec![CandidateRejection::SkippyAbiMismatch {
                    expected: "0.1.44".to_string(),
                    actual: "0.1.49".to_string(),
                }],
            },
        ];

        let rows = available_runtime_rows(&manifest, &evaluated);

        assert_eq!(rows.len(), 2);
        assert!(rows[0].supported);
        assert!(!rows[1].supported);
        assert_eq!(rows[1].rejection_reasons, evaluated[1].rejection_reasons);
    }

    #[test]
    fn available_runtime_bundle_dirs_expand_a_product_root() {
        mesh_llm_system::rerun_without_bundle_env!(
            available_runtime_bundle_dirs_expand_a_product_root
        );
        let temp = tempfile::tempdir().unwrap();
        let product_root = temp.path().join("mesh-bundle");
        let runtime_dir = product_root.join("native-runtimes/runtime-a");
        write_test_runtime(&runtime_dir, "runtime-a");

        let discovered =
            mesh_llm_system::native_runtime_install::discover_native_runtime_bundle_dirs(
                std::slice::from_ref(&product_root),
            )
            .unwrap();

        assert_eq!(discovered, vec![runtime_dir.canonicalize().unwrap()]);
    }

    #[test]
    fn doctor_discovery_includes_a_bundle_when_the_cache_is_empty() {
        mesh_llm_system::rerun_without_bundle_env!(
            doctor_discovery_includes_a_bundle_when_the_cache_is_empty
        );
        let temp = tempfile::tempdir().unwrap();
        let product_root = temp.path().join("mesh-bundle");
        let runtime_dir = product_root.join("native-runtimes/runtime-a");
        write_test_runtime(&runtime_dir, "runtime-a");
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));

        let discovered =
            discover_local_native_runtimes(std::slice::from_ref(&product_root), &cache).unwrap();

        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].path, runtime_dir.canonicalize().unwrap());
    }

    #[test]
    fn cli_runtime_install_options_install_explicit_bundles_into_cache() {
        let shared_options = native_runtime_install_options(
            RuntimeSelection::Recommended,
            None,
            &[],
            None,
            NativeRuntimeConfigSelection::default(),
            None,
        );
        let cli_options = cli_native_runtime_install_options(shared_options.clone());

        assert_eq!(
            shared_options.bundle_install_policy,
            NativeRuntimeBundleInstallPolicy::UseInPlace
        );
        assert_eq!(
            cli_options.bundle_install_policy,
            NativeRuntimeBundleInstallPolicy::InstallExplicitBundlesIntoCache
        );
    }
}
