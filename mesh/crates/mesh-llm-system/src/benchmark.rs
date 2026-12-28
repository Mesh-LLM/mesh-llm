use crate::native_runtime_install::{
    current_runtime_release, current_skippy_abi_version, default_native_runtime_cache,
    discover_local_native_runtimes_with_filter, host_runtime_profile,
};
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
pub use skippy_gpu_bench::BenchmarkOutput;
use skippy_native_runtime::{
    GPU_BENCHMARK_TOOL_PATH, InstalledNativeRuntime, NativeRuntimeBackendKind, RuntimeSelection,
    has_startup_compatibility_metadata, select_native_runtime_from_artifacts,
};
#[cfg(any(test, target_os = "linux", target_os = "macos", windows))]
use std::env;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::hardware::HardwareSurvey;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuBandwidth {
    pub name: String,
    pub vram_bytes: u64,
    pub p50_gbps: f64,
    pub p90_gbps: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_tflops_fp32: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_tflops_fp16: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkFingerprint {
    pub gpus: Vec<GpuBandwidth>, // per-GPU identity + bandwidth, in device order
    pub is_soc: bool,
    pub timestamp_secs: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkResult {
    /// Original measurement time, including when this result came from disk.
    pub timestamp_secs: u64,
    pub mem_bandwidth_gbps: Vec<f64>,
    pub compute_tflops_fp32: Option<Vec<f64>>,
    pub compute_tflops_fp16: Option<Vec<f64>>,
}

impl BenchmarkResult {
    fn from_gpus(gpus: &[GpuBandwidth], timestamp_secs: u64) -> Self {
        Self {
            timestamp_secs,
            mem_bandwidth_gbps: gpus.iter().map(|gpu| gpu.p90_gbps).collect(),
            compute_tflops_fp32: gpus.iter().map(|gpu| gpu.compute_tflops_fp32).collect(),
            compute_tflops_fp16: gpus.iter().map(|gpu| gpu.compute_tflops_fp16).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SavedBenchmark {
    pub path: PathBuf,
    pub result: BenchmarkResult,
}

pub const BENCHMARK_TIMEOUT: Duration = Duration::from_secs(25);

#[cfg(test)]
const BENCHMARK_TOOL_TEST_OVERRIDE_ENV: &str = "MESH_LLM_BENCHMARK_TOOL_TEST_OVERRIDE";

fn benchmark_backend_name(backend: skippy_gpu_bench::BenchmarkBackend) -> &'static str {
    match backend {
        skippy_gpu_bench::BenchmarkBackend::Metal => "metal",
        skippy_gpu_bench::BenchmarkBackend::Cuda => "cuda",
        skippy_gpu_bench::BenchmarkBackend::Hip => "hip",
        skippy_gpu_bench::BenchmarkBackend::Intel => "intel",
    }
}

fn parse_benchmark_backend(name: &str) -> Option<skippy_gpu_bench::BenchmarkBackend> {
    if name.eq_ignore_ascii_case("metal") {
        Some(skippy_gpu_bench::BenchmarkBackend::Metal)
    } else if name.eq_ignore_ascii_case("cuda") {
        Some(skippy_gpu_bench::BenchmarkBackend::Cuda)
    } else if name.eq_ignore_ascii_case("hip") {
        Some(skippy_gpu_bench::BenchmarkBackend::Hip)
    } else if name.eq_ignore_ascii_case("intel") {
        Some(skippy_gpu_bench::BenchmarkBackend::Intel)
    } else {
        None
    }
}

fn runtime_selection_for_benchmark(
    backend: skippy_gpu_bench::BenchmarkBackend,
) -> Result<RuntimeSelection> {
    let kind = match backend {
        skippy_gpu_bench::BenchmarkBackend::Metal => NativeRuntimeBackendKind::Metal,
        skippy_gpu_bench::BenchmarkBackend::Cuda => NativeRuntimeBackendKind::Cuda,
        skippy_gpu_bench::BenchmarkBackend::Hip => NativeRuntimeBackendKind::Rocm,
        skippy_gpu_bench::BenchmarkBackend::Intel => {
            bail!(
                "Intel GPU benchmarking has no published native-runtime tool; use a supported \
                 CUDA, ROCm, or Metal runtime instead"
            )
        }
    };
    Ok(RuntimeSelection::Backend {
        kind,
        cuda_toolkit_major: None,
    })
}

fn runtimes_with_benchmark_tools(
    runtimes: &[InstalledNativeRuntime],
) -> Vec<&InstalledNativeRuntime> {
    runtimes
        .iter()
        .filter(|runtime| {
            runtime
                .manifest
                .runtime
                .tools
                .contains_key(GPU_BENCHMARK_TOOL_PATH)
        })
        .collect()
}

/// Resolve the selected installed native runtime's manifest-verified benchmark
/// tool. The neutral host never executes a benchmark binary from its own
/// directory or an unverified search path.
fn resolve_runtime_benchmark_tool(backend: skippy_gpu_bench::BenchmarkBackend) -> Result<PathBuf> {
    #[cfg(test)]
    if let Some(path) = env::var_os(BENCHMARK_TOOL_TEST_OVERRIDE_ENV) {
        return Ok(PathBuf::from(path));
    }

    let cache = default_native_runtime_cache()?;
    let profile = host_runtime_profile();
    let installed = discover_local_native_runtimes_with_filter(&[], &cache, |runtime| {
        has_startup_compatibility_metadata(&runtime.manifest.runtime, &profile)
    })?;
    let installed_for_version = installed
        .iter()
        .filter(|runtime| runtime.release_version == current_runtime_release())
        .cloned()
        .collect::<Vec<_>>();
    let installed_with_tools = runtimes_with_benchmark_tools(&installed_for_version);
    let artifacts = installed_with_tools
        .iter()
        .map(|runtime| runtime.manifest.runtime.clone())
        .collect::<Vec<_>>();
    let selection = runtime_selection_for_benchmark(backend)?;
    let selected = select_native_runtime_from_artifacts(
        &artifacts,
        &profile,
        current_runtime_release(),
        Some(&current_skippy_abi_version()),
        &selection,
    )
    .with_context(|| {
        format!(
            "no compatible installed {} native runtime with a benchmark tool",
            benchmark_backend_name(backend)
        )
    })?;
    let runtime = installed_with_tools
        .into_iter()
        .find(|runtime| {
            runtime.native_runtime_id == selected.artifact.id
                && runtime.manifest.runtime.skippy_abi == selected.artifact.skippy_abi
        })
        .context("selected native runtime disappeared while resolving benchmark tool")?;
    runtime.gpu_benchmark_tool()
}

fn run_benchmark_subprocess(binary: &Path, timeout: Duration) -> Result<Vec<BenchmarkOutput>> {
    let mut command = Command::new(binary);
    command
        .arg("--json")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    configure_runtime_benchmark_library_lookup(&mut command, binary)?;

    let mut child = command.spawn().with_context(|| {
        format!(
            "failed to start runtime benchmark tool {}",
            binary.display()
        )
    })?;

    let started = Instant::now();
    while child.try_wait()?.is_none() {
        if started.elapsed() >= timeout {
            let _ = child.kill();
            let output = child.wait_with_output()?;
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            if stderr.is_empty() {
                bail!("benchmark timed out after {:.1}s", timeout.as_secs_f64());
            }
            bail!(
                "benchmark timed out after {:.1}s: {stderr}",
                timeout.as_secs_f64()
            );
        }
        thread::sleep(Duration::from_millis(25));
    }

    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if stderr.is_empty() {
            bail!(
                "runtime benchmark tool exited with status {}",
                output.status
            );
        }
        bail!("runtime benchmark tool failed: {stderr}");
    }

    parse_benchmark_output(&output.stdout)
        .ok_or_else(|| anyhow!("benchmark child returned invalid output"))
}

fn configure_runtime_benchmark_library_lookup(command: &mut Command, binary: &Path) -> Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let variable = if cfg!(target_os = "linux") {
            "LD_LIBRARY_PATH"
        } else {
            "DYLD_LIBRARY_PATH"
        };
        command.env(
            variable,
            runtime_benchmark_library_lookup(binary, env::var_os(variable))?,
        );
    }

    #[cfg(windows)]
    {
        let runtime_lib = binary
            .parent()
            .and_then(Path::parent)
            .context("native runtime benchmark tool has no runtime root")?
            .join("lib");
        let mut path_entries = vec![runtime_lib];
        if let Some(current_path) = env::var_os("PATH") {
            path_entries.extend(env::split_paths(&current_path));
        }
        command.env("PATH", env::join_paths(path_entries)?);
    }

    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn runtime_benchmark_library_lookup(binary: &Path, existing: Option<OsString>) -> Result<OsString> {
    let runtime_lib = binary
        .parent()
        .and_then(Path::parent)
        .context("native runtime benchmark tool has no runtime root")?
        .join("lib");
    let mut paths = vec![runtime_lib];
    if let Some(existing) = existing {
        paths.extend(env::split_paths(&existing));
    }
    env::join_paths(paths).context("join native runtime benchmark library lookup path")
}

pub fn run_backend_by_name(backend: &str) -> Result<Vec<BenchmarkOutput>> {
    let backend = parse_benchmark_backend(backend)
        .with_context(|| format!("unsupported benchmark backend {backend}"))?;
    let tool = resolve_runtime_benchmark_tool(backend)?;
    run_benchmark_subprocess(&tool, BENCHMARK_TIMEOUT)
}

/// Normalize `HardwareSurvey.gpu_name` into a per-GPU list of names.
/// - Splits on ',' and trims whitespace for robustness.
/// - Expands summarized forms like "8× NVIDIA A100" into 8 identical entries.
/// - If the expanded list length does not match `gpu_vram.len()` but `gpu_vram` is
///   non-empty, falls back to assuming all GPUs share the same summarized name and
///   returns `gpu_vram.len()` copies of it.
fn per_gpu_names(hw: &HardwareSurvey) -> Vec<String> {
    let raw = match hw.gpu_name.as_deref() {
        Some(s) => s.trim(),
        None => return Vec::new(),
    };

    if raw.is_empty() {
        return Vec::new();
    }

    let mut names: Vec<String> = Vec::new();

    for part in raw.split(',') {
        let part_trimmed = part.trim();
        if part_trimmed.is_empty() {
            continue;
        }

        // Handle summarized "N× name" form (e.g., "8× NVIDIA A100").
        let counted_name = part_trimmed.split_once('×').and_then(|(count_str, name)| {
            count_str
                .trim()
                .parse::<usize>()
                .ok()
                .map(|count| (count, name.trim()))
        });
        if let Some((count, name_trimmed)) = counted_name {
            for _ in 0..count {
                names.push(name_trimmed.to_string());
            }
            continue;
        }

        // Fallback: treat as a single GPU name.
        names.push(part_trimmed.to_string());
    }

    if names.len() == hw.gpu_vram.len() || hw.gpu_vram.is_empty() {
        return names;
    }

    // As a last resort, assume all GPUs share the same summarized name.
    let gpu_count = hw.gpu_vram.len();
    vec![raw.to_string(); gpu_count]
}

/// Returns true if the current hardware differs from the fingerprint's recorded hardware.
/// Compares GPU names, VRAM sizes (by index), and the is_soc flag.
pub fn hardware_changed(fingerprint: &BenchmarkFingerprint, hw: &HardwareSurvey) -> bool {
    if fingerprint.is_soc != hw.is_soc {
        return true;
    }

    let hw_names: Vec<String> = per_gpu_names(hw);

    if fingerprint.gpus.len() != hw_names.len() || fingerprint.gpus.len() != hw.gpu_vram.len() {
        return true;
    }

    for (i, cached) in fingerprint.gpus.iter().enumerate() {
        if cached.name != hw_names[i] || cached.vram_bytes != hw.gpu_vram[i] {
            return true;
        }
    }
    false
}

/// Returns the cache-backed benchmark fingerprint path, usually
/// `~/.cache/mesh-llm/benchmark-fingerprint.json`.
/// Falls back to `~/.cache` and then the platform temp directory if needed.
pub fn fingerprint_path() -> PathBuf {
    dirs::cache_dir()
        .or_else(|| dirs::home_dir().map(|home| home.join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("mesh-llm")
        .join("benchmark-fingerprint.json")
}

// Older writers paired results with survey names by index without checking
// the device order. Only single-GPU caches are unambiguous across that change.
#[derive(Deserialize, Serialize)]
struct FingerprintCache<T> {
    #[serde(default)]
    device_order_checked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    device_ids: Option<Vec<String>>,
    #[serde(flatten)]
    fingerprint: T,
}

fn read_cache(path: &Path) -> Option<FingerprintCache<BenchmarkFingerprint>> {
    let content = std::fs::read_to_string(path).ok()?;
    let cached: FingerprintCache<BenchmarkFingerprint> = serde_json::from_str(&content).ok()?;
    (cached.device_order_checked || cached.fingerprint.gpus.len() == 1).then_some(cached)
}

/// Read a measurement without attributing its slots to the current devices.
pub fn load_fingerprint(path: &Path) -> Option<BenchmarkFingerprint> {
    Some(read_cache(path)?.fingerprint)
}

// A PCI slot can receive another card of the same model. Prefer the
// vendor's physical UUID even when the survey uses PCI as its pin selector.
// Only the local cache uses the digest, never the published benchmark.
fn device_id(gpu: &crate::hardware::GpuFacts) -> Option<String> {
    use sha2::{Digest, Sha256};

    let selectors = crate::hardware::pinnable_gpu_stable_ids(std::slice::from_ref(gpu));
    let id = gpu
        .vendor_uuid
        .as_deref()
        .filter(|uuid| !uuid.trim().is_empty())
        .map(|uuid| format!("uuid:{uuid}"))
        .or_else(|| selectors.iter().find(|id| id.starts_with("uuid:")).cloned())
        .or_else(|| selectors.into_iter().find(|id| id.starts_with("pci:")))?;
    Some(hex::encode(Sha256::digest(id.as_bytes())))
}

fn device_ids(hw: &HardwareSurvey) -> Option<Vec<String>> {
    if hw.gpus.is_empty() || hw.gpus.len() != hw.gpu_vram.len() {
        return None;
    }
    let mut ids = Vec::with_capacity(hw.gpus.len());
    for gpu in &hw.gpus {
        let id = device_id(gpu)?;
        if gpu.index != ids.len() || ids.contains(&id) {
            return None;
        }
        ids.push(id);
    }
    Some(ids)
}

/// Match the current device order before assigning per-slot rates. Without
/// stable IDs, only distinct name and memory pairs can prove the order.
pub fn load_fingerprint_for(path: &Path, hw: &HardwareSurvey) -> Option<BenchmarkFingerprint> {
    let cached = read_cache(path)?;
    let fp = cached.fingerprint;
    if !reusable_fingerprint(&fp, hw, unix_secs()) {
        return None;
    }
    if let Some(ids) = cached.device_ids {
        return (device_ids(hw)? == ids).then_some(fp);
    }
    // Refresh a legacy or incomplete cache once a physical identity is
    // available, even on hosts exposing only one GPU at a time.
    if hw.gpus.iter().any(|gpu| device_id(gpu).is_some()) {
        return None;
    }
    let mut seen = std::collections::HashSet::new();
    let unambiguous = fp
        .gpus
        .iter()
        .all(|gpu| seen.insert((&gpu.name, gpu.vram_bytes)));
    unambiguous.then_some(fp)
}

/// Atomically write a `BenchmarkFingerprint` to disk.
/// Uses a `.json.tmp` staging file + rename for crash safety.
/// Logs a warning on failure — never panics.
pub fn save_fingerprint(path: &Path, fp: &BenchmarkFingerprint) {
    if let Err(err) = try_save_fingerprint(path, fp) {
        tracing::warn!("benchmark: failed to persist fingerprint: {err}");
    }
}

pub fn try_save_fingerprint(path: &Path, fp: &BenchmarkFingerprint) -> Result<()> {
    write_cache(path, fp, None)
}

fn write_cache(
    path: &Path,
    fp: &BenchmarkFingerprint,
    device_ids: Option<Vec<String>>,
) -> Result<()> {
    let tmp = path.with_extension("json.tmp");

    std::fs::create_dir_all(path.parent().unwrap_or_else(|| Path::new(".")))
        .with_context(|| format!("failed to create cache dir for {}", path.display()))?;

    let json = serde_json::to_string_pretty(&FingerprintCache {
        device_order_checked: true,
        device_ids,
        fingerprint: fp,
    })
    .context("failed to serialize benchmark fingerprint")?;

    std::fs::write(&tmp, &json)
        .with_context(|| format!("failed to write temporary fingerprint {}", tmp.display()))?;

    // On Windows, `rename` fails if the destination already exists.
    // Remove the destination first there; on Unix the rename stays atomic.
    #[cfg(windows)]
    if path.exists() {
        std::fs::remove_file(path)
            .with_context(|| format!("failed to remove existing fingerprint {}", path.display()))?;
    }

    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| {
            format!(
                "failed to rename fingerprint into place at {}",
                path.display()
            )
        });
    }

    Ok(())
}

/// Determine whether this hardware maps to a benchmark backend.
pub fn detect_benchmark_binary(hw: &HardwareSurvey, _bin_dir: &Path) -> Option<PathBuf> {
    let runner = skippy_gpu_bench::runner_for(
        std::env::consts::OS,
        hw.gpu_count,
        hw.gpu_name.as_deref(),
        hw.is_soc,
    )?;
    resolve_runtime_benchmark_tool(runner.backend).ok()
}

/// Parse raw stdout bytes from a benchmark run into a vec of per-device outputs.
///
/// Expects a JSON array of [`BenchmarkOutput`].  Returns `None` on any parse
/// failure or if the device list is empty.
pub fn parse_benchmark_output(stdout: &[u8]) -> Option<Vec<BenchmarkOutput>> {
    skippy_gpu_bench::parse_benchmark_output(stdout)
}

/// Run a manifest-verified native-runtime benchmark tool and return per-device outputs.
pub fn run_benchmark(binary: &Path, timeout: Duration) -> Option<Vec<BenchmarkOutput>> {
    run_benchmark_subprocess(binary, timeout)
        .map_err(|err| tracing::warn!("benchmark failed: {err:#}"))
        .ok()
}

fn run_backend_for_hardware(
    hw: &HardwareSurvey,
    bin_dir: &Path,
    timeout: Duration,
) -> Result<Vec<BenchmarkOutput>> {
    let runner = detect_benchmark_binary(hw, bin_dir).with_context(|| {
        format!(
            "no supported benchmark backend found for detected GPU platform {:?}",
            hw.gpu_name
        )
    })?;

    run_benchmark_subprocess(&runner, timeout)
}

// Expire after a month even if GPU identity has not changed:
// driver and power settings can change independently of the device.
const FINGERPRINT_MAX_AGE_SECS: u64 = 30 * 24 * 60 * 60;

fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// One validity window for cached, in-memory and announced measurements.
pub fn measurement_is_current(timestamp_secs: u64, now_secs: u64) -> bool {
    timestamp_secs != 0
        && now_secs
            .checked_sub(timestamp_secs)
            .is_some_and(|age| age < FINGERPRINT_MAX_AGE_SECS)
}

fn usable_bandwidth(gpus: &[GpuBandwidth], hw: &HardwareSurvey) -> bool {
    !gpus.is_empty()
        && gpus.len() == usize::from(hw.gpu_count)
        && gpus
            .iter()
            .all(|gpu| gpu.p90_gbps.is_finite() && gpu.p90_gbps > 0.0)
}

/// Validate before pairing measurements with inventory slots. In particular,
/// truncating extra devices can silently assign the wrong speed to a GPU pin.
fn measured_devices(
    hw: &HardwareSurvey,
    outputs: &[BenchmarkOutput],
) -> Result<(Vec<GpuBandwidth>, BenchmarkResult)> {
    let count = usize::from(hw.gpu_count);
    if outputs.len() != count || hw.gpu_vram.len() != count {
        bail!("GPU benchmark device count differs from the hardware survey");
    }
    let (gpus, result) = build_benchmark_result(hw, outputs);
    if !usable_bandwidth(&gpus, hw) {
        bail!("GPU benchmark returned incomplete or invalid bandwidth measurements");
    }
    if count > 1
        && gpus.iter().zip(outputs).any(|(gpu, output)| {
            gpu.name.is_empty() || !gpu.name.eq_ignore_ascii_case(output.device.trim())
        })
    {
        bail!("GPU benchmark device order differs from the hardware survey");
    }
    Ok((gpus, result))
}

fn reusable_fingerprint(
    fingerprint: &BenchmarkFingerprint,
    hw: &HardwareSurvey,
    now_secs: u64,
) -> bool {
    measurement_is_current(fingerprint.timestamp_secs, now_secs)
        && usable_bandwidth(&fingerprint.gpus, hw)
        && !hardware_changed(fingerprint, hw)
}

/// Load a current fingerprint for this hardware, otherwise run the compiled
/// benchmark backend. A failed refresh leaves bandwidth unknown.
///
/// Not `async` — intended for use inside `tokio::task::spawn_blocking`.
pub fn run_or_load(
    hw: &HardwareSurvey,
    bin_dir: &Path,
    timeout: Duration,
) -> Option<BenchmarkResult> {
    let path = fingerprint_path();
    if let Some(cached) = load_fingerprint_for(&path, hw) {
        let result = BenchmarkResult::from_gpus(&cached.gpus, cached.timestamp_secs);
        tracing::info!(
            "Using cached bandwidth fingerprint: {} GPUs",
            result.mem_bandwidth_gbps.len()
        );
        return Some(result);
    }

    tracing::info!("No current bandwidth fingerprint for this hardware, running benchmark");

    let outputs = run_backend_for_hardware(hw, bin_dir, timeout)
        .map_err(|err| tracing::warn!("benchmark failed: {err:#}"))
        .ok()?;

    let (gpus, result) = measured_devices(hw, &outputs)
        .map_err(|err| tracing::warn!("unusable bandwidth measurements: {err}"))
        .ok()?;

    let fingerprint = BenchmarkFingerprint {
        gpus,
        is_soc: hw.is_soc,
        timestamp_secs: result.timestamp_secs,
    };

    if let Err(err) = write_cache(&path, &fingerprint, device_ids(hw)) {
        tracing::warn!("benchmark: failed to persist fingerprint: {err}");
    }
    Some(result)
}

pub fn run_and_save(
    hw: &HardwareSurvey,
    bin_dir: &Path,
    timeout: Duration,
) -> Result<SavedBenchmark> {
    run_and_save_to_path(hw, bin_dir, timeout, &fingerprint_path())
}

fn run_and_save_to_path(
    hw: &HardwareSurvey,
    bin_dir: &Path,
    timeout: Duration,
    path: &Path,
) -> Result<SavedBenchmark> {
    if hw.gpu_count == 0 {
        bail!("no GPUs detected on this node");
    }

    let outputs = run_backend_for_hardware(hw, bin_dir, timeout)?;

    let result = save_result_from_outputs(path, hw, &outputs)?;
    Ok(SavedBenchmark {
        path: path.to_path_buf(),
        result,
    })
}

fn save_result_from_outputs(
    path: &Path,
    hw: &HardwareSurvey,
    outputs: &[BenchmarkOutput],
) -> Result<BenchmarkResult> {
    let (gpus, result) = measured_devices(hw, outputs)?;

    let fingerprint = BenchmarkFingerprint {
        gpus,
        is_soc: hw.is_soc,
        timestamp_secs: result.timestamp_secs,
    };

    write_cache(path, &fingerprint, device_ids(hw))?;
    Ok(result)
}

fn build_benchmark_result(
    hw: &HardwareSurvey,
    outputs: &[BenchmarkOutput],
) -> (Vec<GpuBandwidth>, BenchmarkResult) {
    let hw_names = per_gpu_names(hw);

    let count = outputs
        .len()
        .min(hw.gpu_vram.len())
        .min(if hw_names.is_empty() {
            usize::MAX
        } else {
            hw_names.len()
        });

    let gpus: Vec<GpuBandwidth> = (0..count)
        .map(|i| GpuBandwidth {
            name: hw_names.get(i).cloned().unwrap_or_default(),
            vram_bytes: hw.gpu_vram.get(i).copied().unwrap_or(0),
            p50_gbps: outputs[i].p50_gbps,
            p90_gbps: outputs[i].p90_gbps,
            compute_tflops_fp32: outputs[i].compute_tflops_fp32,
            compute_tflops_fp16: outputs[i].compute_tflops_fp16,
        })
        .collect();

    let result = BenchmarkResult::from_gpus(&gpus, unix_secs());
    (gpus, result)
}
#[cfg(test)]
mod tests;
