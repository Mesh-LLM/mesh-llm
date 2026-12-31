//! Hardware detection via Collector trait pattern.
//! VRAM formula preserved byte-identical from mesh.rs:detect_vram_bytes().

mod default_collector;
#[cfg(any(feature = "skippy-devices", test))]
mod enrichers;
mod parsers;
#[cfg(feature = "synthetic-runtime")]
pub mod simulated;
#[cfg(feature = "skippy-devices")]
mod skippy_devices;
#[cfg(test)]
mod tests;

#[cfg(any(target_os = "macos", test))]
use parsers::macos_metal_gpu_budget;
pub use parsers::*;

#[derive(Default, Debug, Clone, PartialEq, serde::Serialize)]
pub struct GpuFacts {
    pub index: usize,
    pub display_name: String,
    pub backend_device: Option<String>,
    pub vram_bytes: u64,
    pub reserved_bytes: Option<u64>,
    pub mem_bandwidth_gbps: Option<f64>,
    pub compute_tflops_fp32: Option<f64>,
    pub compute_tflops_fp16: Option<f64>,
    pub unified_memory: bool,
    pub stable_id: Option<String>,
    pub pci_bdf: Option<String>,
    pub vendor_uuid: Option<String>,
    pub metal_registry_id: Option<String>,
    pub dxgi_luid: Option<String>,
    pub pnp_instance_id: Option<String>,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct VulkanGpuFacts {
    pub index: usize,
    pub display_name: String,
    pub device_type: String,
    pub vendor_id: Option<String>,
    pub device_id: Option<String>,
    pub device_uuid: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinnedGpuResolverError {
    MissingConfiguredId {
        available_pinnable_ids: Vec<String>,
    },
    NonPinnableConfiguredId {
        configured_id: String,
        available_pinnable_ids: Vec<String>,
    },
    NoPinnableGpus {
        configured_id: String,
        available_pinnable_ids: Vec<String>,
    },
    NoMatch {
        configured_id: String,
        available_pinnable_ids: Vec<String>,
    },
    AmbiguousMatch {
        configured_id: String,
        available_pinnable_ids: Vec<String>,
        match_indexes: Vec<usize>,
    },
}

impl std::fmt::Display for PinnedGpuResolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingConfiguredId {
                available_pinnable_ids,
            } => write!(
                f,
                "missing configured gpu_id; available pinnable GPU IDs: {}",
                format_pinnable_gpu_ids(available_pinnable_ids)
            ),
            Self::NonPinnableConfiguredId {
                configured_id,
                available_pinnable_ids,
            } => write!(
                f,
                "configured gpu_id '{}' is not pinnable; available pinnable GPU IDs: {}",
                configured_id,
                format_pinnable_gpu_ids(available_pinnable_ids)
            ),
            Self::NoPinnableGpus {
                configured_id,
                available_pinnable_ids,
            } => write!(
                f,
                "configured gpu_id '{}' could not be resolved because this host has no pinnable GPUs; available pinnable GPU IDs: {}",
                configured_id,
                format_pinnable_gpu_ids(available_pinnable_ids)
            ),
            Self::NoMatch {
                configured_id,
                available_pinnable_ids,
            } => write!(
                f,
                "configured gpu_id '{}' did not match any available pinnable GPU; available pinnable GPU IDs: {}",
                configured_id,
                format_pinnable_gpu_ids(available_pinnable_ids)
            ),
            Self::AmbiguousMatch {
                configured_id,
                available_pinnable_ids,
                match_indexes,
            } => write!(
                f,
                "configured gpu_id '{}' matched multiple GPUs at indexes {:?}; available pinnable GPU IDs: {}",
                configured_id,
                match_indexes,
                format_pinnable_gpu_ids(available_pinnable_ids)
            ),
        }
    }
}

impl std::error::Error for PinnedGpuResolverError {}

#[derive(Default, Debug, Clone, PartialEq, serde::Serialize)]
pub struct HardwareSurvey {
    pub vram_bytes: u64,
    /// GPU name as reported by the OS/driver (e.g. Metal, nvidia-smi, ROCm).
    /// Best-effort and OS-reported, not an independently verified measurement.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
    /// Collection mechanism behind `gpu_name`. A source, not a verification —
    /// it names which probe produced the string, not that the string is a
    /// confirmed-accurate GPU identifier. `None` when no source is available
    /// for `gpu_name`. Note this is not the same as `gpu_name` being `None`:
    /// `hydrate_gpu_facts_with_identities` backfills placeholder `"GPU N"`
    /// names with no naming probe behind them, tagged `GpuNameSource::Unknown`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_name_source: Option<GpuNameSource>,
    pub gpu_count: u8,
    pub hostname: Option<String>,
    pub is_soc: bool,
    /// Per-GPU VRAM in bytes, same order as gpu_name list.
    /// Unified-memory SoCs report a single entry.
    pub gpu_vram: Vec<u64>,
    /// Per-GPU reserved or otherwise unavailable bytes when the platform
    /// reports a true reserved/unavailable value. Do not populate this from
    /// live used-memory counters.
    pub gpu_reserved: Vec<Option<u64>>,
    /// Per-GPU facts in device-enumeration order.
    pub gpus: Vec<GpuFacts>,
    /// Total system RAM in bytes when the platform reports it. Informational:
    /// it feeds the itemized capacity announcement, never a budget.
    pub system_ram_bytes: Option<u64>,
    /// Portion of `vram_bytes` that system RAM backs rather than accelerator
    /// memory: the RAM-offload credit on discrete-GPU hosts, the whole budget
    /// on CPU-only hosts, zero on unified-memory hosts. Derived once in
    /// `query` so every collector path reports it the same way.
    pub ram_offload_bytes: u64,
}

/// Where a `HardwareSurvey.gpu_name` value came from. Each variant names a
/// collection mechanism, not a claim that the resulting string is a verified
/// GPU identifier.
///
/// `HardwareSurvey` and `GpuFacts` are serialize-only (`serde::Serialize`).
/// This enum therefore derives only `Serialize` — a `Deserialize` impl would
/// be unreachable through any serializable struct and is omitted to avoid a
/// dead, untestable code path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuNameSource {
    /// A Metal device name from `MTLDevice.name` (macOS). Assigned when the
    /// native-runtime backend reports a device whose backend name starts with
    /// `"MTL"`, or when `MTLCreateSystemDefaultDevice` is queried directly
    /// via the DefaultCollector macOS path. On switchable-graphics Macs the
    /// default device is a moment-in-time fact: it can differ between
    /// collections as the OS switches GPUs. Best-effort, OS-reported, not a
    /// verified GPU identifier.
    MetalDefaultDevice,
    /// macOS `sysctl -n machdep.cpu.brand_string`, used before upstream
    /// commit 6e16b84a2 (`fix(system): report the real macOS GPU name`).
    /// **Not assigned by new collections.** Kept in the vocabulary so that
    /// consumers reading surveys recorded before 6e16b84a2 can deserialise
    /// the field; it will never appear in a freshly collected survey.
    /// (`HardwareSurvey` has no `Deserialize` impl today, so this variant
    /// is currently write-only; it is preserved for when a `Deserialize` impl
    /// is added rather than forcing a breaking vocabulary change at that point.)
    CpuBrandString,
    /// The skippy native-runtime's backend device enumeration reporting a
    /// non-Metal accelerator (CUDA, ROCm, Vulkan, SYCL, ...). Names whichever
    /// accelerator the loaded runtime enumerated; does not by itself say
    /// which of those backends answered.
    NativeRuntimeDevice,
    /// `nvidia-smi --query-gpu=name` output.
    NvidiaSmi,
    /// `rocm-smi --showproductname` output.
    RocmSmi,
    /// `xpu-smi discovery` JSON output (Intel GPUs).
    XpuSmi,
    /// Windows `Win32_VideoController` CIM/WMI query (`Name` field).
    WindowsVideoController,
    /// A device-tree model string read from sysfs
    /// (`/sys/firmware/devicetree/base/model`), used on Tegra/Jetson boards.
    Sysfs,
    /// A name is present but was not produced by any naming probe above —
    /// e.g. a placeholder ("GPU 0") backfilled from GPU count/VRAM data
    /// alone. Never treat this as identifying real hardware.
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    GpuName,
    VramBytes,
    GpuCount,
    Hostname,
    IsSoc,
    GpuFacts,
}

pub trait Collector {
    fn collect(&self, metrics: &[Metric]) -> HardwareSurvey;
}

struct DefaultCollector;

#[cfg(all(
    target_os = "linux",
    any(
        not(feature = "skippy-devices"),
        feature = "dynamic-native-runtime",
        test
    )
))]
struct TegraCollector;

/// Reads the host name from the kernel instead of running `hostname`, which
/// minimal systems (containers, sandboxed services) don't always have on `PATH`.
#[cfg(unix)]
fn detect_hostname() -> Option<String> {
    let mut bytes = [0_u8; 256];
    // SAFETY: bytes is writable for the exact length passed to libc.
    if unsafe { libc::gethostname(bytes.as_mut_ptr().cast(), bytes.len()) } != 0 {
        return None;
    }
    let end = bytes.iter().position(|byte| *byte == 0)?;
    parse_hostname(std::str::from_utf8(&bytes[..end]).ok()?)
}

#[cfg(windows)]
fn detect_hostname() -> Option<String> {
    use windows_sys::Win32::System::SystemInformation::{
        ComputerNameDnsHostname, GetComputerNameExW,
    };

    if std::env::var_os("_CLUSTER_NETWORK_NAME_").is_some() {
        return detect_hostname_from_command();
    }

    let mut buffer = [0_u16; 256];
    let mut size = u32::try_from(buffer.len()).ok()?;
    // SAFETY: buffer is writable for the exact capacity passed to the API.
    if unsafe { GetComputerNameExW(ComputerNameDnsHostname, buffer.as_mut_ptr(), &mut size) } == 0 {
        return None;
    }
    let size = usize::try_from(size).ok()?;
    let name = String::from_utf16(buffer.get(..size)?).ok()?;
    parse_hostname(&name)
}

#[cfg(not(unix))]
fn detect_hostname_from_command() -> Option<String> {
    let out =
        skippy_hardware_profile::probe::output(&mut std::process::Command::new("hostname")).ok()?;
    if !out.status.success() {
        return None;
    }
    parse_hostname(std::str::from_utf8(&out.stdout).ok()?)
}

#[cfg(not(any(unix, windows)))]
fn detect_hostname() -> Option<String> {
    detect_hostname_from_command()
}

#[cfg(target_os = "linux")]
fn read_system_ram_bytes() -> u64 {
    (|| -> Option<u64> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in meminfo.lines() {
            if line.starts_with("MemTotal:") {
                let kb = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    })()
    .unwrap_or(0)
}

#[cfg(all(target_os = "windows", any(feature = "skippy-devices", test)))]
fn read_system_ram_bytes() -> u64 {
    read_windows_total_ram_bytes().unwrap_or(0)
}

// Read only by `survey_system_ram`.
#[cfg(all(target_os = "macos", any(feature = "skippy-devices", test)))]
fn read_system_ram_bytes() -> u64 {
    let mut bytes: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a 64-bit integer; the output buffer and its
    // length describe `bytes`, and no new value is passed.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if status == 0 && len == std::mem::size_of::<u64>() {
        bytes
    } else {
        0
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows", target_os = "macos"),
    any(feature = "skippy-devices", feature = "synthetic-runtime", test)
))]
fn apply_cpu_only_runtime_budget(
    survey: &mut HardwareSurvey,
    metrics: &[Metric],
    system_ram: impl FnOnce() -> u64,
) {
    if !metrics.contains(&Metric::VramBytes) {
        return;
    }
    let system_ram = system_ram();
    if system_ram > 0 {
        survey.system_ram_bytes = Some(system_ram);
        survey.vram_bytes = (system_ram as f64 * 0.75) as u64;
    }
}

#[cfg(all(
    target_os = "linux",
    any(
        not(feature = "skippy-devices"),
        feature = "dynamic-native-runtime",
        test
    )
))]
fn try_tegrastats_ram() -> Option<u64> {
    let output =
        skippy_hardware_profile::probe::first_line(&mut std::process::Command::new("tegrastats"))
            .ok()?;
    parse_tegrastats_ram(std::str::from_utf8(&output).ok()?)
}

/// Windows PowerShell from the system directory, not from `PATH`: a node
/// started as a service or a scheduled task can run with a `PATH` that does
/// not reach System32, and a bare `powershell` then fails to start.
#[cfg(all(
    target_os = "windows",
    any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")
))]
fn windows_powershell_path() -> Option<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

    let mut directory = vec![0u16; 32_768];
    let capacity = u32::try_from(directory.len()).ok()?;
    // SAFETY: the buffer is writable and holds `capacity` UTF-16 code units.
    let length = unsafe { GetSystemDirectoryW(directory.as_mut_ptr(), capacity) };
    let length = usize::try_from(length).ok()?;
    if length == 0 || length >= directory.len() {
        return None;
    }
    let directory = std::ffi::OsString::from_wide(&directory[..length]);
    Some(
        std::path::PathBuf::from(directory)
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe"),
    )
}

#[cfg(all(
    target_os = "windows",
    any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")
))]
fn powershell_output(script: &str) -> Option<String> {
    let output = skippy_hardware_profile::probe::output(
        std::process::Command::new(windows_powershell_path()?).args([
            "-NoProfile",
            "-Command",
            script,
        ]),
    )
    .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

/// Physical memory the OS can use, the same figure CIM reports as
/// `Win32_ComputerSystem.TotalPhysicalMemory`, read without starting a
/// process.
#[cfg(target_os = "windows")]
fn read_windows_total_ram_bytes() -> Option<u64> {
    windows_memory_status()
        .map(|status| status.ullTotalPhys)
        .filter(|bytes| *bytes > 0)
}

/// Per-GPU VRAM in adapter order.
///
/// Adapters that report no VRAM (virtual and headless displays commonly report
/// none) keep a zero entry so this stays index-aligned with the adapter name
/// list that `hydrate_gpu_facts_with_identities` indexes into. Dropping those
/// entries shifts every later adapter's VRAM onto the wrong device.
#[cfg(any(
    all(
        target_os = "windows",
        any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")
    ),
    test
))]
fn windows_per_gpu_vram(controllers: &[(String, u64)]) -> Vec<u64> {
    controllers.iter().map(|(_, ram)| *ram).collect()
}

/// Pair each adapter with its 64-bit memory size, matched by name.
///
/// The registry enumerates adapters in its own order, which is not the CIM
/// order, so pairing by position would move one card's memory onto another.
/// That is the misalignment #1163 fixed for `AdapterRAM` and it must not come
/// back here. Identical cards share a name, so equal names are consumed in
/// order. An adapter with no usable entry keeps whatever CIM reported.
#[cfg(any(
    all(
        target_os = "windows",
        any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")
    ),
    test
))]
fn merge_adapter_memory(
    controllers: &[(String, u64)],
    adapter_memory: &[(String, u64)],
) -> Vec<(String, u64)> {
    let mut taken = vec![false; adapter_memory.len()];
    let mut merged = Vec::with_capacity(controllers.len());
    for (name, adapter_ram) in controllers {
        let mut bytes = *adapter_ram;
        for (index, (candidate, candidate_bytes)) in adapter_memory.iter().enumerate() {
            if taken[index] || *candidate_bytes == 0 || candidate != name {
                continue;
            }
            taken[index] = true;
            bytes = *candidate_bytes;
            break;
        }
        merged.push((name.clone(), bytes));
    }
    merged
}

/// Per-adapter `HardwareInformation.qwMemorySize` from the display class key.
///
/// The script ends with an explicit `exit 0`. PowerShell propagates the last
/// statement s $? as its exit code, and reading a class subkey that does not
/// carry the property leaves it false even under `-ErrorAction SilentlyContinue`,
/// which would make `powershell_output` discard a perfectly good JSON body. An
/// adapter without an entry is an ordinary outcome here, not a failure.
#[cfg(all(
    target_os = "windows",
    any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")
))]
fn read_windows_adapter_memory() -> Vec<(String, u64)> {
    let Some(output) = powershell_output(
        r"Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' -ErrorAction SilentlyContinue | ForEach-Object { $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue; $q = $p.'HardwareInformation.qwMemorySize'; if ($q) { [pscustomobject]@{ Name = $p.DriverDesc; Bytes = [uint64]$q } } } | ConvertTo-Json -Compress; exit 0",
    ) else {
        return Vec::new();
    };
    parse_windows_adapter_memory_json(&output)
}

/// Only the Windows survey in `default_collector.rs` reads the adapters, and
/// it is compiled out when `skippy-devices` supplies the devices without the
/// dynamic runtime, so these helpers follow its `cfg`.
#[cfg(all(
    target_os = "windows",
    any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")
))]
fn read_windows_video_controllers() -> Vec<(String, u64)> {
    let Some(output) = powershell_output(
        "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
    ) else {
        return Vec::new();
    };
    let controllers = parse_windows_video_controller_json(&output);
    merge_adapter_memory(&controllers, &read_windows_adapter_memory())
}

/// Owns an Objective-C object retained via the "create rule" (e.g.
/// `MTLCreateSystemDefaultDevice`, `NS_RETURNS_RETAINED`) and releases it on
/// drop, so every return path -- including early `?`/null-check returns --
/// balances the retain instead of leaking the object.
#[cfg(target_os = "macos")]
struct RetainedObjcObject(*mut std::ffi::c_void);

#[cfg(target_os = "macos")]
impl Drop for RetainedObjcObject {
    /// Releases the retained object, balancing the "create rule" retain.
    fn drop(&mut self) {
        if self.0.is_null() {
            return;
        }
        #[link(name = "objc")]
        unsafe extern "C" {
            fn objc_release(obj: *mut std::ffi::c_void);
        }
        unsafe { objc_release(self.0) };
    }
}

/// Sends an argument-less Objective-C message and returns the raw result.
#[cfg(target_os = "macos")]
unsafe fn msg_send(receiver: *mut std::ffi::c_void, selector: &std::ffi::CStr) -> usize {
    use std::ffi::{c_char, c_void};

    #[link(name = "objc")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend(receiver: *mut c_void, selector: *mut c_void, ...) -> usize;
    }

    unsafe { objc_msgSend(receiver, sel_registerName(selector.as_ptr())) }
}

/// Runs `query` against the Metal device the survey describes.
///
/// That is the system default device. When `MTLCreateSystemDefaultDevice`
/// returns nil -- as it does on macOS 14 in a command-line process that has
/// not loaded CoreGraphics -- it is the first device `MTLCopyAllDevices`
/// lists instead. That list is unordered, so on a multi-GPU Mac it may not be
/// the device the system would pick; Apple Silicon has one GPU, so there the
/// two agree. Without the fallback the survey reported no GPU at all.
#[cfg(target_os = "macos")]
fn with_metal_device<T>(query: impl FnOnce(*mut std::ffi::c_void) -> Option<T>) -> Option<T> {
    use std::ffi::c_void;

    type CreateFn = unsafe extern "C" fn() -> *mut c_void;

    unsafe {
        let metal =
            libloading::Library::new("/System/Library/Frameworks/Metal.framework/Versions/A/Metal")
                .ok()?;
        let default_device = RetainedObjcObject(metal
            .get::<CreateFn>(b"MTLCreateSystemDefaultDevice")
            .ok()?());
        if !default_device.0.is_null() {
            return query(default_device.0);
        }
        // The array owns its devices, so the first one stays valid while `devices` lives.
        let devices = RetainedObjcObject(metal.get::<CreateFn>(b"MTLCopyAllDevices").ok()?());
        if devices.0.is_null() {
            return None;
        }
        let first = msg_send(devices.0, c"firstObject") as *mut c_void;
        if first.is_null() { None } else { query(first) }
    }
}

/// Queries the Metal-recommended working-set size in bytes for the survey's
/// device (see `with_metal_device`) — best-effort, OS-reported, not a
/// verified measurement.
#[cfg(target_os = "macos")]
fn query_metal_recommended_working_set_bytes() -> Option<u64> {
    with_metal_device(|device| {
        let bytes = unsafe { msg_send(device, c"recommendedMaxWorkingSetSize") } as u64;
        (bytes > 0).then_some(bytes)
    })
}

/// Queries the GPU name as reported by the OS via `MTLDevice.name` (e.g.
/// "Apple M4 Max" or "AMD Radeon Pro 5500M") for the survey's device (see
/// `with_metal_device`) — best-effort, not a verified measurement, but
/// sourced from the GPU device rather than the CPU.
#[cfg(target_os = "macos")]
#[cfg_attr(
    all(feature = "skippy-devices", not(feature = "dynamic-native-runtime")),
    allow(dead_code)
)]
fn query_metal_device_name() -> Option<String> {
    use std::ffi::{CStr, c_char, c_void};

    with_metal_device(|device| unsafe {
        let name = msg_send(device, c"name") as *mut c_void;
        if name.is_null() {
            return None;
        }
        let utf8 = msg_send(name, c"UTF8String") as *const c_char;
        (!utf8.is_null()).then(|| CStr::from_ptr(utf8).to_string_lossy().into_owned())
    })
}

#[cfg(feature = "skippy-devices")]
fn apply_skippy_backend_devices_to_survey(survey: &mut HardwareSurvey, metrics: &[Metric]) -> bool {
    let wants_gpu_data = metrics.contains(&Metric::GpuName)
        || metrics.contains(&Metric::GpuCount)
        || metrics.contains(&Metric::VramBytes)
        || metrics.contains(&Metric::GpuFacts)
        || metrics.contains(&Metric::IsSoc);
    if !wants_gpu_data {
        return false;
    }
    #[cfg(feature = "dynamic-native-runtime")]
    if !skippy_runtime::native_runtime_loaded() {
        return false;
    }

    apply_gpu_probe_outcome_to_survey(
        survey,
        metrics,
        skippy_devices::gpu_facts(),
        survey_system_ram,
        survey_igpu_memory_ceiling,
    )
}

/// System RAM the survey may credit (CPU-only budgets and the discrete-GPU
/// RAM-offload credit). Real read on Linux, Windows and macOS; zero
/// elsewhere, which leaves those platforms' VRAM budgets untouched.
#[cfg(any(feature = "skippy-devices", test))]
// Its only caller is the feature-gated `skippy_devices` probe.
#[cfg_attr(all(test, not(feature = "skippy-devices")), allow(dead_code))]
fn survey_system_ram() -> u64 {
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    {
        read_system_ram_bytes()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        0
    }
}

/// The most memory an integrated GPU outside Metal can get: what the BIOS set
/// aside as its dedicated memory, which the OS never sees, plus the system RAM
/// the OS could hand out right now. Read on Linux and Windows; `None`
/// elsewhere, and when free RAM can't be read, leaves the budget as the device
/// reported it. An unreadable dedicated size counts as none, which keeps the
/// pre-dedicated behavior: the budget is the free RAM.
#[cfg(feature = "skippy-devices")]
fn survey_igpu_memory_ceiling() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        igpu_memory_ceiling(
            read_available_ram_bytes(),
            read_dedicated_graphics_memory_bytes(),
        )
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Dedicated memory plus free RAM, or `None` when free RAM is unknown.
#[cfg(any(
    all(
        any(target_os = "linux", target_os = "windows"),
        feature = "skippy-devices"
    ),
    test
))]
fn igpu_memory_ceiling(available: Option<u64>, dedicated: Option<u64>) -> Option<u64> {
    Some(available?.saturating_add(dedicated.unwrap_or(0)))
}

#[cfg(all(target_os = "linux", any(feature = "skippy-devices", test)))]
fn read_available_ram_bytes() -> Option<u64> {
    parse_meminfo_available(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// `MemAvailable` from `/proc/meminfo`, in bytes: the kernel's estimate of
/// what new allocations can get without swapping, page cache included.
#[cfg(any(all(target_os = "linux", feature = "skippy-devices"), test))]
fn parse_meminfo_available(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let kb = line
            .strip_prefix("MemAvailable:")?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?;
        kb.checked_mul(1024)
    })
}

/// Memory the BIOS reserved as dedicated graphics memory on an amdgpu
/// integrated GPU (AMD's UMA frame buffer or Variable Graphics Memory): the
/// amdgpu driver reports it as the card's VRAM. On a host whose memory-bearing
/// GPUs are all integrated, which is the only place the ceiling applies, those
/// cards are the iGPU. `None` when no card reports it (Intel, NVIDIA's DGX Spark
/// and Jetson).
#[cfg(all(target_os = "linux", any(feature = "skippy-devices", test)))]
fn read_dedicated_graphics_memory_bytes() -> Option<u64> {
    let mut total: Option<u64> = None;
    for entry in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // `card0` is a device, `card0-DP-1` one of its connectors.
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path().join("device/mem_info_vram_total"))
        else {
            continue;
        };
        if let Ok(bytes) = text.trim().parse::<u64>() {
            total = Some(total.unwrap_or(0).saturating_add(bytes));
        }
    }
    total
}

#[cfg(target_os = "windows")]
fn windows_memory_status() -> Option<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX>
{
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    // SAFETY: MEMORYSTATUSEX only holds integers, so all zeroes is a valid
    // value.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = u32::try_from(std::mem::size_of::<MEMORYSTATUSEX>()).ok()?;
    // SAFETY: `status` is writable and `dwLength` gives its size, as the API
    // requires.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return None;
    }
    Some(status)
}

#[cfg(all(target_os = "windows", any(feature = "skippy-devices", test)))]
fn read_available_ram_bytes() -> Option<u64> {
    windows_memory_status().map(|status| status.ullAvailPhys)
}

/// Memory installed in the machine that Windows doesn't see: what the
/// firmware keeps back, chiefly an integrated GPU's dedicated memory (512 MiB
/// of UMA on a Radeon 780M laptop, 96 GB on a Strix Halo set that way). It
/// also holds a few hundred MiB of firmware reservations, which errs toward a
/// slightly larger ceiling.
#[cfg(all(target_os = "windows", any(feature = "skippy-devices", test)))]
fn read_dedicated_graphics_memory_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::GetPhysicallyInstalledSystemMemory;

    let mut installed_kib = 0_u64;
    // SAFETY: the API writes one u64 through the pointer it is given.
    if unsafe { GetPhysicallyInstalledSystemMemory(&mut installed_kib) } == 0 {
        return None;
    }
    let visible = windows_memory_status()?.ullTotalPhys;
    Some(installed_kib.saturating_mul(1024).saturating_sub(visible))
}

/// Applies a GPU probe outcome to the survey. The real probe (skippy device
/// enumeration, /proc/meminfo, the Windows CIM query) stays in the callers so
/// this decision can be exercised with injected values on every platform.
/// The system RAM closure feeds the CPU-only fallback branches, the
/// informational `system_ram_bytes` of every GPU survey and the discrete-GPU
/// RAM-offload credit; it runs whenever VramBytes is requested and never
/// otherwise, so probes that skip VramBytes never pay for it. A
/// unified-memory survey records the reading but never credits it. Platform
/// gating lives in the production RAM source (`survey_system_ram`), which
/// keeps this seam platform-pure. The memory ceiling closure runs only
/// for a unified-memory survey outside Metal that requests VramBytes or
/// GpuFacts: it caps the budget and each integrated GPU's facts there (see the
/// comment at its use).
#[cfg(any(feature = "skippy-devices", feature = "synthetic-runtime", test))]
fn apply_gpu_probe_outcome_to_survey<E>(
    survey: &mut HardwareSurvey,
    metrics: &[Metric],
    probe: Result<Vec<GpuFacts>, E>,
    system_ram: impl FnOnce() -> u64,
    memory_ceiling: impl FnOnce() -> Option<u64>,
) -> bool {
    let mut gpus = match probe {
        Ok(gpus) => gpus,
        Err(_) => {
            #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
            apply_cpu_only_runtime_budget(survey, metrics, system_ram);
            return true;
        }
    };
    if gpus.is_empty() {
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        apply_cpu_only_runtime_budget(survey, metrics, system_ram);
        return true;
    }

    if metrics.contains(&Metric::GpuName) {
        let names: Vec<String> = gpus.iter().map(|gpu| gpu.display_name.clone()).collect();
        // Derive the source from the actual backend device names the
        // runtime reported, not from the target OS: a macOS host running
        // MoltenVK/Vulkan stamps non-MTL device names and must not be
        // labelled MetalDefaultDevice.
        let is_metal = gpus.iter().any(is_metal_device);
        let name = summarize_gpu_name(&names);
        let source = if is_metal {
            GpuNameSource::MetalDefaultDevice
        } else {
            GpuNameSource::NativeRuntimeDevice
        };
        survey.gpu_name_source = name.is_some().then_some(source);
        survey.gpu_name = name;
    }
    if metrics.contains(&Metric::GpuCount) {
        survey.gpu_count = u8::try_from(gpus.len()).unwrap_or(u8::MAX);
    }
    // Decided from the probe itself, not from the requested metrics: a
    // VramBytes-only query must still route unified memory through the
    // reserved-bytes path instead of crediting system RAM as offload.
    // An iGPU beside a discrete GPU neither makes the host unified nor adds
    // to its device memory: see `memory_bearing_gpus`.
    let unified_memory = memory_bearing_gpus(&gpus).any(|gpu| gpu.unified_memory);
    if metrics.contains(&Metric::IsSoc) {
        survey.is_soc = unified_memory;
    }
    // Outside Metal, an integrated GPU reports everything it may map as its
    // memory (every Vulkan heap on an AMD APU), yet beyond what the BIOS set
    // aside for it that is system RAM the OS and other processes already use:
    // planning against it overcommits the machine before the KV cache is even
    // allocated. So its memory is capped at its dedicated memory plus the RAM
    // the OS can still hand out, read once at survey time. The cap reaches
    // both the budget and the GPU's own facts, which a pinned target plans
    // against. Metal's working set is already such a bound.
    let ceiling = if unified_memory
        && !memory_bearing_gpus(&gpus).any(is_metal_device)
        && (metrics.contains(&Metric::VramBytes) || metrics.contains(&Metric::GpuFacts))
    {
        memory_ceiling()
    } else {
        None
    };
    if metrics.contains(&Metric::VramBytes) {
        // Index-aligned with the facts, so every GPU keeps its entry: the
        // figure the device reported, before the cap.
        survey.gpu_vram = gpus.iter().map(|gpu| gpu.vram_bytes).collect();
        survey.gpu_reserved = gpus.iter().map(|gpu| gpu.reserved_bytes).collect();
        let vram: u64 = memory_bearing_gpus(&gpus).map(|gpu| gpu.vram_bytes).sum();
        // The RAM reading is recorded on every host as an informational
        // item; only the discrete branch turns it into an offload credit.
        let system_ram = system_ram();
        if system_ram > 0 {
            survey.system_ram_bytes = Some(system_ram);
        }
        if unified_memory {
            let reserved: u64 = survey.gpu_reserved.iter().flatten().copied().sum();
            let budget = vram.saturating_sub(reserved);
            survey.vram_bytes = ceiling.map_or(budget, |ceiling| budget.min(ceiling));
        } else {
            let ram_offload = system_ram.saturating_sub(vram);
            survey.vram_bytes = vram + (ram_offload as f64 * 0.90) as u64;
        }
    }
    if metrics.contains(&Metric::GpuFacts) {
        if let Some(ceiling) = ceiling {
            for gpu in gpus.iter_mut().filter(|gpu| gpu.unified_memory) {
                gpu.vram_bytes = gpu.vram_bytes.min(ceiling);
            }
        }
        survey.gpus = gpus;
    }

    true
}

/// Whether the runtime reached this GPU through Metal, judged from the
/// backend device name rather than the target OS: MoltenVK on macOS stamps
/// non-MTL names.
#[cfg(any(feature = "skippy-devices", feature = "synthetic-runtime", test))]
fn is_metal_device(gpu: &GpuFacts) -> bool {
    gpu.backend_device
        .as_deref()
        .is_some_and(|device| device.starts_with("MTL"))
}

/// Read the Tegra/Jetson model name from `model_path` and record it (with its
/// `Sysfs` source) on `survey`. Leaves both `gpu_name` and `gpu_name_source`
/// untouched when the path is absent or unparseable — never a guessed source
/// for a name that was not actually read. Split out from `collect` so the path
/// can be driven deterministically in tests rather than depending on host
/// filesystem state.
#[cfg(all(
    target_os = "linux",
    any(
        not(feature = "skippy-devices"),
        feature = "dynamic-native-runtime",
        test
    )
))]
fn tegra_gpu_name_from_model_path(survey: &mut HardwareSurvey, model_path: &std::path::Path) {
    let name = std::fs::read_to_string(model_path)
        .ok()
        .and_then(|model| parse_tegra_model_name(&model));
    survey.gpu_name_source = name.is_some().then_some(GpuNameSource::Sysfs);
    survey.gpu_name = name;
}

#[cfg(all(
    target_os = "linux",
    any(
        not(feature = "skippy-devices"),
        feature = "dynamic-native-runtime",
        test
    )
))]
impl Collector for TegraCollector {
    fn collect(&self, metrics: &[Metric]) -> HardwareSurvey {
        let mut survey = HardwareSurvey::default();

        if metrics.contains(&Metric::IsSoc) {
            survey.is_soc = true;
        }

        if metrics.contains(&Metric::GpuName) {
            tegra_gpu_name_from_model_path(
                &mut survey,
                std::path::Path::new("/sys/firmware/devicetree/base/model"),
            );
        }

        if metrics.contains(&Metric::VramBytes) {
            let total_ram = (|| -> Option<u64> {
                let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
                for line in meminfo.lines() {
                    if line.starts_with("MemTotal:") {
                        let kb = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
                        return Some(kb * 1024);
                    }
                }
                None
            })()
            .or_else(try_tegrastats_ram);
            if let Some(ram) = total_ram {
                survey.system_ram_bytes = Some(ram);
                survey.vram_bytes = (ram as f64 * 0.90) as u64;
                survey.gpu_vram = vec![ram];
            }
        }

        if metrics.contains(&Metric::GpuCount) {
            survey.gpu_count = 1;
        }

        survey
    }
}

#[cfg(target_os = "macos")]
fn detect_collector_impl() -> Box<dyn Collector> {
    Box::new(DefaultCollector)
}

#[cfg(all(
    target_os = "linux",
    feature = "skippy-devices",
    not(feature = "dynamic-native-runtime")
))]
fn detect_collector_impl() -> Box<dyn Collector> {
    Box::new(DefaultCollector)
}

#[cfg(all(
    target_os = "linux",
    any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")
))]
fn detect_collector_impl() -> Box<dyn Collector> {
    if is_tegra_host() {
        return Box::new(TegraCollector);
    }
    Box::new(DefaultCollector)
}

#[cfg(all(
    target_os = "linux",
    any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")
))]
fn is_tegra_host() -> bool {
    if !cfg!(target_arch = "aarch64") {
        return false;
    }
    match std::fs::read_to_string("/proc/device-tree/compatible") {
        Ok(compat) => is_tegra(&compat),
        Err(_) => false,
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn detect_collector_impl() -> Box<dyn Collector> {
    Box::new(DefaultCollector)
}

fn detect_collector_with_origin() -> (Box<dyn Collector>, bool) {
    #[cfg(feature = "synthetic-runtime")]
    if let Some(simulated_collector) = simulated::collector() {
        return (simulated_collector, true);
    }
    (detect_collector_impl(), false)
}

#[cfg(test)]
fn detect_collector() -> Box<dyn Collector> {
    detect_collector_with_origin().0
}

#[cfg(any(
    not(feature = "skippy-devices"),
    feature = "dynamic-native-runtime",
    test
))]
fn backend_device_for_name(name: &str, index: usize, is_soc: bool) -> Option<String> {
    backend_device_for_name_for_platform(name, index, is_soc, cfg!(target_os = "macos"))
}

#[cfg(any(
    not(feature = "skippy-devices"),
    feature = "dynamic-native-runtime",
    test
))]
fn backend_device_for_name_for_platform(
    name: &str,
    index: usize,
    is_soc: bool,
    soc_backend_is_metal: bool,
) -> Option<String> {
    if soc_backend_is_metal && is_soc {
        return Some(format!("MTL{index}"));
    }
    let upper = name.to_ascii_uppercase();
    if upper.contains("NVIDIA")
        || (is_soc
            && (upper.contains("JETSON")
                || upper.contains("TEGRA")
                || upper.contains("NVGPU")
                || upper.contains("ORIN")))
    {
        Some(format!("CUDA{index}"))
    } else if upper.contains("AMD")
        || upper.contains("RADEON")
        || upper.contains("INSTINCT")
        || is_bare_instinct_model(&upper)
    {
        Some(format!("ROCm{index}"))
    } else {
        None
    }
}

/// An AMD Instinct model reported without its brand, such as `MI300X`. A bare
/// "MI" prefix is not enough: Windows names its VM and driverless adapters
/// "Microsoft Hyper-V Video" and "Microsoft Basic Display Adapter".
#[cfg(any(
    not(feature = "skippy-devices"),
    feature = "dynamic-native-runtime",
    test
))]
fn is_bare_instinct_model(upper: &str) -> bool {
    upper
        .strip_prefix("MI")
        .and_then(|rest| rest.bytes().next())
        .is_some_and(|byte| byte.is_ascii_digit())
}

#[cfg(all(
    any(
        not(feature = "skippy-devices"),
        feature = "dynamic-native-runtime",
        test
    ),
    any(target_os = "linux", target_os = "windows")
))]
fn detect_nvidia_identities() -> Vec<(Option<String>, Option<String>)> {
    let out = match skippy_hardware_profile::probe::output(
        std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=pci.bus_id,uuid", "--format=csv,noheader"]),
    ) {
        Ok(out) if out.status.success() => out,
        _ => return Vec::new(),
    };
    let Ok(stdout) = String::from_utf8(out.stdout) else {
        return Vec::new();
    };
    parse_nvidia_gpu_identity(&stdout)
}

#[cfg(all(
    any(
        not(feature = "skippy-devices"),
        feature = "dynamic-native-runtime",
        test
    ),
    not(any(target_os = "linux", target_os = "windows"))
))]
fn detect_nvidia_identities() -> Vec<(Option<String>, Option<String>)> {
    Vec::new()
}

#[cfg(any(
    not(feature = "skippy-devices"),
    feature = "dynamic-native-runtime",
    test
))]
fn inferred_gpu_name_count(name: Option<&str>) -> usize {
    let Some(name) = name.map(str::trim).filter(|name| !name.is_empty()) else {
        return 0;
    };

    name.split_once('×')
        .or_else(|| name.split_once('x'))
        .or_else(|| name.split_once('X'))
        .and_then(|(count, _)| count.trim().parse::<usize>().ok())
        .filter(|&count| count > 0)
        .unwrap_or(1)
}

fn is_pinnable_gpu_stable_id(stable_id: &str) -> bool {
    stable_id.starts_with("pci:")
        || stable_id.starts_with("uuid:")
        || stable_id.starts_with("metal:")
}

fn is_placeholder_pci_bdf(pci_bdf: &str) -> bool {
    matches!(
        pci_bdf.trim().to_ascii_lowercase().as_str(),
        "0000:00:00.0" | "00000000:00:00.0"
    )
}

fn push_unique_pinnable_id(ids: &mut Vec<String>, id: String) {
    if is_pinnable_gpu_stable_id(&id) && !ids.iter().any(|existing| existing == &id) {
        ids.push(id);
    }
}

fn gpu_pinnable_ids(gpu: &GpuFacts) -> Vec<String> {
    let mut ids = Vec::new();
    if let Some(stable_id) = gpu.stable_id.as_deref() {
        push_unique_pinnable_id(&mut ids, stable_id.to_string());
    }
    if let Some(pci_bdf) = gpu
        .pci_bdf
        .as_deref()
        .filter(|pci_bdf| !is_placeholder_pci_bdf(pci_bdf))
    {
        push_unique_pinnable_id(&mut ids, format!("pci:{pci_bdf}"));
    }
    if let Some(vendor_uuid) = gpu.vendor_uuid.as_deref() {
        push_unique_pinnable_id(&mut ids, format!("uuid:{vendor_uuid}"));
    }
    ids
}

/// The GPUs whose memory a model can be loaded into. llama loads on
/// integrated GPUs only when no discrete GPU is present, so beside one an
/// iGPU's memory (system RAM it shares) is not device memory. The iGPU stays in
/// the facts, with its index and backend name, so it can still be pinned.
pub fn memory_bearing_gpus(gpus: &[GpuFacts]) -> impl Iterator<Item = &GpuFacts> {
    let has_discrete = gpus.iter().any(|gpu| !gpu.unified_memory);
    gpus.iter()
        .filter(move |gpu| !has_discrete || !gpu.unified_memory)
}

pub fn pinnable_gpu_stable_ids(gpus: &[GpuFacts]) -> Vec<String> {
    gpus.iter().flat_map(gpu_pinnable_ids).collect()
}

fn format_pinnable_gpu_ids(ids: &[String]) -> String {
    if ids.is_empty() {
        "none".to_string()
    } else {
        ids.join(", ")
    }
}

pub fn resolve_pinned_gpu<'a>(
    configured_id: Option<&str>,
    gpus: &'a [GpuFacts],
) -> Result<&'a GpuFacts, PinnedGpuResolverError> {
    resolve_pinned_gpu_with_compatibility(configured_id, gpus, true)
}

pub fn resolve_pinned_gpu_strict<'a>(
    configured_id: Option<&str>,
    gpus: &'a [GpuFacts],
) -> Result<&'a GpuFacts, PinnedGpuResolverError> {
    resolve_pinned_gpu_with_compatibility(configured_id, gpus, false)
}

fn resolve_pinned_gpu_with_compatibility<'a>(
    configured_id: Option<&str>,
    gpus: &'a [GpuFacts],
    accept_single_pinnable_gpu_fallback: bool,
) -> Result<&'a GpuFacts, PinnedGpuResolverError> {
    let available_pinnable_ids = pinnable_gpu_stable_ids(gpus);
    let Some(configured_id) = configured_id.map(str::trim).filter(|id| !id.is_empty()) else {
        return Err(PinnedGpuResolverError::MissingConfiguredId {
            available_pinnable_ids,
        });
    };
    let configured_id = configured_id.to_string();

    if !is_pinnable_gpu_stable_id(&configured_id) {
        return Err(PinnedGpuResolverError::NonPinnableConfiguredId {
            configured_id,
            available_pinnable_ids,
        });
    }

    if available_pinnable_ids.is_empty() {
        return Err(PinnedGpuResolverError::NoPinnableGpus {
            configured_id,
            available_pinnable_ids,
        });
    }

    let matches = gpus
        .iter()
        .enumerate()
        .filter(|(_, gpu)| gpu_pinnable_ids(gpu).iter().any(|id| id == &configured_id))
        .collect::<Vec<_>>();

    match matches.as_slice() {
        [(_, gpu)] => Ok(*gpu),
        [] => {
            let pinnable_gpus = gpus
                .iter()
                .filter(|gpu| !gpu_pinnable_ids(gpu).is_empty())
                .collect::<Vec<_>>();
            if let (true, [gpu]) = (
                accept_single_pinnable_gpu_fallback,
                pinnable_gpus.as_slice(),
            ) {
                tracing::warn!(
                    "configured gpu_id '{}' did not match the single available pinnable GPU; accepting '{}' for compatibility",
                    configured_id,
                    gpu_pinnable_ids(gpu).join(", ")
                );
                return Ok(*gpu);
            }

            Err(PinnedGpuResolverError::NoMatch {
                configured_id,
                available_pinnable_ids,
            })
        }
        _ => Err(PinnedGpuResolverError::AmbiguousMatch {
            configured_id,
            available_pinnable_ids,
            match_indexes: matches.iter().map(|(index, _)| *index).collect(),
        }),
    }
}

#[cfg(any(
    not(feature = "skippy-devices"),
    feature = "dynamic-native-runtime",
    test
))]
fn hydrate_gpu_facts(survey: &mut HardwareSurvey, metrics: &[Metric]) {
    let expected_count = survey
        .gpu_vram
        .len()
        .max(usize::from(survey.gpu_count))
        .max(inferred_gpu_name_count(survey.gpu_name.as_deref()));
    let mut names = expand_gpu_names(survey.gpu_name.as_deref(), expected_count);
    if names.is_empty() && expected_count > 0 {
        names = (0..expected_count)
            .map(|index| format!("GPU {index}"))
            .collect();
    }

    let needs_nvidia_identities = metrics.contains(&Metric::GpuName);
    let nvidia_identities = if needs_nvidia_identities {
        detect_nvidia_identities()
    } else {
        Vec::new()
    };
    hydrate_gpu_facts_with_identities(
        survey,
        metrics,
        &nvidia_identities,
        names,
        expected_count,
        cfg!(target_os = "macos"),
    );
}

#[cfg(any(
    not(feature = "skippy-devices"),
    feature = "dynamic-native-runtime",
    test
))]
fn hydrate_gpu_facts_with_identities(
    survey: &mut HardwareSurvey,
    metrics: &[Metric],
    nvidia_identities: &[(Option<String>, Option<String>)],
    names: Vec<String>,
    expected_count: usize,
    soc_backend_is_metal: bool,
) {
    let count = expected_count.max(names.len()).min(MAX_NODE_GPUS);
    survey.gpus = (0..count)
        .map(|index| {
            let display_name = names
                .get(index)
                .cloned()
                .unwrap_or_else(|| format!("GPU {index}"));
            let backend_device = if soc_backend_is_metal == cfg!(target_os = "macos") {
                backend_device_for_name(&display_name, index, survey.is_soc)
            } else {
                backend_device_for_name_for_platform(
                    &display_name,
                    index,
                    survey.is_soc,
                    soc_backend_is_metal,
                )
            };
            let (pci_bdf, vendor_uuid) = nvidia_identities.get(index).cloned().unwrap_or_default();
            let stable_id = if survey.is_soc && soc_backend_is_metal {
                Some(format!("metal:{index}"))
            } else if let Some(pci_bdf) = pci_bdf
                .as_deref()
                .filter(|pci_bdf| !is_placeholder_pci_bdf(pci_bdf))
            {
                Some(format!("pci:{pci_bdf}"))
            } else if let Some(ref vendor_uuid) = vendor_uuid {
                Some(format!("uuid:{vendor_uuid}"))
            } else if let Some(ref backend_device) = backend_device {
                Some(backend_device.to_ascii_lowercase())
            } else {
                Some(format!("index:{index}"))
            };

            GpuFacts {
                index,
                display_name,
                backend_device,
                vram_bytes: survey.gpu_vram.get(index).copied().unwrap_or(0),
                reserved_bytes: survey.gpu_reserved.get(index).cloned().flatten(),
                mem_bandwidth_gbps: None,
                compute_tflops_fp32: None,
                compute_tflops_fp16: None,
                unified_memory: survey.is_soc,
                stable_id,
                pci_bdf,
                vendor_uuid,
                metal_registry_id: None,
                dxgi_luid: None,
                pnp_instance_id: None,
            }
        })
        .collect();

    debug_assert!(
        pinnable_gpu_stable_ids(&survey.gpus)
            .into_iter()
            .all(|stable_id| resolve_pinned_gpu(Some(&stable_id), &survey.gpus).is_ok())
    );

    if metrics.contains(&Metric::GpuCount) && survey.gpu_count == 0 {
        survey.gpu_count = u8::try_from(survey.gpus.len()).unwrap_or(u8::MAX);
    }
    if metrics.contains(&Metric::GpuName) && survey.gpu_name.is_none() {
        let names: Vec<String> = survey
            .gpus
            .iter()
            .map(|gpu| gpu.display_name.clone())
            .collect();
        let name = summarize_gpu_name(&names);
        survey.gpu_name_source = name.is_some().then_some(GpuNameSource::Unknown);
        survey.gpu_name = name;
    }
}

/// Collect only the requested hardware metrics.
pub fn query(metrics: &[Metric]) -> HardwareSurvey {
    let (collector, is_simulated) = detect_collector_with_origin();
    let mut survey = collector.collect(metrics);
    if metrics.contains(&Metric::Hostname) && survey.hostname.is_none() {
        survey.hostname = detect_hostname();
    }
    #[cfg(any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime"))]
    if metrics.contains(&Metric::GpuFacts) && survey.gpus.is_empty() && !is_simulated {
        hydrate_gpu_facts(&mut survey, metrics);
    }
    #[cfg(not(any(not(feature = "skippy-devices"), feature = "dynamic-native-runtime")))]
    let _ = is_simulated;
    survey.ram_offload_bytes = ram_offload_bytes(&survey);
    survey
}

/// Portion of `vram_bytes` that system RAM backs: whatever the budget carries
/// beyond the enumerated accelerator memory. Unified-memory hosts budget from
/// their working set, so they never carry a RAM credit, and a budget that
/// trails the enumerated memory (reserved bytes subtracted) yields zero.
fn ram_offload_bytes(survey: &HardwareSurvey) -> u64 {
    if survey.is_soc {
        return 0;
    }
    // Same precedence as the host runtime's capacity accounting: the
    // per-device facts first, the legacy per-GPU list only when there are
    // none, so the two never disagree on which source wins.
    let device_vram: u64 = if survey.gpus.is_empty() {
        survey.gpu_vram.iter().sum()
    } else {
        memory_bearing_gpus(&survey.gpus)
            .map(|gpu| gpu.vram_bytes)
            .sum()
    };
    survey.vram_bytes.saturating_sub(device_vram)
}

pub fn survey() -> HardwareSurvey {
    query(&[
        Metric::GpuName,
        Metric::VramBytes,
        Metric::GpuCount,
        Metric::Hostname,
        Metric::IsSoc,
        Metric::GpuFacts,
    ])
}
