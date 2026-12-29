//! Host and GPU metrics sampling for node status reporting.

use std::path::Path;

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct HostMetricsSample {
    pub cpu_logical_count: Option<u32>,
    pub cpu_utilization: Option<f64>,
    pub memory_limit_bytes: Option<u64>,
    pub memory_used_bytes: Option<u64>,
    pub filesystems: Vec<FilesystemSample>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FilesystemSample {
    pub role: String,
    pub limit_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuMetricsSample {
    pub index: u32,
    pub name: Option<String>,
    pub vendor: Option<String>,
    pub memory_limit_bytes: Option<u64>,
    pub memory_used_bytes: Option<u64>,
    pub utilization: Option<f64>,
    pub power_watts: Option<f64>,
    pub temperature_celsius: Option<f64>,
}

/// Sample host metrics using the node's resolved state and model directories.
pub fn sample_host_metrics(state_path: Option<&Path>, models_path: &Path) -> HostMetricsSample {
    let mut sample = HostMetricsSample::default();

    #[cfg(target_os = "linux")]
    {
        sample.cpu_logical_count = read_cpu_logical_count();
        sample.cpu_utilization = sample_cpu_utilization(read_cpu_snapshot);
        if let Some((limit, used)) = read_memory_linux() {
            sample.memory_limit_bytes = Some(limit);
            sample.memory_used_bytes = Some(used);
        }
    }

    #[cfg(target_os = "macos")]
    {
        sample.cpu_logical_count = read_cpu_logical_count_macos();
        sample.cpu_utilization = sample_cpu_utilization_macos();
        if let Some((limit, used)) = read_memory_macos() {
            sample.memory_limit_bytes = Some(limit);
            sample.memory_used_bytes = Some(used);
        }
    }

    #[cfg(windows)]
    {
        sample.cpu_logical_count = read_cpu_logical_count_windows();
        sample.cpu_utilization = sample_cpu_utilization(read_cpu_snapshot_windows);
        if let Some((limit, used)) = read_memory_windows() {
            sample.memory_limit_bytes = Some(limit);
            sample.memory_used_bytes = Some(used);
        }
    }

    #[cfg(any(unix, windows))]
    {
        sample.filesystems = sample_filesystems(state_path, models_path);
    }

    sample
}

pub fn sample_gpu_metrics() -> Vec<GpuMetricsSample> {
    #[cfg(all(target_os = "linux", feature = "skippy-devices"))]
    {
        return linux_nvml::sample_gpu_metrics_nvml();
    }

    #[allow(unreachable_code)]
    Vec::new()
}

#[cfg(target_os = "linux")]
fn read_cpu_logical_count() -> Option<u32> {
    let count = std::fs::read_to_string("/proc/cpuinfo")
        .ok()?
        .lines()
        .filter(|line| line.starts_with("processor"))
        .count();
    if count > 0 { Some(count as u32) } else { None }
}

#[cfg(any(target_os = "linux", windows))]
fn sample_cpu_utilization(read: fn() -> Option<CpuSnapshot>) -> Option<f64> {
    let first = read()?;
    std::thread::sleep(std::time::Duration::from_millis(100));
    let second = read()?;

    let total_delta = second.total.saturating_sub(first.total);
    let idle_delta = second.idle.saturating_sub(first.idle);

    if total_delta == 0 {
        return None;
    }

    let active_delta = total_delta.saturating_sub(idle_delta);
    Some(active_delta as f64 / total_delta as f64)
}

#[cfg(any(target_os = "linux", windows))]
struct CpuSnapshot {
    total: u64,
    idle: u64,
}

/// Read a CPU snapshot from `/proc/stat`, summing only the first eight columns
/// (user, nice, system, idle, iowait, irq, softirq, steal) to avoid
/// double-counting guest time that Linux already includes in `user`/`nice`.
#[cfg(target_os = "linux")]
fn read_cpu_snapshot() -> Option<CpuSnapshot> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    let line = stat.lines().find(|l| l.starts_with("cpu "))?;
    parse_cpu_snapshot(line)
}

#[cfg(target_os = "linux")]
fn parse_cpu_snapshot(line: &str) -> Option<CpuSnapshot> {
    let values: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .take(8) // user, nice, system, idle, iowait, irq, softirq, steal
        .map(|v| v.parse::<u64>())
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    if values.len() < 5 {
        return None;
    }
    let total: u64 = values.iter().sum();
    let idle = values[3] + values[4]; // idle + iowait
    Some(CpuSnapshot { total, idle })
}

#[cfg(target_os = "linux")]
fn read_memory_linux() -> Option<(u64, u64)> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total = None::<u64>;
    let mut available = None::<u64>;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = parse_meminfo_kb(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available = parse_meminfo_kb(rest);
        }
        if total.is_some() && available.is_some() {
            break;
        }
    }
    let total_bytes = total?;
    let available_bytes = available?;
    let used_bytes = total_bytes.saturating_sub(available_bytes);
    Some((total_bytes, used_bytes))
}

#[cfg(target_os = "linux")]
fn parse_meminfo_kb(s: &str) -> Option<u64> {
    // e.g. "   16777216 kB"
    let kb: u64 = s.split_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

// ── macOS platform probes ────────────────────────────────────────────────────

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mach_host_self() -> libc::mach_port_t;
    fn mach_task_self() -> libc::mach_port_t;
    fn mach_port_deallocate(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
    ) -> libc::kern_return_t;
}

#[cfg(target_os = "macos")]
struct MachHostPort(libc::mach_port_t);

#[cfg(target_os = "macos")]
impl MachHostPort {
    fn acquire() -> Self {
        // SAFETY: This takes a send right in the current task's port namespace.
        Self(unsafe { mach_host_self() })
    }
}

#[cfg(target_os = "macos")]
impl Drop for MachHostPort {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: The guard owns the send right returned by mach_host_self.
            unsafe { mach_port_deallocate(mach_task_self(), self.0) };
        }
    }
}

#[cfg(target_os = "macos")]
fn read_cpu_logical_count_macos() -> Option<u32> {
    use std::mem;
    let mut count: libc::c_int = 0;
    let mut size = mem::size_of::<libc::c_int>();
    let name = b"hw.logicalcpu\0";
    let ret = unsafe {
        libc::sysctlbyname(
            name.as_ptr().cast(),
            &mut count as *mut _ as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret == 0 && count > 0 {
        Some(count as u32)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn sample_cpu_utilization_macos() -> Option<f64> {
    // Use host_processor_info to get per-CPU tick counts.
    use libc::natural_t;
    use std::mem;

    unsafe extern "C" {
        fn host_processor_info(
            host: libc::mach_port_t,
            flavor: libc::c_int,
            out_processor_count: *mut natural_t,
            out_processor_info: *mut *mut libc::integer_t,
            out_processor_info_count: *mut libc::mach_msg_type_number_t,
        ) -> libc::kern_return_t;
        fn vm_deallocate(
            target_task: libc::mach_port_t,
            address: libc::vm_address_t,
            size: libc::vm_size_t,
        ) -> libc::kern_return_t;
    }

    // PROCESSOR_CPU_LOAD_INFO = 2, each CPU has 4 u32 fields (user, sys, idle, nice)
    const PROCESSOR_CPU_LOAD_INFO: libc::c_int = 2;
    const CPU_STATE_USER: usize = 0;
    const CPU_STATE_SYSTEM: usize = 1;
    const CPU_STATE_IDLE: usize = 2;
    const CPU_STATE_NICE: usize = 3;
    const CPU_STATE_MAX: usize = 4;

    let snapshot = |host: libc::mach_port_t| -> Option<(u64, u64)> {
        let mut cpu_count: natural_t = 0;
        let mut info_ptr: *mut libc::integer_t = std::ptr::null_mut();
        let mut info_count: libc::mach_msg_type_number_t = 0;
        let kr = unsafe {
            host_processor_info(
                host,
                PROCESSOR_CPU_LOAD_INFO,
                &mut cpu_count,
                &mut info_ptr,
                &mut info_count,
            )
        };
        if kr != 0 || info_ptr.is_null() {
            return None;
        }
        let mut total: u64 = 0;
        let mut idle: u64 = 0;
        for i in 0..(cpu_count as usize) {
            let base = i * CPU_STATE_MAX;
            let ticks = unsafe { std::slice::from_raw_parts(info_ptr, info_count as usize) };
            if base + CPU_STATE_MAX > ticks.len() {
                break;
            }
            total += ticks[base + CPU_STATE_USER] as u64
                + ticks[base + CPU_STATE_SYSTEM] as u64
                + ticks[base + CPU_STATE_IDLE] as u64
                + ticks[base + CPU_STATE_NICE] as u64;
            idle += ticks[base + CPU_STATE_IDLE] as u64;
        }
        unsafe {
            vm_deallocate(
                mach_task_self(),
                info_ptr as libc::vm_address_t,
                (info_count as usize * mem::size_of::<libc::integer_t>()) as libc::vm_size_t,
            );
        }
        Some((total, idle))
    };

    let host = MachHostPort::acquire();
    let (t1, i1) = snapshot(host.0)?;
    std::thread::sleep(std::time::Duration::from_millis(100));
    let (t2, i2) = snapshot(host.0)?;

    let total_delta = t2.saturating_sub(t1);
    let idle_delta = i2.saturating_sub(i1);
    if total_delta == 0 {
        return None;
    }
    Some(total_delta.saturating_sub(idle_delta) as f64 / total_delta as f64)
}

#[cfg(target_os = "macos")]
fn read_memory_macos() -> Option<(u64, u64)> {
    use std::mem;

    // Total physical memory via sysctl hw.memsize
    let mut total_bytes: u64 = 0;
    let mut size = mem::size_of::<u64>();
    let name = b"hw.memsize\0";
    let ret = unsafe {
        libc::sysctlbyname(
            name.as_ptr().cast(),
            &mut total_bytes as *mut _ as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 || total_bytes == 0 {
        return None;
    }

    // SAFETY: The statistics struct contains only integer counters.
    let mut vm_stat = unsafe { mem::zeroed::<libc::vm_statistics64>() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let host = MachHostPort::acquire();
    // SAFETY: The buffer and count describe the ABI's HOST_VM_INFO64 record.
    let kr = unsafe {
        libc::host_statistics64(
            host.0,
            libc::HOST_VM_INFO64,
            (&mut vm_stat as *mut libc::vm_statistics64).cast(),
            &mut count,
        )
    };
    if kr != 0 {
        return None;
    }

    // Page size
    let mut page_size: libc::c_int = 0;
    let mut ps_size = mem::size_of::<libc::c_int>();
    let ps_name = b"hw.pagesize\0";
    let _ = unsafe {
        libc::sysctlbyname(
            ps_name.as_ptr().cast(),
            &mut page_size as *mut _ as *mut libc::c_void,
            &mut ps_size,
            std::ptr::null_mut(),
            0,
        )
    };
    let page_size = if page_size > 0 {
        page_size as u64
    } else {
        4096
    };

    // Estimate reclaimable file cache too. Speculative pages are already
    // in free_count and must not be counted a second time as file-backed.
    let cached = vm_stat
        .external_page_count
        .saturating_sub(vm_stat.speculative_count);
    let available_bytes =
        (u64::from(vm_stat.free_count) + u64::from(cached)).saturating_mul(page_size);
    let used_bytes = total_bytes.saturating_sub(available_bytes);
    Some((total_bytes, used_bytes))
}

// ── Filesystem probes ────────────────────────────────────────────────────────

#[cfg(any(unix, windows))]
fn sample_filesystems(state_path: Option<&Path>, models_path: &Path) -> Vec<FilesystemSample> {
    let tmp_path = std::env::temp_dir();
    [
        ("state", state_path),
        ("models", Some(models_path)),
        ("tmp", Some(tmp_path.as_path())),
    ]
    .into_iter()
    .filter_map(|(role, path)| {
        let directory = path?.ancestors().find(|candidate| candidate.is_dir())?;
        filesystem_sample(role, directory)
    })
    .collect()
}

#[cfg(unix)]
fn filesystem_sample(role: &str, path: &Path) -> Option<FilesystemSample> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut buf: libc::statvfs = unsafe { std::mem::zeroed() };
    let ret = unsafe { libc::statvfs(cpath.as_ptr(), &mut buf) };
    if ret != 0 {
        return None;
    }
    let block_size = buf.f_frsize as u64;
    let limit_bytes = buf.f_blocks as u64 * block_size;
    let free_bytes = buf.f_bfree as u64 * block_size;
    let used_bytes = limit_bytes.saturating_sub(free_bytes);
    Some(FilesystemSample {
        role: role.to_string(),
        limit_bytes: if limit_bytes > 0 {
            Some(limit_bytes)
        } else {
            None
        },
        used_bytes: Some(used_bytes),
    })
}

#[cfg(windows)]
fn read_cpu_logical_count_windows() -> Option<u32> {
    use windows_sys::Win32::System::Threading::{ALL_PROCESSOR_GROUPS, GetActiveProcessorCount};

    // SAFETY: ALL_PROCESSOR_GROUPS is a documented group selector.
    let count = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
    (count > 0).then_some(count)
}

#[cfg(windows)]
fn read_cpu_snapshot_windows() -> Option<CpuSnapshot> {
    use windows_sys::Win32::Foundation::{FALSE, FILETIME};
    use windows_sys::Win32::System::Threading::{GetActiveProcessorGroupCount, GetSystemTimes};

    // GetSystemTimes can report only the calling thread's group on multi-group hosts.
    // SAFETY: GetActiveProcessorGroupCount takes no arguments.
    if unsafe { GetActiveProcessorGroupCount() } != 1 {
        return None;
    }

    let (mut idle, mut kernel, mut user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    // SAFETY: Each output points to a distinct initialized FILETIME.
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == FALSE {
        return None;
    }
    let ticks =
        |time: FILETIME| (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime);
    // GetSystemTimes already includes idle ticks in kernel time.
    Some(CpuSnapshot {
        total: ticks(kernel).saturating_add(ticks(user)),
        idle: ticks(idle),
    })
}

#[cfg(windows)]
fn read_memory_windows() -> Option<(u64, u64)> {
    use windows_sys::Win32::Foundation::FALSE;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut memory = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: The initialized structure has the length required by the API.
    if unsafe { GlobalMemoryStatusEx(&mut memory) } == FALSE || memory.ullTotalPhys == 0 {
        return None;
    }
    Some((
        memory.ullTotalPhys,
        memory.ullTotalPhys.saturating_sub(memory.ullAvailPhys),
    ))
}

#[cfg(windows)]
fn filesystem_sample(role: &str, path: &Path) -> Option<FilesystemSample> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::FALSE;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0u16))
        .collect();
    let mut free_bytes_to_caller: u64 = 0;
    let mut total_bytes: u64 = 0;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_bytes_to_caller,
            &mut total_bytes,
            std::ptr::null_mut(),
        )
    };
    if ok == FALSE || total_bytes == 0 {
        return None;
    }
    let used_bytes = total_bytes.saturating_sub(free_bytes_to_caller);
    Some(FilesystemSample {
        role: role.to_string(),
        limit_bytes: Some(total_bytes),
        used_bytes: Some(used_bytes),
    })
}

#[cfg(all(target_os = "linux", feature = "skippy-devices"))]
mod linux_nvml {
    use super::GpuMetricsSample;
    use libc::{c_char, c_uint, c_void};

    type NvmlDevice = *mut c_void;
    type NvmlReturn = i32;
    type NvmlInit = unsafe extern "C" fn() -> NvmlReturn;
    type NvmlShutdown = unsafe extern "C" fn() -> NvmlReturn;
    type NvmlDeviceGetCount = unsafe extern "C" fn(*mut c_uint) -> NvmlReturn;
    type NvmlDeviceGetHandleByIndex = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
    type NvmlDeviceGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn;
    type NvmlDeviceGetMemoryInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn;
    type NvmlDeviceGetUtilizationRates =
        unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
    type NvmlDeviceGetPowerUsage = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
    type NvmlDeviceGetTemperature =
        unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;

    #[repr(C)]
    #[derive(Default)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct NvmlUtilization {
        gpu: c_uint,
        memory: c_uint,
    }

    const NVML_SUCCESS: NvmlReturn = 0;
    const NVML_TEMPERATURE_GPU: c_uint = 0;

    struct DlLibrary(*mut c_void);

    impl DlLibrary {
        fn open(name: &'static [u8]) -> Option<Self> {
            let handle = unsafe { libc::dlopen(name.as_ptr().cast(), libc::RTLD_LAZY) };
            if handle.is_null() {
                None
            } else {
                Some(Self(handle))
            }
        }

        unsafe fn symbol<T: Copy>(&self, name: &'static [u8]) -> Option<T> {
            let sym = unsafe { libc::dlsym(self.0, name.as_ptr().cast()) };
            if sym.is_null() {
                None
            } else {
                Some(unsafe { std::mem::transmute_copy(&sym) })
            }
        }
    }

    impl Drop for DlLibrary {
        fn drop(&mut self) {
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }

    pub(super) fn sample_gpu_metrics_nvml() -> Vec<GpuMetricsSample> {
        let Some(lib) = DlLibrary::open(b"libnvidia-ml.so.1\0") else {
            return Vec::new();
        };
        let Some(nvml_init) = (unsafe { lib.symbol::<NvmlInit>(b"nvmlInit_v2\0") }) else {
            return Vec::new();
        };
        let Some(nvml_device_get_count) =
            (unsafe { lib.symbol::<NvmlDeviceGetCount>(b"nvmlDeviceGetCount_v2\0") })
        else {
            return Vec::new();
        };
        let Some(nvml_device_get_handle) = (unsafe {
            lib.symbol::<NvmlDeviceGetHandleByIndex>(b"nvmlDeviceGetHandleByIndex_v2\0")
        }) else {
            return Vec::new();
        };

        let nvml_shutdown = unsafe { lib.symbol::<NvmlShutdown>(b"nvmlShutdown\0") };
        let get_name = unsafe { lib.symbol::<NvmlDeviceGetName>(b"nvmlDeviceGetName\0") };
        let get_memory =
            unsafe { lib.symbol::<NvmlDeviceGetMemoryInfo>(b"nvmlDeviceGetMemoryInfo\0") };
        let get_util = unsafe {
            lib.symbol::<NvmlDeviceGetUtilizationRates>(b"nvmlDeviceGetUtilizationRates\0")
        };
        let get_power =
            unsafe { lib.symbol::<NvmlDeviceGetPowerUsage>(b"nvmlDeviceGetPowerUsage\0") };
        let get_temp =
            unsafe { lib.symbol::<NvmlDeviceGetTemperature>(b"nvmlDeviceGetTemperature\0") };

        if unsafe { nvml_init() } != NVML_SUCCESS {
            return Vec::new();
        }

        let mut results = Vec::new();
        let mut count: c_uint = 0;
        if unsafe { nvml_device_get_count(&mut count) } == NVML_SUCCESS {
            for index in 0..count {
                let mut device: NvmlDevice = std::ptr::null_mut();
                if unsafe { nvml_device_get_handle(index, &mut device) } != NVML_SUCCESS {
                    continue;
                }

                let mut sample = GpuMetricsSample {
                    index,
                    name: None,
                    vendor: Some("NVIDIA".to_string()),
                    memory_limit_bytes: None,
                    memory_used_bytes: None,
                    utilization: None,
                    power_watts: None,
                    temperature_celsius: None,
                };

                if let Some(f) = get_name {
                    let mut buf = [0 as c_char; 96];
                    if unsafe { f(device, buf.as_mut_ptr(), buf.len() as c_uint) } == NVML_SUCCESS {
                        sample.name = c_str_to_string(buf.as_ptr());
                    }
                }

                if let Some(f) = get_memory {
                    let mut mem = NvmlMemory::default();
                    if unsafe { f(device, &mut mem) } == NVML_SUCCESS {
                        sample.memory_limit_bytes = Some(mem.total);
                        sample.memory_used_bytes = Some(mem.used);
                    }
                }

                if let Some(f) = get_util {
                    let mut util = NvmlUtilization::default();
                    if unsafe { f(device, &mut util) } == NVML_SUCCESS {
                        sample.utilization = Some(util.gpu as f64 / 100.0);
                    }
                }

                if let Some(f) = get_power {
                    let mut mw: c_uint = 0;
                    if unsafe { f(device, &mut mw) } == NVML_SUCCESS {
                        sample.power_watts = Some(mw as f64 / 1000.0);
                    }
                }

                if let Some(f) = get_temp {
                    let mut temp: c_uint = 0;
                    if unsafe { f(device, NVML_TEMPERATURE_GPU, &mut temp) } == NVML_SUCCESS {
                        sample.temperature_celsius = Some(temp as f64);
                    }
                }

                results.push(sample);
            }
        }

        if let Some(f) = nvml_shutdown {
            unsafe {
                f();
            }
        }

        results
    }

    fn c_str_to_string(ptr: *const c_char) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let s = unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_string_lossy()
            .trim()
            .to_string();
        if s.is_empty() { None } else { Some(s) }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::parse_cpu_snapshot;

    /// Fixture with guest/guest_nice columns (columns 9 and 10).
    /// The parser must only sum columns 1-8 (user, nice, system, idle, iowait,
    /// irq, softirq, steal) and must NOT add guest (500) or guest_nice (200)
    /// a second time.
    #[test]
    fn cpu_snapshot_excludes_guest_columns() {
        let snapshot = parse_cpu_snapshot("cpu  100 50 80 400 20 10 5 0 500 200").unwrap();
        assert_eq!(snapshot.total, 665);
        assert_eq!(snapshot.idle, 420);
    }
}
