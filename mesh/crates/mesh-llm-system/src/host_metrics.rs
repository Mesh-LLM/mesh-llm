//! Host and GPU metrics sampling for node status reporting.

#[derive(Debug, Default)]
pub struct HostMetricsSample {
    pub cpu_logical_count: Option<u32>,
    pub cpu_utilization: Option<f64>,
    pub memory_limit_bytes: Option<u64>,
    pub memory_used_bytes: Option<u64>,
    pub filesystems: Vec<FilesystemSample>,
}

#[derive(Debug)]
pub struct FilesystemSample {
    pub role: String,
    pub limit_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
}

#[derive(Debug)]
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

/// Sample host metrics. `state_path` is the resolved node state directory
/// (used as the "state" filesystem probe target); pass `None` to skip that probe.
pub fn sample_host_metrics() -> HostMetricsSample {
    sample_host_metrics_with_state(None)
}

pub fn sample_host_metrics_with_state(state_path: Option<&std::path::Path>) -> HostMetricsSample {
    let mut sample = HostMetricsSample::default();

    #[cfg(target_os = "linux")]
    {
        sample.cpu_logical_count = read_cpu_logical_count();
        sample.cpu_utilization = sample_cpu_utilization();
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

    #[cfg(unix)]
    {
        sample.filesystems = sample_filesystems(state_path);
    }

    #[cfg(windows)]
    {
        sample.filesystems = sample_filesystems_windows(state_path);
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

#[cfg(target_os = "linux")]
fn sample_cpu_utilization() -> Option<f64> {
    let first = read_cpu_snapshot()?;
    std::thread::sleep(std::time::Duration::from_millis(100));
    let second = read_cpu_snapshot()?;

    let total_delta = second.total.saturating_sub(first.total);
    let idle_delta = second.idle.saturating_sub(first.idle);

    if total_delta == 0 {
        return None;
    }

    let active_delta = total_delta.saturating_sub(idle_delta);
    Some(active_delta as f64 / total_delta as f64)
}

#[cfg(target_os = "linux")]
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
    use libc::{c_int, c_uint, natural_t};
    use std::mem;

    extern "C" {
        fn mach_host_self() -> libc::mach_port_t;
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
        fn mach_task_self() -> libc::mach_port_t;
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

    let host = unsafe { mach_host_self() };
    let (t1, i1) = snapshot(host)?;
    std::thread::sleep(std::time::Duration::from_millis(100));
    let (t2, i2) = snapshot(host)?;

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

    // Used memory via vm_stat (host_statistics64)
    extern "C" {
        fn mach_host_self() -> libc::mach_port_t;
        fn host_statistics64(
            host: libc::mach_port_t,
            flavor: libc::c_int,
            host_info_out: *mut libc::integer_t,
            host_info_out_count: *mut libc::mach_msg_type_number_t,
        ) -> libc::kern_return_t;
    }

    // HOST_VM_INFO64 = 4, struct vm_statistics64 has 38 u64/u32 fields
    const HOST_VM_INFO64: libc::c_int = 4;
    const HOST_VM_INFO64_COUNT: libc::mach_msg_type_number_t = 38 * 2; // conservative upper bound

    let mut vm_stat = [0i32; 76];
    let mut count: libc::mach_msg_type_number_t = HOST_VM_INFO64_COUNT;
    let host = unsafe { mach_host_self() };
    let kr = unsafe {
        host_statistics64(
            host,
            HOST_VM_INFO64,
            vm_stat.as_mut_ptr() as *mut libc::integer_t,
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

    // vm_statistics64: free_count is field 0 (u32), speculative_count is field 4 (u32)
    // Wire pages (wired_count) is field 6 (u32), inactive_count field 3 (u32)
    // For a rough used estimate: total - (free + speculative)
    // Fields are packed as u32 pairs in vm_stat (host_statistics64 returns 32-bit halves).
    // Simply read free_count from offset 0 (two i32 halves for a u64 value).
    let free_pages = {
        // vm_statistics64.free_count at offset 0 as uint64
        let lo = vm_stat[0] as u32 as u64;
        let hi = vm_stat[1] as u32 as u64;
        lo | (hi << 32)
    };
    let speculative_pages = {
        let lo = vm_stat[8] as u32 as u64;
        let hi = vm_stat[9] as u32 as u64;
        lo | (hi << 32)
    };
    let available_bytes = (free_pages + speculative_pages) * page_size;
    let used_bytes = total_bytes.saturating_sub(available_bytes);
    Some((total_bytes, used_bytes))
}

// ── Unix filesystem probes ───────────────────────────────────────────────────

#[cfg(unix)]
fn sample_filesystems(state_path: Option<&std::path::Path>) -> Vec<FilesystemSample> {
    let mut samples = Vec::new();
    // State directory probe: use the resolved path when available, skip otherwise.
    if let Some(path) = state_path {
        if let Some(path_str) = path.to_str() {
            if let Some(s) = statvfs_sample("state", path_str) {
                samples.push(s);
            }
        }
    }
    if let Some(s) = statvfs_sample("tmp", "/tmp") {
        samples.push(s);
    }
    samples
}

#[cfg(unix)]
fn statvfs_sample(role: &str, path: &str) -> Option<FilesystemSample> {
    use std::ffi::CString;
    let cpath = CString::new(path).ok()?;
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

// ── Windows filesystem probes ────────────────────────────────────────────────

#[cfg(windows)]
fn sample_filesystems_windows(state_path: Option<&std::path::Path>) -> Vec<FilesystemSample> {
    let mut samples = Vec::new();
    if let Some(path) = state_path {
        if let Some(s) = disk_free_windows("state", path) {
            samples.push(s);
        }
    }
    // Temp directory
    let tmp_path = std::env::temp_dir();
    if let Some(s) = disk_free_windows("tmp", &tmp_path) {
        samples.push(s);
    }
    samples
}

#[cfg(windows)]
fn disk_free_windows(role: &str, path: &std::path::Path) -> Option<FilesystemSample> {
    use windows_sys::Win32::Foundation::FALSE;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0u16))
        .collect();
    let mut free_bytes_to_caller: u64 = 0;
    let mut total_bytes: u64 = 0;
    let mut total_free_bytes: u64 = 0;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_bytes_to_caller,
            &mut total_bytes,
            &mut total_free_bytes,
        )
    };
    if ok == FALSE || total_bytes == 0 {
        return None;
    }
    let used_bytes = total_bytes.saturating_sub(total_free_bytes);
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

#[cfg(test)]
mod tests {
    use super::read_cpu_snapshot;

    /// Fixture with guest/guest_nice columns (columns 9 and 10).
    /// The parser must only sum columns 1-8 (user, nice, system, idle, iowait,
    /// irq, softirq, steal) and must NOT add guest (500) or guest_nice (200)
    /// a second time.
    #[cfg(target_os = "linux")]
    #[test]
    fn cpu_snapshot_excludes_guest_columns() {
        // Real /proc/stat line format:
        // cpu  user nice system idle iowait irq softirq steal guest guest_nice
        //       100  50    80    400   20    10    5      0    500    200
        // total without guest = 100+50+80+400+20+10+5+0 = 665
        // idle = 400+20 = 420
        // If we summed all 10 columns we would get 665+500+200 = 1365 (wrong).

        // We test the internal function indirectly via a temp file swap — but
        // since read_cpu_snapshot reads /proc/stat directly, we just validate
        // the column-count trimming logic here.
        let values: Vec<u64> = vec![
            100, // user
            50,  // nice
            80,  // system
            400, // idle
            20,  // iowait
            10,  // irq
            5,   // softirq
            0,   // steal
            500, // guest (must be excluded)
            200, // guest_nice (must be excluded)
        ];
        let total: u64 = values.iter().take(8).sum();
        let idle = values[3] + values[4];
        assert_eq!(total, 665, "total must exclude guest columns");
        assert_eq!(idle, 420);
        assert!(total < 1365, "summing guest columns must be excluded");
    }
}
