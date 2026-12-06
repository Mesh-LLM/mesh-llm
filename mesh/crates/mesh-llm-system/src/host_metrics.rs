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

pub fn sample_host_metrics() -> HostMetricsSample {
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

    #[cfg(unix)]
    {
        sample.filesystems = sample_filesystems();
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

#[cfg(target_os = "linux")]
fn read_cpu_snapshot() -> Option<CpuSnapshot> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    let line = stat.lines().find(|l| l.starts_with("cpu "))?;
    let values = line
        .split_whitespace()
        .skip(1)
        .map(|v| v.parse::<u64>())
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    if values.len() < 5 {
        return None;
    }
    let total: u64 = values.iter().sum();
    let idle = values[3] + values[4];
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

#[cfg(unix)]
fn sample_filesystems() -> Vec<FilesystemSample> {
    let mut samples = Vec::new();
    for (role, path) in [("state", "."), ("tmp", "/tmp")] {
        if let Some(s) = statvfs_sample(role, path) {
            samples.push(s);
        }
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
        limit_bytes: if limit_bytes > 0 { Some(limit_bytes) } else { None },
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
    type NvmlDeviceGetHandleByIndex =
        unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
    type NvmlDeviceGetName =
        unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn;
    type NvmlDeviceGetMemoryInfo =
        unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn;
    type NvmlDeviceGetUtilizationRates =
        unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
    type NvmlDeviceGetPowerUsage =
        unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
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
            if handle.is_null() { None } else { Some(Self(handle)) }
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
            unsafe { libc::dlclose(self.0); }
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
        let get_memory = unsafe { lib.symbol::<NvmlDeviceGetMemoryInfo>(b"nvmlDeviceGetMemoryInfo\0") };
        let get_util =
            unsafe { lib.symbol::<NvmlDeviceGetUtilizationRates>(b"nvmlDeviceGetUtilizationRates\0") };
        let get_power = unsafe { lib.symbol::<NvmlDeviceGetPowerUsage>(b"nvmlDeviceGetPowerUsage\0") };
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
                    let mut buf = [0i8; 96];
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
            unsafe { f(); }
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
