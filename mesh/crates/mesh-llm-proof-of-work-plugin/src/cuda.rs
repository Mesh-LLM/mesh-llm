//! The search on an NVIDIA GPU. The CUDA driver is loaded at runtime, as
//! mesh-llm-system loads it to detect GPUs, and compiles the kernel's PTX for
//! the GPU it finds, so neither building nor running needs the CUDA toolkit.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::time::{Duration, Instant};

use libloading::Library;

use crate::miner::{Backend, Batch};

const PTX: &str = include_str!("native/cuda/search.ptx");
/// Threads per block and nonces per thread: must match the kernel.
const GROUP: u32 = 256;
const PER_THREAD: u64 = 32;
/// `CU_CTX_SCHED_BLOCKING_SYNC`.
const CU_CTX_SCHED_BLOCKING_SYNC: c_uint = 0x04;

#[cfg(target_os = "linux")]
const DRIVER: &[&str] = &["libcuda.so.1", "libcuda.so"];
#[cfg(windows)]
const DRIVER: &[&str] = &["nvcuda.dll"];
#[cfg(not(any(target_os = "linux", windows)))]
const DRIVER: &[&str] = &[];

type CuResult = c_int;
type CuDevice = c_int;
type CuDevicePtr = u64;
type Handle = *mut c_void;
/// `cuLaunchKernel`: function, grid and block sizes, shared memory, stream,
/// arguments and extra options.
type LaunchKernel = unsafe extern "C" fn(
    Handle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    Handle,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;

/// The driver functions the search uses, from the driver library it keeps
/// loaded.
struct Driver {
    _library: Library,
    get_error_name: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
    device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    primary_ctx_set_flags: unsafe extern "C" fn(CuDevice, c_uint) -> CuResult,
    primary_ctx_retain: unsafe extern "C" fn(*mut Handle, CuDevice) -> CuResult,
    primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    ctx_set_current: unsafe extern "C" fn(Handle) -> CuResult,
    ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> CuResult,
    module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> CuResult,
    mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    launch_kernel: LaunchKernel,
}

impl Driver {
    fn load() -> Result<Self, String> {
        let library = DRIVER
            .iter()
            .find_map(|&name| unsafe { Library::new(name) }.ok())
            .ok_or("no CUDA driver found")?;
        macro_rules! symbol {
            ($name:literal) => {
                *unsafe { library.get(concat!($name, "\0").as_bytes()) }
                    .map_err(|error| format!("CUDA driver lacks {}: {error}", $name))?
            };
        }
        let init: unsafe extern "C" fn(c_uint) -> CuResult = symbol!("cuInit");
        let driver = Self {
            get_error_name: symbol!("cuGetErrorName"),
            device_get: symbol!("cuDeviceGet"),
            device_get_name: symbol!("cuDeviceGetName"),
            primary_ctx_set_flags: symbol!("cuDevicePrimaryCtxSetFlags_v2"),
            primary_ctx_retain: symbol!("cuDevicePrimaryCtxRetain"),
            primary_ctx_release: symbol!("cuDevicePrimaryCtxRelease_v2"),
            ctx_set_current: symbol!("cuCtxSetCurrent"),
            ctx_synchronize: symbol!("cuCtxSynchronize"),
            module_load_data: symbol!("cuModuleLoadData"),
            module_get_function: symbol!("cuModuleGetFunction"),
            mem_alloc: symbol!("cuMemAlloc_v2"),
            mem_free: symbol!("cuMemFree_v2"),
            memcpy_dtoh: symbol!("cuMemcpyDtoH_v2"),
            launch_kernel: symbol!("cuLaunchKernel"),
            _library: library,
        };
        driver.check("cuInit", unsafe { init(0) })?;
        Ok(driver)
    }

    fn check(&self, call: &str, result: CuResult) -> Result<(), String> {
        if result == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        let name = if unsafe { (self.get_error_name)(result, &mut name) } == 0 && !name.is_null() {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("error {result}")
        };
        Err(format!("{call} failed: {name}"))
    }
}

/// The kernel's parameters, passed by value.
#[repr(C)]
struct Params {
    midstate: [u32; 8],
    start: u64,
}

pub struct Cuda {
    name: String,
    driver: Driver,
    device: CuDevice,
    context: Handle,
    function: Handle,
    best: CuDevicePtr,
    groups: u32,
}

impl Cuda {
    /// Opens the first CUDA device, as mesh names it `CUDA0`, and loads the
    /// search for launches of `groups * GROUP * PER_THREAD` nonces.
    pub fn new(groups: u32) -> Result<Self, String> {
        let driver = Driver::load()?;
        let mut device = 0;
        driver.check("cuDeviceGet", unsafe {
            (driver.device_get)(&mut device, 0)
        })?;
        let mut name = [0 as c_char; 256];
        driver.check("cuDeviceGetName", unsafe {
            (driver.device_get_name)(name.as_mut_ptr(), name.len() as c_int, device)
        })?;
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        // Wait for the GPU by blocking, not spinning a CPU core per batch.
        driver.check("cuDevicePrimaryCtxSetFlags", unsafe {
            (driver.primary_ctx_set_flags)(device, CU_CTX_SCHED_BLOCKING_SYNC)
        })?;
        let mut context = std::ptr::null_mut();
        driver.check("cuDevicePrimaryCtxRetain", unsafe {
            (driver.primary_ctx_retain)(&mut context, device)
        })?;
        // From here on, dropping `cuda` releases what it holds.
        let mut cuda = Self {
            name,
            driver,
            device,
            context,
            function: std::ptr::null_mut(),
            best: 0,
            groups,
        };
        let driver = &cuda.driver;
        driver.check("cuCtxSetCurrent", unsafe {
            (driver.ctx_set_current)(context)
        })?;
        let ptx = CString::new(PTX).map_err(|error| error.to_string())?;
        let mut module = std::ptr::null_mut();
        driver.check("cuModuleLoadData", unsafe {
            (driver.module_load_data)(&mut module, ptx.as_ptr().cast())
        })?;
        driver.check("cuModuleGetFunction", unsafe {
            (driver.module_get_function)(&mut cuda.function, module, c"search".as_ptr())
        })?;
        driver.check("cuMemAlloc", unsafe {
            (driver.mem_alloc)(&mut cuda.best, groups as usize * 16)
        })?;
        Ok(cuda)
    }
}

impl Backend for Cuda {
    fn name(&self) -> String {
        format!("CUDA ({})", self.name)
    }

    fn batch_size(&self) -> u64 {
        u64::from(self.groups) * u64::from(GROUP) * PER_THREAD
    }

    fn search(&self, midstate: &[u32; 8], start: u64) -> Result<Batch, String> {
        let driver = &self.driver;
        // A context is current per thread, and `new` may have run on another.
        driver.check("cuCtxSetCurrent", unsafe {
            (driver.ctx_set_current)(self.context)
        })?;
        let mut params = Params {
            midstate: *midstate,
            start,
        };
        let mut best = self.best;
        let mut arguments = [
            (&raw mut params).cast::<c_void>(),
            (&raw mut best).cast::<c_void>(),
        ];
        let started = Instant::now();
        driver.check("cuLaunchKernel", unsafe {
            (driver.launch_kernel)(
                self.function,
                self.groups,
                1,
                1,
                GROUP,
                1,
                1,
                0,
                std::ptr::null_mut(),
                arguments.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })?;
        driver.check("cuCtxSynchronize", unsafe { (driver.ctx_synchronize)() })?;
        let gpu_time: Duration = started.elapsed();
        let mut results = vec![0u64; self.groups as usize * 2];
        driver.check("cuMemcpyDtoH", unsafe {
            (driver.memcpy_dtoh)(
                results.as_mut_ptr().cast(),
                self.best,
                results.len() * size_of::<u64>(),
            )
        })?;
        let (top, nonce) = results.chunks(2).map(|r| (r[0], r[1])).min().unwrap();
        Ok(Batch {
            top,
            nonce,
            gpu_time,
        })
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // The module goes with the context; failures here change nothing.
        unsafe {
            (self.driver.ctx_set_current)(self.context);
            if self.best != 0 {
                (self.driver.mem_free)(self.best);
            }
            (self.driver.primary_ctx_release)(self.device);
        }
    }
}
