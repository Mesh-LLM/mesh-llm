//! CUDA Driver API ownership for the specialized runtime.

#[path = "driver_boundary_trace.rs"]
pub(super) mod boundary_trace;
#[path = "driver_context_budget.rs"]
mod context_budget;
#[path = "driver_current_context.rs"]
mod current_context;
#[path = "driver_pool.rs"]
mod driver_pool;
#[path = "driver_event_query.rs"]
mod event_query;
#[path = "driver_function_cache.rs"]
mod function_cache;
#[path = "driver_function_resources.rs"]
mod function_resources;
#[path = "driver_graph.rs"]
pub(super) mod graph;
#[path = "driver_host_gate.rs"]
pub(super) mod host_gate;
#[path = "driver_launch_limits.rs"]
mod launch_limits;
#[path = "driver_module_load.rs"]
mod module_load;
#[path = "driver_pdl.rs"]
mod pdl;
#[path = "driver_pending_host_trace.rs"]
pub(super) mod pending_host_trace;
#[path = "driver_resource_observation.rs"]
mod resource_observation;
#[path = "driver_vmm.rs"]
pub(super) mod vmm;

use anyhow::{Result, anyhow, bail};
use libloading::Library;
use serde::Serialize;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::rc::Rc;

use crate::kernels::driver_lifecycle::{Observer, Ownership, Resource, ResourceKind};
use crate::kernels::driver_memory::Accounting;
pub(super) use crate::kernels::driver_memory::{Attribution, Category};
pub(super) use current_context::CurrentContextGuard;
use driver_pool::{DevicePool, check_transfer_range, checked_device_pointer_offset};
type CuResult = c_int;
type CuDevice = c_int;
type CuDevicePtr = u64;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuEvent = *mut c_void;
type CuStream = *mut c_void;

const CUDA_SUCCESS: CuResult = 0;
const DEVICE_NAME_BUFFER_BYTES: usize = 256;
const JIT_LOG_BUFFER_BYTES: usize = 16 * 1024;
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_JIT_LOG_VERBOSE: c_int = 12;

type CuInitFn = unsafe extern "C" fn(c_uint) -> CuResult;
type CuDriverGetVersionFn = unsafe extern "C" fn(*mut c_int) -> CuResult;
type CuDeviceGetFn = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
#[repr(C)]
struct CuUuid {
    bytes: [u8; 16],
}
type CuDeviceGetUuidV2Fn = unsafe extern "C" fn(*mut CuUuid, CuDevice) -> CuResult;
type CuDeviceComputeCapabilityFn =
    unsafe extern "C" fn(*mut c_int, *mut c_int, CuDevice) -> CuResult;
type CuDeviceTotalMemV2Fn = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type CuCtxCreateV2Fn = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type CuCtxDestroyV2Fn = unsafe extern "C" fn(CuContext) -> CuResult;
type CuCtxPushCurrentV2Fn = unsafe extern "C" fn(CuContext) -> CuResult;
type CuCtxPopCurrentV2Fn = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> CuResult;
type CuMemGetInfoV2Fn = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
type CuMemAllocV2Fn = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type CuMemFreeV2Fn = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type CuMemcpyHtoDV2Fn = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type CuMemsetD8V2Fn = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;
type CuMemcpyDtoHV2Fn = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type CuMemcpyDtoDV2Fn = unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult;
type CuModuleLoadDataExFn = unsafe extern "C" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
type CuModuleUnloadFn = unsafe extern "C" fn(CuModule) -> CuResult;
type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type CuLaunchKernelFn = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type CuFuncGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, CuFunction) -> CuResult;
type CuEventCreateFn = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
type CuEventRecordFn = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
type CuEventQueryFn = unsafe extern "C" fn(CuEvent) -> CuResult;
type CuEventSynchronizeFn = unsafe extern "C" fn(CuEvent) -> CuResult;
type CuEventElapsedTimeFn = unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult;
type CuEventDestroyV2Fn = unsafe extern "C" fn(CuEvent) -> CuResult;
type CuLaunchHostFuncFn =
    unsafe extern "C" fn(CuStream, unsafe extern "C" fn(*mut c_void), *mut c_void) -> CuResult;
struct Api {
    cu_init: CuInitFn,
    cu_driver_get_version: CuDriverGetVersionFn,
    cu_device_get: CuDeviceGetFn,
    cu_device_get_name: CuDeviceGetNameFn,
    cu_device_get_uuid_v2: CuDeviceGetUuidV2Fn,
    cu_device_compute_capability: CuDeviceComputeCapabilityFn,
    cu_device_total_mem_v2: CuDeviceTotalMemV2Fn,
    cu_ctx_create_v2: CuCtxCreateV2Fn,
    cu_ctx_destroy_v2: CuCtxDestroyV2Fn,
    cu_ctx_push_current_v2: CuCtxPushCurrentV2Fn,
    cu_ctx_pop_current_v2: CuCtxPopCurrentV2Fn,
    cu_ctx_synchronize: CuCtxSynchronizeFn,
    cu_mem_get_info_v2: CuMemGetInfoV2Fn,
    cu_mem_alloc_v2: CuMemAllocV2Fn,
    cu_mem_free_v2: CuMemFreeV2Fn,
    cu_memcpy_htod_v2: CuMemcpyHtoDV2Fn,
    cu_memcpy_dtoh_v2: CuMemcpyDtoHV2Fn,
    /// Optional: only `MESH_SPECIALIZE_SESSION_ZERO=device` needs it, so a driver
    /// without the symbol still loads in the default host mode.
    cu_memset_d8_v2: Option<CuMemsetD8V2Fn>,
    cu_memcpy_dtod_v2: CuMemcpyDtoDV2Fn,
    cu_module_load_data_ex: CuModuleLoadDataExFn,
    cu_module_unload: CuModuleUnloadFn,
    cu_module_get_function: CuModuleGetFunctionFn,
    cu_launch_kernel: CuLaunchKernelFn,
    cu_launch_kernel_ex: Option<pdl::Launch>,
    cu_func_get_attribute: CuFuncGetAttributeFn,
    cu_event_create: CuEventCreateFn,
    cu_event_record: CuEventRecordFn,
    cu_event_query: CuEventQueryFn,
    cu_event_synchronize: CuEventSynchronizeFn,
    cu_event_elapsed_time: CuEventElapsedTimeFn,
    cu_event_destroy_v2: CuEventDestroyV2Fn,
    cu_launch_host_func: CuLaunchHostFuncFn,
    // Keep the library after the copied pointers so it outlives every possible API use.
    _library: Library,
}

impl Api {
    #[cfg(target_os = "linux")]
    fn load() -> Result<Self> {
        // SAFETY: The loaded library is retained in `Api`; each resolved symbol below is assigned
        // only to the CUDA Driver ABI function type declared for that symbol.
        let library = unsafe { Library::new("libcuda.so.1") }
            .map_err(|error| anyhow!("failed to load CUDA driver libcuda.so.1: {error}"))?;
        Ok(Self {
            cu_init: load_symbol(&library, b"cuInit\0")?,
            cu_driver_get_version: load_symbol(&library, b"cuDriverGetVersion\0")?,
            cu_device_get: load_symbol(&library, b"cuDeviceGet\0")?,
            cu_device_get_name: load_symbol(&library, b"cuDeviceGetName\0")?,
            cu_device_get_uuid_v2: load_symbol(&library, b"cuDeviceGetUuid_v2\0")?,
            cu_device_compute_capability: load_symbol(&library, b"cuDeviceComputeCapability\0")?,
            cu_device_total_mem_v2: load_symbol(&library, b"cuDeviceTotalMem_v2\0")?,
            cu_ctx_create_v2: load_symbol(&library, b"cuCtxCreate_v2\0")?,
            cu_ctx_destroy_v2: load_symbol(&library, b"cuCtxDestroy_v2\0")?,
            cu_ctx_push_current_v2: load_symbol(&library, b"cuCtxPushCurrent_v2\0")?,
            cu_ctx_pop_current_v2: load_symbol(&library, b"cuCtxPopCurrent_v2\0")?,
            cu_ctx_synchronize: load_symbol(&library, b"cuCtxSynchronize\0")?,
            cu_mem_get_info_v2: load_symbol(&library, b"cuMemGetInfo_v2\0")?,
            cu_mem_alloc_v2: load_symbol(&library, b"cuMemAlloc_v2\0")?,
            cu_mem_free_v2: load_symbol(&library, b"cuMemFree_v2\0")?,
            cu_memcpy_htod_v2: load_symbol(&library, b"cuMemcpyHtoD_v2\0")?,
            cu_memcpy_dtoh_v2: load_symbol(&library, b"cuMemcpyDtoH_v2\0")?,
            cu_memset_d8_v2: load_symbol(&library, b"cuMemsetD8_v2\0").ok(),
            cu_memcpy_dtod_v2: load_symbol(&library, b"cuMemcpyDtoD_v2\0")?,
            cu_module_load_data_ex: load_symbol(&library, b"cuModuleLoadDataEx\0")?,
            cu_module_unload: load_symbol(&library, b"cuModuleUnload\0")?,
            cu_module_get_function: load_symbol(&library, b"cuModuleGetFunction\0")?,
            cu_launch_kernel: load_symbol(&library, b"cuLaunchKernel\0")?,
            cu_launch_kernel_ex: pdl::load_launch(&library)?,
            cu_func_get_attribute: load_symbol(&library, b"cuFuncGetAttribute\0")?,
            cu_event_create: load_symbol(&library, b"cuEventCreate\0")?,
            cu_event_record: load_symbol(&library, b"cuEventRecord\0")?,
            cu_event_query: load_symbol(&library, b"cuEventQuery\0")?,
            cu_event_synchronize: load_symbol(&library, b"cuEventSynchronize\0")?,
            cu_event_elapsed_time: load_symbol(&library, b"cuEventElapsedTime\0")?,
            cu_event_destroy_v2: load_symbol(&library, b"cuEventDestroy_v2\0")?,
            cu_launch_host_func: load_symbol(&library, b"cuLaunchHostFunc\0")?,
            _library: library,
        })
    }
}

fn load_symbol<T: Copy>(library: &Library, name: &'static [u8]) -> Result<T> {
    // SAFETY: Call sites use NUL-terminated CUDA symbol names and the matching ABI function type;
    // the returned pointer remains valid because `Api` retains `library`.
    let symbol = unsafe { library.get::<T>(name) }.map_err(|error| {
        let symbol_name = String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]);
        anyhow!("failed to resolve CUDA driver symbol {symbol_name}: {error}")
    })?;
    Ok(*symbol)
}
fn check_cuda(result: CuResult, operation: &str) -> Result<()> {
    if result == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(anyhow!("{operation} failed with CUDA result code {result}"))
    }
}
fn report_cleanup_error(operation: &str, result: CuResult) {
    if result != CUDA_SUCCESS {
        tracing::warn!(
            operation,
            result_code = result,
            "CUDA cleanup operation failed"
        );
    }
}
/// Selected CUDA device properties collected when creating a context.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub(super) struct DeviceInfo {
    pub(super) ordinal: c_int,
    pub(super) uuid: String,
    pub(super) name: String,
    pub(super) major: c_int,
    pub(super) minor: c_int,
    pub(super) total_bytes: usize,
    pub(super) driver_version: c_int,
}

fn query_device_info(
    api: &Api,
    device: CuDevice,
    ordinal: c_int,
    driver_version: c_int,
) -> Result<DeviceInfo> {
    let mut name_buffer = [0 as c_char; DEVICE_NAME_BUFFER_BYTES];
    // SAFETY: name_buffer provides the writable capacity passed to the driver.
    check_cuda(
        unsafe {
            (api.cu_device_get_name)(
                name_buffer.as_mut_ptr(),
                DEVICE_NAME_BUFFER_BYTES as c_int,
                device,
            )
        },
        "cuDeviceGetName",
    )?;
    let name = decode_c_string_buffer(&name_buffer);
    if name.is_empty() {
        bail!("cuDeviceGetName returned an empty name for CUDA device {ordinal}");
    }
    let mut uuid = CuUuid { bytes: [0; 16] };
    // SAFETY: uuid is a writable CUuuid output and device came from cuDeviceGet.
    check_cuda(
        unsafe { (api.cu_device_get_uuid_v2)(&mut uuid, device) },
        "cuDeviceGetUuid_v2",
    )?;
    let mut major = 0;
    let mut minor = 0;
    // SAFETY: Both integer outputs are writable and device came from cuDeviceGet.
    check_cuda(
        unsafe { (api.cu_device_compute_capability)(&mut major, &mut minor, device) },
        "cuDeviceComputeCapability",
    )?;
    let mut total_bytes = 0;
    // SAFETY: total_bytes is a valid writable size_t output location.
    check_cuda(
        unsafe { (api.cu_device_total_mem_v2)(&mut total_bytes, device) },
        "cuDeviceTotalMem_v2",
    )?;
    Ok(DeviceInfo {
        ordinal,
        uuid: format_uuid(&uuid.bytes),
        name,
        major,
        minor,
        total_bytes,
        driver_version,
    })
}

fn format_uuid(bytes: &[u8; 16]) -> String {
    format!(
        "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}
/// An owned CUDA context and the API table used to create it.
pub(super) struct Context {
    api: Api,
    raw: CuContext,
    info: DeviceInfo,
    pool: DevicePool,
    pub(super) memory_accounting: Accounting,
    ownership: Option<Ownership>,
    target_vmm_budget: Option<crate::engine::context_budget::ContextBudget>,
    // CUDA contexts are current-thread state; never move or share this wrapper across threads.
    _thread_bound: PhantomData<Rc<()>>,
}

impl Context {
    /// Load the Linux CUDA driver, select `device_ordinal`, and create its current context.
    pub(super) fn new(device_ordinal: c_int) -> Result<Self> {
        Self::with_flags(device_ordinal, 0)
    }
    /// As `new`, passing explicit `cuCtxCreate_v2` flags (e.g. a scheduling policy).
    pub(super) fn with_flags(device_ordinal: c_int, flags: c_uint) -> Result<Self> {
        graph::ensure_driver_operation_allowed("create context")?;
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (device_ordinal, flags);
            bail!("CUDA driver contexts are supported only on Linux")
        }
        #[cfg(target_os = "linux")]
        {
            if device_ordinal < 0 {
                bail!("CUDA device ordinal must be nonnegative, got {device_ordinal}");
            }
            let target_vmm_budget = context_budget::from_env()?;
            let api = Api::load()?;
            // SAFETY: `cuInit` takes only a flags value and the resolved pointer has the declared ABI.
            check_cuda(unsafe { (api.cu_init)(0) }, "cuInit")?;
            let mut driver_version = 0;
            // SAFETY: `driver_version` is a valid writable output location for the driver call.
            check_cuda(
                unsafe { (api.cu_driver_get_version)(&mut driver_version) },
                "cuDriverGetVersion",
            )?;
            let mut device = -1;
            // SAFETY: `device` is writable and the ordinal was checked above.
            check_cuda(
                unsafe { (api.cu_device_get)(&mut device, device_ordinal) },
                "cuDeviceGet",
            )?;
            let info = query_device_info(&api, device, device_ordinal, driver_version)?;
            let mut raw = ptr::null_mut();
            // SAFETY: `raw` is writable; `device` is a valid driver device handle.
            check_cuda(
                unsafe { (api.cu_ctx_create_v2)(&mut raw, flags, device) },
                "cuCtxCreate_v2",
            )?;
            if raw.is_null() {
                if let Some(observer) = Observer::active() {
                    observer.error("cuCtxCreate_v2", "success returned a null context");
                }
                bail!("cuCtxCreate_v2 succeeded but returned a null context");
            }
            let ownership = Observer::active().map(Ownership::acquired_context);
            if let Err(error) = CurrentContextGuard::adopt_current(&api, raw).pop() {
                if let Some(ownership) = &ownership {
                    ownership.error("restore context after creation", &error);
                }
                // SAFETY: `raw` is the context just created above; the library remains alive.
                let destroy_result = unsafe { (api.cu_ctx_destroy_v2)(raw) };
                if let Some(ownership) = &ownership {
                    ownership.destroyed_context(destroy_result);
                }
                report_cleanup_error(
                    "cuCtxDestroy_v2 after context restore failure",
                    destroy_result,
                );
                return Err(anyhow!(
                    "failed to restore the previous current context after cuCtxCreate_v2: {error}"
                ));
            }
            Ok(Self {
                api,
                raw,
                info,
                pool: DevicePool::from_env(),
                memory_accounting: Accounting::default(),
                ownership,
                target_vmm_budget,
                _thread_bound: PhantomData,
            })
        }
    }
    /// Return a copy of the selected device's immutable properties.
    pub(super) fn info(&self) -> DeviceInfo {
        self.info.clone()
    }
    /// Query SM count only for the opt-in benchmark clock lead.
    pub(super) fn benchmark_multiprocessors(&self) -> Result<u32> {
        type GetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
        let get_attribute: GetAttribute =
            load_symbol(&self.api._library, b"cuDeviceGetAttribute\0")?;
        let mut device = 0;
        let mut count = 0;
        // SAFETY: Both outputs are writable; ordinal is from this live context.
        // Attribute 16 is CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT.
        unsafe {
            check_cuda(
                (self.api.cu_device_get)(&mut device, self.info.ordinal),
                "cuDeviceGet for benchmark clock lead",
            )?;
            check_cuda(
                get_attribute(&mut count, 16, device),
                "cuDeviceGetAttribute multiprocessor count",
            )?;
        }
        Ok(u32::try_from(count)?)
    }
    /// Return currently free and total bytes visible to the current CUDA context.
    pub(super) fn memory(&self) -> Result<(usize, usize)> {
        graph::ensure_driver_operation_allowed("query memory")?;
        let _current_context = self.activate()?;
        let mut free_bytes = 0;
        let mut total_bytes = 0;
        // SAFETY: Both outputs are valid writable size_t locations; this context is still alive.
        check_cuda(
            unsafe { (self.api.cu_mem_get_info_v2)(&mut free_bytes, &mut total_bytes) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free_bytes, total_bytes))
    }
    /// Wait for work previously submitted to this context to finish.
    pub(super) fn synchronize(&self) -> Result<()> {
        graph::ensure_driver_operation_allowed("synchronize")?;
        let _current_context = self.activate()?;
        // SAFETY: The API call has no pointer arguments and this context remains alive.
        check_cuda(
            unsafe { (self.api.cu_ctx_synchronize)() },
            "cuCtxSynchronize",
        )
    }
    pub(super) fn activate(&self) -> Result<CurrentContextGuard<'_>> {
        CurrentContextGuard::push(&self.api, self.raw, self.ownership.as_ref())
            .inspect_err(|error| self.observe_error("activate context", error))
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        let parked = self.pool.drain();
        if !parked.is_empty() {
            match self.activate() {
                Ok(_current_context) => {
                    for (bytes, pointer) in parked {
                        // SAFETY: Each parked pointer is a live allocation owned only by this pool.
                        let result = unsafe { (self.api.cu_mem_free_v2)(pointer) };
                        if let Some(ownership) = &self.ownership {
                            ownership.freed_buffer(pointer, result);
                        }
                        if result == CUDA_SUCCESS {
                            self.memory_accounting
                                .free(Attribution::new(Category::PoolParked, bytes));
                        }
                        report_cleanup_error("cuMemFree_v2", result);
                    }
                }
                Err(error) => {
                    if let Some(ownership) = &self.ownership {
                        ownership.error("pool drain skipped: context activation failed", &error);
                    }
                }
            }
        }
        // SAFETY: This wrapper uniquely owns `raw`, is thread-bound, and `api` still owns libcuda.
        let result = unsafe { (self.api.cu_ctx_destroy_v2)(self.raw) };
        if let Some(ownership) = &self.ownership {
            ownership.destroyed_context(result);
        }
        report_cleanup_error("cuCtxDestroy_v2", result);
    }
}
/// A device allocation whose lifetime is bounded by its owning context.
pub(super) struct Buffer<'ctx> {
    context: &'ctx Context,
    pointer: CuDevicePtr,
    bytes: usize,
    attribution: Attribution,
    _thread_bound: PhantomData<Rc<()>>,
}
impl<'ctx> Buffer<'ctx> {
    /// Allocate `bytes` on the context's selected device.
    pub(super) fn new(context: &'ctx Context, bytes: usize) -> Result<Self> {
        Self::new_tagged(context, bytes, Category::Other)
    }
    pub(super) fn new_tagged(
        context: &'ctx Context,
        bytes: usize,
        category: Category,
    ) -> Result<Self> {
        Self::new_accounted(context, bytes, Attribution::new(category, bytes))
    }
    pub(super) fn new_accounted(
        context: &'ctx Context,
        bytes: usize,
        attribution: Attribution,
    ) -> Result<Self> {
        graph::ensure_driver_operation_allowed("allocate device memory")?;
        if bytes == 0 {
            bail!("CUDA buffer allocation size must be greater than zero");
        }
        if let Some(pointer) = context.pool.take(bytes) {
            context.memory_accounting.take(attribution);
            return Ok(Self {
                context,
                pointer,
                bytes,
                attribution,
                _thread_bound: PhantomData,
            });
        }
        let _current_context = context.activate()?;
        let mut pointer = 0;
        // SAFETY: `pointer` is writable and `bytes` is nonzero; the context remains alive.
        check_cuda(
            unsafe { (context.api.cu_mem_alloc_v2)(&mut pointer, bytes) },
            "cuMemAlloc_v2",
        )?;
        if pointer == 0 {
            if let Some(ownership) = &context.ownership {
                ownership.error("cuMemAlloc_v2", "success returned a null device pointer");
            }
            bail!("cuMemAlloc_v2 succeeded but returned a null device pointer");
        }
        context.memory_accounting.allocate(attribution);
        if let Some(ownership) = &context.ownership {
            ownership.acquired_buffer(pointer);
        }
        Ok(Self {
            context,
            pointer,
            bytes,
            attribution,
            _thread_bound: PhantomData,
        })
    }
    pub(super) fn context(&self) -> &'ctx Context {
        self.context
    }
    /// Return the CUDA device pointer as an integer for kernel argument construction.
    pub(super) fn pointer(&self) -> CuDevicePtr {
        self.pointer
    }
    /// Return the allocation size in bytes.
    pub(super) fn len(&self) -> usize {
        self.bytes
    }
    pub(super) fn attribution(&self) -> Attribution {
        self.attribution
    }
    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        std::ptr::eq(self.context, context)
    }
    /// Synchronous copy between disjoint allocations in this context.
    pub(super) fn copy_from_at(
        &self,
        offset: usize,
        source: &Buffer<'_>,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        graph::ensure_driver_operation_allowed("copy device memory")?;
        if !source.belongs_to(self.context) || self.pointer == source.pointer {
            bail!("CUDA device copy requires distinct allocations in the same CUDA context");
        }
        check_transfer_range(self.bytes, offset, bytes, "device copy destination")?;
        check_transfer_range(source.bytes, source_offset, bytes, "device copy source")?;
        if bytes == 0 {
            return Ok(());
        }
        let destination = checked_device_pointer_offset(self.pointer, offset, "device copy")?;
        let source = checked_device_pointer_offset(source.pointer, source_offset, "device copy")?;
        let _current_context = self.context.activate()?;
        // SAFETY: Distinct live allocations in the active context have checked
        // source/destination ranges, and this driver copy is synchronous.
        check_cuda(
            unsafe { (self.context.api.cu_memcpy_dtod_v2)(destination, source, bytes) },
            "cuMemcpyDtoD_v2",
        )
    }
    /// Copy host bytes into the beginning of this device allocation.
    pub(super) fn upload(&self, source: &[u8]) -> Result<()> {
        self.upload_at(0, source)
    }
    /// Copy host bytes into this allocation beginning at byte `offset`.
    pub(super) fn upload_at(&self, offset: usize, source: &[u8]) -> Result<()> {
        graph::ensure_driver_operation_allowed("upload")?;
        check_transfer_range(self.bytes, offset, source.len(), "upload")?;
        if source.is_empty() {
            return Ok(());
        }
        let destination = checked_device_pointer_offset(self.pointer, offset, "upload")?;
        let _current_context = self.context.activate()?;
        // SAFETY: The source is live through this synchronous copy, and the validated
        // range and checked device pointer cover every transferred byte.
        check_cuda(
            unsafe {
                (self.context.api.cu_memcpy_htod_v2)(
                    destination,
                    source.as_ptr().cast::<c_void>(),
                    source.len(),
                )
            },
            "cuMemcpyHtoD_v2",
        )
    }
    /// Set `bytes` bytes at `offset` to zero on the device; call `synchronize` before relying on it.
    pub(super) fn zero_at(&self, offset: usize, bytes: usize) -> Result<()> {
        graph::ensure_driver_operation_allowed("zero")?;
        check_transfer_range(self.bytes, offset, bytes, "zero")?;
        if bytes == 0 {
            return Ok(());
        }
        let memset = self
            .context
            .api
            .cu_memset_d8_v2
            .ok_or_else(|| anyhow!("CUDA driver does not export cuMemsetD8_v2"))?;
        let destination = checked_device_pointer_offset(self.pointer, offset, "zero")?;
        let _current_context = self.context.activate()?;
        // SAFETY: The validated range and checked device pointer lie inside this live allocation.
        check_cuda(unsafe { memset(destination, 0, bytes) }, "cuMemsetD8_v2")
    }
    /// Wait for all work in this allocation's context, including pending `zero_at` calls.
    pub(super) fn synchronize(&self) -> Result<()> {
        self.context.synchronize()
    }
    /// Copy bytes from the beginning of this device allocation into `destination`.
    pub(super) fn download(&self, destination: &mut [u8]) -> Result<()> {
        self.download_at(0, destination)
    }
    /// Copy bytes from this allocation beginning at byte `offset` into `destination`.
    pub(super) fn download_at(&self, offset: usize, destination: &mut [u8]) -> Result<()> {
        graph::ensure_driver_operation_allowed("download")?;
        check_transfer_range(self.bytes, offset, destination.len(), "download")?;
        if destination.is_empty() {
            return Ok(());
        }
        let source = checked_device_pointer_offset(self.pointer, offset, "download")?;
        let _current_context = self.context.activate()?;
        // SAFETY: The destination is writable through this synchronous copy, and
        // the validated range and checked device pointer cover every transferred byte.
        check_cuda(
            unsafe {
                (self.context.api.cu_memcpy_dtoh_v2)(
                    destination.as_mut_ptr().cast::<c_void>(),
                    source,
                    destination.len(),
                )
            },
            "cuMemcpyDtoH_v2",
        )
    }
}
impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        if self.context.pool.park(self.bytes, self.pointer) {
            self.context.memory_accounting.park(self.attribution);
            return;
        }
        match self.context.activate() {
            Ok(_current_context) => {
                // SAFETY: This wrapper uniquely owns the allocation and its context is current.
                let result = unsafe { (self.context.api.cu_mem_free_v2)(self.pointer) };
                if let Some(ownership) = &self.context.ownership {
                    ownership.freed_buffer(self.pointer, result);
                }
                if result == CUDA_SUCCESS {
                    self.context.memory_accounting.free(self.attribution);
                }
                report_cleanup_error("cuMemFree_v2", result);
            }
            Err(error) => {
                if let Some(ownership) = &self.context.ownership {
                    ownership.error("buffer free skipped: context activation failed", &error);
                }
                tracing::warn!(error = %error, "failed to activate CUDA context before freeing buffer");
            }
        }
    }
}

/// A loaded PTX module that unloads before its borrowed context can be dropped.
pub(super) struct Module<'ctx> {
    context: &'ctx Context,
    raw: CuModule,
    jit_log: String,
    functions: function_cache::FunctionCache,
    max_threads: launch_limits::MaxThreadsCache,
    /// `MESH_SPECIALIZE_PDL` verify scope applies to this module's verify entries.
    pdl_verify: bool,
    resource: Option<Resource>,
    _thread_bound: PhantomData<Rc<()>>,
}
impl<'ctx> Module<'ctx> {
    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        std::ptr::eq(self.context, context)
    }
    /// JIT-load PTX with bounded information and error logs.
    pub(super) fn load(context: &'ctx Context, ptx: &str) -> Result<Self> {
        Self::load_with_register_limit(context, ptx, None)
    }

    /// Whether verify-forward launches of this module's verify entries take PDL.
    pub(super) fn pdl_verify_applied(&self) -> bool {
        self.pdl_verify
    }
    /// Return the bounded, labeled JIT information and error logs.
    pub(super) fn jit_log(&self) -> &str {
        &self.jit_log
    }
    /// Resolve a named kernel function from this module; the driver is asked once per name.
    pub(super) fn function<'module>(&'module self, name: &str) -> Result<Function<'module, 'ctx>> {
        graph::ensure_driver_operation_allowed("resolve function")?;
        let (raw, name) = self.functions.get_or_resolve(name, |name| {
            let _current_context = self.context.activate()?;
            let mut raw = ptr::null_mut();
            // SAFETY: `raw` is writable, `name` is NUL-terminated, and the borrowed module is alive.
            check_cuda(
                unsafe {
                    (self.context.api.cu_module_get_function)(&mut raw, self.raw, name.as_ptr())
                },
                "cuModuleGetFunction",
            )?;
            if raw.is_null() {
                bail!("cuModuleGetFunction succeeded but returned a null function");
            }
            Ok(raw)
        })?;
        Ok(Function {
            module: self,
            raw,
            pdl_wait: crate::kernels::pdl::ENTRIES.contains(&name.to_str()?),
            pdl_verify: self.pdl_verify
                && crate::kernels::pdl::VERIFY_ENTRIES.contains(&name.to_str()?),
            name,
            _thread_bound: PhantomData,
        })
    }
}
impl Drop for Module<'_> {
    fn drop(&mut self) {
        match self.context.activate() {
            Ok(_current_context) => {
                // SAFETY: This wrapper uniquely owns the module and its context is current.
                let result = unsafe { (self.context.api.cu_module_unload)(self.raw) };
                self.context.observe_released(self.resource, result);
                report_cleanup_error("cuModuleUnload", result);
            }
            Err(error) => {
                self.context.observe_error("module unload skipped", &error);
                tracing::warn!(error = %error, "failed to activate CUDA context before unloading module");
            }
        }
    }
}
/// Resource values reported by CUDA for a compiled function.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub(super) struct FunctionResources {
    pub(super) registers: c_int,
    pub(super) static_shared_bytes: c_int,
    pub(super) local_bytes: c_int,
    pub(super) max_threads_per_block: c_int,
}
/// A function handle that cannot outlive the module from which it was resolved.
pub(super) struct Function<'module, 'ctx> {
    module: &'module Module<'ctx>,
    raw: CuFunction,
    pdl_wait: bool,
    pdl_verify: bool,
    name: Rc<CStr>,
    _thread_bound: PhantomData<Rc<()>>,
}
impl Function<'_, '_> {
    /// Launch this function on CUDA's default stream.
    ///
    /// # Safety
    /// Each element of `args` must point to live, correctly aligned host storage containing one
    /// argument value of the exact type and size expected by the kernel. Those host argument
    /// values are read during this call. Any device pointers encoded in them must remain allocated
    /// until the asynchronous kernel launch has completed. The supplied dimensions must also be
    /// valid for this function and device.
    pub(super) unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        graph::ensure_default_stream_launch_allowed(self.module.context)?;
        if grid.contains(&0) {
            bail!("CUDA launch grid dimensions must all be nonzero");
        }
        if block.contains(&0) {
            bail!("CUDA launch block dimensions must all be nonzero");
        }
        let _current_context = self.module.context.activate()?;
        let kernel_params = if args.is_empty() {
            ptr::null_mut()
        } else {
            args.as_mut_ptr()
        };
        let timing = super::launch_profile::begin(
            self.module.context,
            self.name.to_str()?,
            grid,
            block,
            shared_bytes,
        )?;
        // SAFETY: The caller upholds the documented kernel argument and lifetime contract; the
        // function's module and context remain borrowed and valid for this call.
        check_cuda(
            unsafe {
                (self.module.context.api.cu_launch_kernel)(
                    self.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared_bytes,
                    ptr::null_mut(),
                    kernel_params,
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )?;
        if let Some(timing) = timing {
            timing.finish()?;
        }
        Ok(())
    }
    fn attribute(&self, attribute: c_int, label: &str) -> Result<c_int> {
        let _current_context = self.module.context.activate()?;
        let mut value = 0;
        let api = &self.module.context.api;
        // SAFETY: `value` is a writable output and `raw` is a live function from the borrowed module.
        match unsafe { (api.cu_func_get_attribute)(&mut value, attribute, self.raw) } {
            CUDA_SUCCESS => Ok(value),
            result => bail!("cuFuncGetAttribute ({label}) failed with CUDA result code {result}"),
        }
    }
}
/// A CUDA event that belongs to and borrows its context.
pub(super) struct Event<'ctx> {
    context: &'ctx Context,
    raw: CuEvent,
    resource: Option<Resource>,
    _thread_bound: PhantomData<Rc<()>>,
}
impl<'ctx> Event<'ctx> {
    /// Create an event suitable for recording on the default stream.
    pub(super) fn new(context: &'ctx Context) -> Result<Self> {
        graph::ensure_driver_operation_allowed("create event")?;
        let _current_context = context.activate()?;
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is writable; flags zero requests a standard CUDA event.
        check_cuda(
            unsafe { (context.api.cu_event_create)(&mut raw, 0) },
            "cuEventCreate",
        )?;
        if raw.is_null() {
            context.observe_error("cuEventCreate", "success returned a null event");
            bail!("cuEventCreate succeeded but returned a null event");
        }
        Ok(Self {
            context,
            raw,
            resource: context.observe_acquired(ResourceKind::Event),
            _thread_bound: PhantomData,
        })
    }
    /// Record this event on CUDA's default stream.
    pub(super) fn record(&self) -> Result<()> {
        self.record_on(ptr::null_mut())
    }
    /// Record this event on `stream` (null selects the default stream); `stream` must be live
    /// in this event's context and not capturing.
    pub(super) fn record_on(&self, stream: CuStream) -> Result<()> {
        graph::ensure_driver_operation_allowed("record event")?;
        let _current_context = self.context.activate()?;
        // SAFETY: The event and its context are live; the caller passes a live stream or null.
        check_cuda(
            unsafe { (self.context.api.cu_event_record)(self.raw, stream) },
            "cuEventRecord",
        )
    }
    /// Observe completion without waiting. The caller must first record the event
    /// after its work; querying an unrecorded event proves no submitted completion.
    pub(super) fn query(&self) -> Result<std::task::Poll<()>> {
        graph::ensure_driver_operation_allowed("query event")?;
        let _current_context = self.context.activate()?;
        // SAFETY: The event is live and belongs to the borrowed, current context.
        event_query::query_result(unsafe { (self.context.api.cu_event_query)(self.raw) })
    }
    /// Wait until work recorded before this event has completed.
    pub(super) fn synchronize(&self) -> Result<()> {
        graph::ensure_driver_operation_allowed("synchronize")?;
        let _current_context = self.context.activate()?;
        // SAFETY: The event is live and belongs to the borrowed context.
        check_cuda(
            unsafe { (self.context.api.cu_event_synchronize)(self.raw) },
            "cuEventSynchronize",
        )
    }
    /// Return elapsed milliseconds from `start` to this event.
    pub(super) fn elapsed_since(&self, start: &Event<'ctx>) -> Result<f32> {
        graph::ensure_driver_operation_allowed("read event timing")?;
        if !ptr::eq(self.context, start.context) {
            bail!("CUDA event elapsed time requires events from the same context");
        }
        let _current_context = self.context.activate()?;
        let mut milliseconds = 0.0;
        // SAFETY: Both events are live in the same context; `milliseconds` is writable output.
        check_cuda(
            unsafe {
                (self.context.api.cu_event_elapsed_time)(&mut milliseconds, start.raw, self.raw)
            },
            "cuEventElapsedTime",
        )?;
        Ok(milliseconds)
    }
}
impl Drop for Event<'_> {
    fn drop(&mut self) {
        match self.context.activate() {
            Ok(_current_context) => {
                // SAFETY: This wrapper uniquely owns the event and its context is current.
                let result = unsafe { (self.context.api.cu_event_destroy_v2)(self.raw) };
                self.context.observe_released(self.resource, result);
                report_cleanup_error("cuEventDestroy_v2", result);
            }
            Err(error) => {
                self.context.observe_error("event destroy skipped", &error);
                tracing::warn!(error = %error, "failed to activate CUDA context before destroying event");
            }
        }
    }
}

fn decode_c_string_buffer(buffer: &[c_char]) -> String {
    let length = buffer
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(buffer.len());
    let bytes: Vec<u8> = buffer[..length]
        .iter()
        .map(|byte| byte.to_ne_bytes()[0])
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
fn format_jit_logs(info_log: &str, error_log: &str) -> String {
    match (info_log.is_empty(), error_log.is_empty()) {
        (true, true) => String::new(),
        (false, true) => format!("info: {info_log}"),
        (true, false) => format!("error: {error_log}"),
        (false, false) => format!("info: {info_log}\nerror: {error_log}"),
    }
}

#[cfg(test)]
#[path = "driver_tests.rs"]
mod tests;
