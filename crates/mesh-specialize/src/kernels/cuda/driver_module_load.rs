//! Module JIT loading: the register-limit and opt-in launch-bounds loader variants, the two
//! process-fixed launch-bounds flag reads, and the shared PTX preparation and `cuModuleLoadDataEx`.
use super::{
    CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CU_JIT_LOG_VERBOSE, CUDA_SUCCESS, Context,
    JIT_LOG_BUFFER_BYTES, Module, ResourceKind, decode_c_string_buffer, format_jit_logs,
    function_cache, graph, launch_limits, pdl,
};
use anyhow::{Result, anyhow, bail};
use std::ffi::{CString, c_char, c_uint, c_void};
use std::marker::PhantomData;
use std::ptr;

impl<'ctx> Module<'ctx> {
    /// Specify the JIT register limit for an explicit register-budget experiment.
    /// This is a compiler limit; callers must inspect the actual function resource
    /// count before relying on it for `setmaxnreg` preconditions.
    pub(in crate::kernels::cuda) fn load_with_register_limit(
        context: &'ctx Context,
        ptx: &str,
        register_limit: Option<u32>,
    ) -> Result<Self> {
        let bounds = crate::kernels::ptx_launch_bounds::fp8_prefill_bounds::process_flag()?;
        let prefill = crate::kernels::ptx_launch_bounds::prefill_launch_bounds::process_flag()?;
        Self::load_prepared(context, ptx, register_limit, [bounds, prefill])
    }

    /// Load with the FP8 prefill launch bounds set explicitly, ignoring the process flag.
    pub(in crate::kernels::cuda) fn load_with_fp8_prefill_bounds(
        context: &'ctx Context,
        ptx: &str,
        fp8_prefill_bounds: bool,
    ) -> Result<Self> {
        Self::load_prepared(context, ptx, None, [fp8_prefill_bounds, false])
    }

    /// Load with the NVFP4 down / FP8 SwiGLU prefill launch bounds
    /// (`MESH_SPECIALIZE_PREFILL_LAUNCH_BOUNDS`) set explicitly, ignoring both process flags.
    pub(in crate::kernels::cuda) fn load_with_prefill_launch_bounds(
        context: &'ctx Context,
        ptx: &str,
        prefill_launch_bounds: bool,
    ) -> Result<Self> {
        Self::load_prepared(context, ptx, None, [false, prefill_launch_bounds])
    }

    /// `[fp8_prefill_bounds, prefill_launch_bounds]` select the two opt-in header sets.
    fn load_prepared(
        context: &'ctx Context,
        ptx: &str,
        register_limit: Option<u32>,
        [fp8_prefill_bounds, prefill_launch_bounds]: [bool; 2],
    ) -> Result<Self> {
        graph::ensure_driver_operation_allowed("load module")?;
        let pdl_verify = pdl::module_verify(context, ptx)?;
        if register_limit.is_some_and(|limit| !(24..=256).contains(&limit) || limit % 8 != 0) {
            bail!("register limit must be a multiple of eight from 24 through 256");
        }
        let ptx = crate::kernels::ptx_diagnostics::prepare_ptx_bounded(
            ptx,
            fp8_prefill_bounds,
            prefill_launch_bounds,
        )?;
        let ptx = CString::new(ptx.as_str())
            .map_err(|error| anyhow!("PTX contains an interior NUL: {error}"))?;
        let mut info_buffer = vec![0 as c_char; JIT_LOG_BUFFER_BYTES];
        let mut error_buffer = vec![0 as c_char; JIT_LOG_BUFFER_BYTES];
        let mut options = vec![
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_LOG_VERBOSE,
        ];
        let mut option_values = vec![
            info_buffer.as_mut_ptr().cast::<c_void>(),
            ptr::without_provenance_mut::<c_void>(JIT_LOG_BUFFER_BYTES),
            error_buffer.as_mut_ptr().cast::<c_void>(),
            ptr::without_provenance_mut::<c_void>(JIT_LOG_BUFFER_BYTES),
            ptr::without_provenance_mut::<c_void>(1),
        ];
        if let Some(limit) = register_limit {
            options.push(0); // CU_JIT_MAX_REGISTERS
            option_values.push(ptr::without_provenance_mut::<c_void>(limit as usize));
        }
        let mut raw = ptr::null_mut();
        let _current_context = context.activate()?;
        // SAFETY: PTX and the two log buffers stay live for this call. CUDA's JIT size and verbose
        // values are scalar integers encoded as pointer-sized option values; the context is alive.
        let result = unsafe {
            (context.api.cu_module_load_data_ex)(
                &mut raw,
                ptx.as_ptr().cast::<c_void>(),
                options.len() as c_uint,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
            )
        };
        let info_log = decode_c_string_buffer(&info_buffer);
        let error_log = decode_c_string_buffer(&error_buffer);
        let jit_log = format_jit_logs(&info_log, &error_log);
        if result != CUDA_SUCCESS {
            if !raw.is_null() {
                // Not unloaded here, so the observed lifetime stays unbalanced.
                context.observe_error("cuModuleLoadDataEx", "failure returned a module handle");
            }
            bail!("cuModuleLoadDataEx failed with CUDA result code {result}; JIT logs: {jit_log}");
        }
        if raw.is_null() {
            context.observe_error("cuModuleLoadDataEx", "success returned a null module");
            bail!("cuModuleLoadDataEx succeeded but returned a null module; JIT logs: {jit_log}");
        }
        Ok(Self {
            context,
            raw,
            jit_log,
            functions: function_cache::FunctionCache::default(),
            max_threads: launch_limits::MaxThreadsCache::default(),
            pdl_verify,
            resource: context.observe_acquired(ResourceKind::Module),
            _thread_bound: PhantomData,
        })
    }
}
