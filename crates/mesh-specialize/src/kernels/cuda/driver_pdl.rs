//! CUDA 12.3 graph PDL launch ABI. Uninstrumented entries never receive the attribute.
use super::{Context, CuFunction, CuResult, CuStream, Function, load_symbol};
use crate::kernels::pdl::{self, Mode};
use anyhow::{Result, ensure};
use libloading::Library;
use std::ffi::{c_uint, c_void};

// CUDA's attribute union is 64 bytes with 8-byte alignment on the Linux 64-bit ABI.
#[repr(C, align(8))]
struct Attribute {
    id: c_uint,
    padding: c_uint,
    value: [u32; 16],
}

#[repr(C)]
pub(super) struct Config {
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    stream: CuStream,
    attrs: *mut Attribute,
    count: u32,
}

pub(super) type Launch =
    unsafe extern "C" fn(*const Config, CuFunction, *mut *mut c_void, *mut *mut c_void) -> CuResult;

const _: () = {
    assert!(std::mem::size_of::<Attribute>() == 72);
    assert!(std::mem::offset_of!(Attribute, value) == 8);
    assert!(std::mem::size_of::<Config>() == 56);
    assert!(std::mem::offset_of!(Config, stream) == 32);
    assert!(std::mem::offset_of!(Config, attrs) == 40);
};

/// # Safety
/// Same exact argument, context, dimension and retained-owner contract as the
/// ordinary launch. The caller must have checked stream capture ownership.
pub(super) unsafe fn launch(
    function: &Function<'_, '_>,
    geometry: ([u32; 3], [u32; 3], u32),
    stream: CuStream,
    args: *mut *mut c_void,
    enabled: bool,
) -> Result<CuResult> {
    let (grid, block, shared) = geometry;
    let api = &function.module.context.api;
    if !enabled {
        // SAFETY: Forward the caller's ordinary CUDA launch contract unchanged.
        return Ok(unsafe {
            (api.cu_launch_kernel)(
                function.raw,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared,
                stream,
                args,
                std::ptr::null_mut(),
            )
        });
    }
    ensure!(
        function.pdl_wait || function.pdl_verify,
        "PDL launch requires an audited per-entry wait flag"
    );
    let launch = api
        .cu_launch_kernel_ex
        .ok_or_else(|| anyhow::anyhow!("{} requires cuLaunchKernelEx", pdl::ENV))?;
    let mut attribute = Attribute {
        id: 6,
        padding: 0,
        value: [0; 16],
    };
    attribute.value[0] = 1;
    let config = Config {
        grid,
        block,
        shared,
        stream,
        attrs: &mut attribute,
        count: 1,
    };
    // SAFETY: repr(C) layout mirrors CUDA 13.4 cuda.h; stack argument storage is
    // live until return, and CUDA copies it into the captured kernel node.
    Ok(unsafe { launch(&config, function.raw, args, std::ptr::null_mut()) })
}

/// `off` never resolves `cuLaunchKernelEx`; `auto` tolerates its absence (the verify
/// scope then stays off); explicit modes require it.
pub(super) fn load_launch(library: &Library) -> Result<Option<Launch>> {
    Ok(match pdl::current()? {
        Mode::Off => None,
        Mode::Auto => load_symbol(library, b"cuLaunchKernelEx\0").ok(),
        Mode::Draft | Mode::Verify | Mode::All => {
            Some(load_symbol(library, b"cuLaunchKernelEx\0")?)
        }
    })
}

/// Validate a module load for the selected mode and return whether its verify entries
/// take the attribute. Explicit modes fail on an ineligible device or stale PTX; `auto`
/// returns false instead.
pub(super) fn module_verify(context: &Context, ptx: &str) -> Result<bool> {
    let mode = pdl::current()?;
    let info = context.info();
    let device = pdl::device_supports(info.major, info.driver_version);
    ensure!(
        matches!(mode, Mode::Off | Mode::Auto) || device,
        "{} requires compute capability >=9.0 and CUDA driver API >=12.3",
        pdl::ENV
    );
    pdl::validate_ptx(ptx, mode)?;
    Ok(mode.verify_applies(
        device,
        context.api.cu_launch_kernel_ex.is_some(),
        mode != Mode::Auto || pdl::verify_ptx_ready(ptx),
    ))
}
