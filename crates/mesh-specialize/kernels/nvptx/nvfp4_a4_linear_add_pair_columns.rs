#[path = "nvfp4_a4_linear_add_pair_columns/consumer.rs"]
mod consumer;
#[path = "nvfp4_a4_linear_add/epilogue.rs"]
mod epilogue;
#[path = "nvfp4_a4_linear_add_pair_columns/pipeline.rs"]
mod pipeline;

use crate::nvfp4_a4_swiglu_tma::ptx;
use pipeline::{Maps, STAGES, Work, empty, full};
pub const SHARED_BYTES: u32 = pipeline::SHARED_BYTES;

/// Private operand-scheduling candidate against default tma128_ldm.
///
/// # Safety
/// SM120a, grid [n/128, ceil(m/128), 1], token-fast raster, block [256,1,1],
/// 83,008 dynamic shared bytes with the function limit raised. n is a positive
/// multiple of 128; k is a multiple of 256 and at least 512; factor positive finite.
/// residual/out cover m*n BF16 values, 16-byte aligned, disjoint or exactly equal.
/// Partial overlap is forbidden. All residual tile reads precede all tile stores.
/// The first four legacy pointers are unused. Maps are 64-byte-aligned encoded
/// 128-byte CUtensorMaps, u8 rank 2, zero OOB fill, element strides 1:
/// map_a [k/2,m] and map_w [k/2,n], box [64,128], swizzle 64B;
/// map_sa [k/16,m], box [16,128], unswizzled;
/// map_sw [256,2*(n/128)*(k/64)], stride 256, box [256,8], unswizzled,
/// containing the unchanged native M128x4 weight scales. Allocations live through
/// completion. Output is BF16 RNE of ADD.RN(MUL.RN(acc,factor), residual), not FMA.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_tma128_ldm_pair_columns(
    _a: *const u8,
    _w: *const u8,
    _sa: *const u8,
    _sw: *const u8,
    residual: *const u16,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
    map_a: *const u8,
    map_sa: *const u8,
    map_w: *const u8,
    map_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 512 || tile_n * 128 >= n || tile_m * 128 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work {
        base,
        row: tile_m * 128,
        column: tile_n * 128,
        k,
    };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let maps = Maps {
        a: map_a,
        sa: map_sa,
        w: map_w,
        sw: map_sw,
    };
    let epilogue = epilogue::Epilogue {
        shared: base,
        factor: global_factor,
        residual,
        out,
        shape: [m, n],
        origin: [work.row, work.column],
    };
    // SAFETY: CTA-uniform call after init; unchanged maps, geometry, and output contract.
    unsafe { consumer::consume(maps, work, epilogue, thread) };
}
