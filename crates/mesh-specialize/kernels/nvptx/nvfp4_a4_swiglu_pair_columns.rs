use crate::nvfp4_a4_swiglu_tma::{fragment, ptx};
#[path = "nvfp4_a4_swiglu_pair_columns/consumer.rs"]
mod consumer;
#[path = "nvfp4_a4_swiglu/epilogue.rs"]
mod epilogue;
#[path = "nvfp4_a4_swiglu_pair_columns/pipeline.rs"]
mod pipeline;
use pipeline::{Maps, STAGES, Work, empty, full};

pub const SHARED_BYTES: u32 = pipeline::SHARED_BYTES;

/// Private pair-column consumer of the default `_ldm` pipeline.
///
/// # Safety
/// SM120a, grid [n/64, ceil(m/256), 1], block [256,1,1], dynamic shared 91,200
/// bytes with the function limit raised. Token-fast raster, three code stages,
/// two scale slots, no register cap. K is a multiple of 256 and >=384; N is a
/// multiple of 64; factor is positive finite. Output covers m*n BF16, aligned 16B.
/// Six legacy operand pointers are unused. Six maps are aligned 64B, encoded 128B
/// CUtensorMaps, u8 rank 2, stride-1 elements, zero OOB fill, no interleave or L2
/// promotion, with aligned 16B allocation bases:
/// A [k/2,m], stride k/2, box [64,256], 64B swizzle;
/// gate/up [k/2,n], stride k/2, box [64,64], 64B swizzle;
/// SA [k/16,m], stride k/16, box [16,256], no swizzle;
/// gate/up SW [256,2*ceil(n/128)*(k/64)], stride 256, box [256,8], no swizzle.
/// SW uses native M128x4 tiles, N padded to 128. All buffers/maps remain live
/// and disjoint until completion. Coordinate arithmetic must fit i32/u32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_tma_ldm_pair_columns(
    _a: *const u8,
    _sa: *const u8,
    _gate_w: *const u8,
    _gate_sw: *const u8,
    _up_w: *const u8,
    _up_sw: *const u8,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
    map_a: *const u8,
    map_sa: *const u8,
    map_gate: *const u8,
    map_gate_sw: *const u8,
    map_up: *const u8,
    map_up_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384 || tile_n * 64 >= n || tile_m * 256 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work {
        base,
        row: tile_m * 256,
        channel: tile_n * 64,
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
        w: [map_gate, map_up],
        sw: [map_gate_sw, map_up_sw],
    };
    let epilogue = epilogue::Epilogue {
        shared: base,
        factor: global_factor,
        out,
        shape: [m, n],
        origin: [work.row, work.channel],
    };
    // SAFETY: All 256 threads call uniformly after initialization; maps/output obey entry contract.
    unsafe { consumer::consume(maps, work, epilogue, thread) };
}
