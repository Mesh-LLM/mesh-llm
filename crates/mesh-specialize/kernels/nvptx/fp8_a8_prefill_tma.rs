// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/fp8/fp8_a8_tma_mma.cuh
// (+ common/mbarrier.cuh) and from NInfer e31bc99b fp8_a8_mma.cuh via `fp8_a8_prefill`.
// Modification notice: Rust NVPTX port of `Fp8A8TmaMmaSchedule<64,128,128,2,4,3,1>` that
// keeps the arithmetic of `fp8_a8_prefill_ninfer` untouched (same 64x128 tile, same
// ldmatrix fragment mapping, same MMA sequence, same epilogue) and replaces only the data
// movement: two cp.async stages become three TMA + mbarrier stages. Deviations from
// NInfer: no producer warp (thread 0 of the block issues tiles after its own empty-barrier
// wait, as in `nvfp4_a4_linear_add_tma`), the TMA destination is `.shared::cta` and maps are
// reached through global pointers (shared `ptx` helpers), token tails use TMA out-of-bounds
// zero fill instead of NInfer's `FullTokens` specialisation, there is no split-K, and the
// kernel also writes the FP32 unrounded output of `fp8_a8_prefill_ninfer`.
use crate::fp8_a8_prefill::instructions::{Layout, mma, mma_mxf8};
use crate::nvfp4_a4_swiglu_tma::ptx;
#[path = "fp8_a8_prefill/epilogue.rs"]
mod epilogue;
#[path = "fp8_a8_prefill_tma_producer.rs"]
mod producer;
#[path = "fp8_a8_prefill_tma_wait_hint.rs"]
mod wait_hint;

/// 64 tokens x 128 K bytes.
const STAGE_A: u32 = 64 * 128;
/// Activation box plus 128 weight rows x 128 K bytes.
const STAGE_BYTES: u32 = STAGE_A + 128 * 128;

/// Dynamic shared bytes for `stages` pipeline stages: 1,024 of base-alignment slack, the
/// 24,576-byte stages and `2 * stages` 8-byte mbarriers rounded to 64. The 64 x 136 BF16
/// epilogue tile (17,408) aliases stage 0 after the last MMA read.
pub const fn shared_bytes(stages: u32) -> u32 {
    1024 + stages * STAGE_BYTES + 64
}
pub const SHARED_BYTES: u32 = shared_bytes(3);
const _: () = assert!(SHARED_BYTES == 74_816 && shared_bytes(4) == 99_392);
const _: () = assert!(64 * 136 * 2 <= 2 * STAGE_BYTES);
/// Two stages without alignment slack (the extern is 1,024-aligned): 49,216 bytes, so two
/// CTAs fit one SM's 102,400 bytes including the 1,024 reserved per CTA.
pub const S2_SHARED_BYTES: u32 = 2 * STAGE_BYTES + 64;
const _: () = assert!(2 * (S2_SHARED_BYTES + 1024) <= 102_400);

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    w: *const u8,
}

#[derive(Clone, Copy)]
struct Work {
    base: u32,
    token_begin: u32,
    row_begin: u32,
    k: u32,
}

#[inline(always)]
fn full<const STAGES: u32>(base: u32, stage: u32) -> u32 {
    base + STAGES * STAGE_BYTES + 8 * stage
}

#[inline(always)]
fn empty<const STAGES: u32>(base: u32, stage: u32) -> u32 {
    base + STAGES * STAGE_BYTES + 8 * (STAGES + stage)
}

/// Issues K128 tile `k_tile`: one 64-token activation box and one 128-row weight box.
///
/// # Safety
/// Thread 0 only, after barrier init, and (for `k_tile >= STAGES`) after the empty
/// barrier of tile `k_tile - STAGES` completed; maps encoded per the entry contract.
#[inline(always)]
unsafe fn issue<const STAGES: u32>(maps: Maps, work: Work, k_tile: u32) {
    let barrier = full::<STAGES>(work.base, k_tile % STAGES);
    // The full box bytes count toward the transaction even where OOB rows are zero filled.
    ptx::expect_tx(barrier, STAGE_BYTES);
    let stage = work.base + (k_tile % STAGES) * STAGE_BYTES;
    let k = (k_tile * 128) as i32;
    // SAFETY: The empty wait retired every reader of this stage; both destinations are
    // 1,024-aligned boxes inside it and `barrier` is its initialized full barrier.
    unsafe {
        ptx::load_tile([stage, barrier], maps.a, [k, work.token_begin as i32]);
        ptx::load_tile([stage + STAGE_A, barrier], maps.w, [k, work.row_begin as i32]);
    }
}

/// Eight warps (2 along tokens x 4 along weight rows), each 32 tokens x 32 rows. The
/// per-output K order is tile, K32 step, exactly as `fp8_a8_prefill_ninfer`.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps` and the epilogue pointers.
#[inline(always)]
unsafe fn consume<const MXF8: bool, const STAGES: u32>(
    maps: Maps, work: Work, output: &epilogue::Output, thread: u32,
) {
    let lane = thread & 31;
    let warp = thread / 32;
    let fragments = Layout { lane, warp_token: warp / 4, warp_row: warp % 4 };
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES.min(tiles) {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
            unsafe { issue::<STAGES>(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    let mut accumulators = [[0.0_f32; 4]; 8];
    for k_tile in 0..tiles {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full::<STAGES>(work.base, stage), (k_tile / STAGES) & 1);
        let activation = work.base + stage * STAGE_BYTES;
        let weight = activation + STAGE_A;
        let f0 = fragments.load(activation, weight, 0);
        // Literal accumulator indices survive Rust codegen without indexed local depots.
        // `MXF8` is a const generic, so each entry keeps exactly one MMA form.
        let mma = |a: [u32; 4], b: [u32; 2], c: [f32; 4]| {
            if MXF8 { mma_mxf8(a, b, c) } else { mma(a, b, c) }
        };
        macro_rules! compute {
            ($f:ident) => {{
                accumulators[0] = mma($f.a0, $f.b0, accumulators[0]);
                accumulators[1] = mma($f.a0, $f.b1, accumulators[1]);
                accumulators[2] = mma($f.a0, $f.b2, accumulators[2]);
                accumulators[3] = mma($f.a0, $f.b3, accumulators[3]);
                accumulators[4] = mma($f.a1, $f.b0, accumulators[4]);
                accumulators[5] = mma($f.a1, $f.b1, accumulators[5]);
                accumulators[6] = mma($f.a1, $f.b2, accumulators[6]);
                accumulators[7] = mma($f.a1, $f.b3, accumulators[7]);
            }};
        }
        // Ping-pong fragments: load the next K32 before computing the current K32.
        let f1 = fragments.load(activation, weight, 1);
        compute!(f0);
        let f2 = fragments.load(activation, weight, 2);
        compute!(f1);
        let f3 = fragments.load(activation, weight, 3);
        compute!(f2);
        compute!(f3);
        // Release only after every lane of this warp has finished its shared reads.
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty::<STAGES>(work.base, stage));
        }
        // Thread 0 refills the stage once all eight warps released it (no register
        // room for a producer warp); the warp sync reconverges warp 0.
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(empty::<STAGES>(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { issue::<STAGES>(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    // The epilogue tile aliases the stages: every warp finishes reading first. All
    // issued TMA loads were waited on by every thread, so none is still in flight.
    // Loaded before the barrier so the global reads overlap it.
    // SAFETY: The entry contract covers the row and weight scales of this tile.
    let scales = unsafe { output.scales() };
    ptx::sync_consumers();
    macro_rules! store {
        ($index:literal, $token:literal, $row:literal) => {
            // SAFETY: Each lane owns distinct accumulator coordinates; M tails are guarded.
            unsafe { output.stage::<$token, $row>(&scales, accumulators[$index]) };
        };
    }
    store!(0, 0, 0);
    store!(1, 0, 1);
    store!(2, 0, 2);
    store!(3, 0, 3);
    store!(4, 1, 0);
    store!(5, 1, 1);
    store!(6, 1, 2);
    store!(7, 1, 3);
    ptx::sync_consumers();
    // SAFETY: All BF16 pairs are staged; vector stores guard the public token extent.
    unsafe { output.finish(thread) };
}

macro_rules! tma_entry {
    ($(#[$doc:meta])* $name:ident, $mxf8:literal, $stages:literal) => {
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            _a: *const u8,
            _w: *const u8,
            row_scales: *const f32,
            weight_scales: *const u16,
            out: *mut u16,
            unrounded: *mut f32,
            m: u32,
            n: u32,
            k: u32,
            map_a: *const u8,
            map_w: *const u8,
        ) {
            if m == 0 || n % 128 != 0 || k % 128 != 0 || k == 0 {
                return;
            }
            let [thread, block, ..] = ptx::coordinates();
            let token_tiles = m.div_ceil(64);
            if block >= token_tiles * (n / 128) {
                return;
            }
            // TokenFast raster, as in the pinned instance and `fp8_a8_prefill_ninfer`.
            let token_begin = (block % token_tiles) * 64;
            let row_begin = (block / token_tiles) * 128;
            let base = (ptx::shared_base() + 1023) & !1023;
            if thread == 0 {
                for stage in 0..$stages {
                    ptx::init_barrier(full::<$stages>(base, stage), 1);
                    ptx::init_barrier(empty::<$stages>(base, stage), 8);
                }
                ptx::fence_barrier_init();
            }
            ptx::sync_all();
            let (lane, warp) = (thread & 31, thread / 32);
            let output = epilogue::Output {
                row_scales,
                weight_scales,
                out,
                unrounded,
                m,
                n,
                shared: base,
                token_begin,
                row_begin,
                lane,
                warp_token: warp / 4,
                warp_row: warp % 4,
            };
            let maps = Maps { a: map_a, w: map_w };
            let work = Work { base, token_begin, row_begin, k };
            // SAFETY: Uniform call by all 256 threads; the contract covers maps and outputs.
            unsafe { consume::<$mxf8, $stages>(maps, work, &output, thread) };
        }
    };
}

tma_entry!(
    /// TMA form of `fp8_a8_prefill_ninfer` (NInfer d44ab584
    /// `Fp8A8TmaMmaSchedule<64,128,128,2,4,3,1>`): bit-identical outputs, three TMA stages.
    ///
    /// # Safety
    /// SM120a. Grid `[n/128 * ceil(m/64),1,1]` (TokenFast raster: token tile fastest),
    /// block `[256,1,1]`, dynamic shared 74,816 bytes (`SHARED_BYTES`) with the function's
    /// limit raised, no static shared. Returns (CTA-uniform) when `m == 0`, `n % 128 != 0`,
    /// `k % 128 != 0`, `k == 0`, or the block is outside the grid; the host owns shape
    /// admission. Otherwise `row_scales` covers m FP32, `weight_scales` n BF16, `out` m*n
    /// BF16 (16-byte aligned) and `unrounded` m*n FP32 or null (skips FP32 stores), all finite, disjoint and live until
    /// completion. `_a` and `_w` are kept for ABI parity and unused. Maps are
    /// 64-byte-aligned, encoded 128-byte `CUtensorMap`s in global memory (u8, rank 2, dims
    /// `[columns, rows]`, element strides 1, zero OOB fill, swizzle 128B, L2 promotion
    /// none): `map_a` is `[k, m]` with row stride k bytes and box `[128, 64]`; `map_w` is
    /// `[k, n]` with row stride k bytes and box `[128, 128]`. Device address arithmetic
    /// must fit usize.
    fp8_a8_prefill_tma, false, 3
);
tma_entry!(
    /// `fp8_a8_prefill_tma` with the block-scaled `kind::mxf8f6f4` MMA at unit UE8M0 scales
    /// (opt-in `MESH_SPECIALIZE_FP8_MMA=mxf8f6f4`). Same tile, fragments, K order and
    /// epilogue; see `findings/prefill-gemm-regs-20261011.md` for the numerics argument.
    ///
    /// # Safety
    /// As `fp8_a8_prefill_tma` (same arguments, grid, block, maps and 74,816 dynamic
    /// shared bytes); the device must support `kind::mxf8f6f4` (SM120a).
    fp8_a8_prefill_tma_mxf8, true, 3
);
tma_entry!(
    /// `fp8_a8_prefill_tma_mxf8` with four TMA stages (opt-in
    /// `MESH_SPECIALIZE_FP8_PREFILL_STAGES=4`): identical tile, fragments, K order, MMA and
    /// epilogue, so outputs are bit-identical; only the prefetch depth changes.
    ///
    /// # Safety
    /// As `fp8_a8_prefill_tma_mxf8` except dynamic shared is `shared_bytes(4)` (99,392).
    fp8_a8_prefill_tma_mxf8_s4, true, 4
);
tma_entry!(
    /// `fp8_a8_prefill_tma_mxf8` with two TMA stages and no alignment slack (opt-in
    /// `MESH_SPECIALIZE_FP8_PREFILL_STAGES=2`) so two CTAs share an SM. Identical tile,
    /// fragments, K order, MMA and epilogue, so outputs are bit-identical.
    ///
    /// # Safety
    /// As `fp8_a8_prefill_tma_mxf8` except dynamic shared is `S2_SHARED_BYTES` (49,216),
    /// which relies on the 1,024-byte-aligned dynamic shared extern.
    fp8_a8_prefill_tma_mxf8_s2, true, 2
);

/// Two `fp8_a8_prefill_tma_mxf8` projections that share one activation in one launch
/// (opt-in `MESH_SPECIALIZE_FP8_PREFILL_PAIR=on`), mirroring NInfer d44ab584's segmented
/// A8 outputs. Blocks below `ceil(m/64) * n0/128` run matrix 0 with the unchanged raster;
/// the rest run matrix 1 with a rebased block index, so each output is bit-identical to the
/// single-matrix entry.
///
/// # Safety
/// Grid `[ceil(m/64) * (n0 + n1)/128,1,1]`, block `[256,1,1]`, dynamic shared 74,816 bytes.
/// Each `(weight_scales, out, unrounded, n, map_w)` set meets `fp8_a8_prefill_tma`'s
/// contract with the shared `row_scales`, `m`, `k` and `map_a`; the two outputs are disjoint.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8_pair(
    row_scales: *const f32,
    m: u32,
    k: u32,
    map_a: *const u8,
    weight_scales0: *const u16,
    out0: *mut u16,
    unrounded0: *mut f32,
    n0: u32,
    map_w0: *const u8,
    weight_scales1: *const u16,
    out1: *mut u16,
    unrounded1: *mut f32,
    n1: u32,
    map_w1: *const u8,
) {
    if m == 0 || n0 % 128 != 0 || n1 % 128 != 0 || k % 128 != 0 || k == 0 {
        return;
    }
    let [thread, global_block, ..] = ptx::coordinates();
    let token_tiles = m.div_ceil(64);
    let split = token_tiles * (n0 / 128);
    let (block, weight_scales, out, unrounded, n, map_w) = if global_block < split {
        (global_block, weight_scales0, out0, unrounded0, n0, map_w0)
    } else {
        (global_block - split, weight_scales1, out1, unrounded1, n1, map_w1)
    };
    if block >= token_tiles * (n / 128) {
        return;
    }
    let token_begin = (block % token_tiles) * 64;
    let row_begin = (block / token_tiles) * 128;
    let base = (ptx::shared_base() + 1023) & !1023;
    if thread == 0 {
        for stage in 0..3 {
            ptx::init_barrier(full::<3>(base, stage), 1);
            ptx::init_barrier(empty::<3>(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let (lane, warp) = (thread & 31, thread / 32);
    let output = epilogue::Output {
        row_scales,
        weight_scales,
        out,
        unrounded,
        m,
        n,
        shared: base,
        token_begin,
        row_begin,
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    let maps = Maps { a: map_a, w: map_w };
    let work = Work { base, token_begin, row_begin, k };
    // SAFETY: Block-uniform selection; all 256 threads call with one matrix's operands,
    // which the entry contract covers exactly as for `fp8_a8_prefill_tma_mxf8`.
    unsafe { consume::<true, 3>(maps, work, &output, thread) };
}

/// Three `fp8_a8_prefill_tma_mxf8` projections sharing one activation in one launch
/// (opt-in `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on`, attention q|gate, k and v), like
/// NInfer d44ab584's four-segment A8 output. Block ranges select a matrix and rebase the
/// block index, so each output is bit-identical to the single-matrix entry.
///
/// # Safety
/// Grid `[ceil(m/64) * (n0 + n1 + n2)/128,1,1]`, block `[256,1,1]`, dynamic shared 74,816
/// bytes. Each `(weight_scales, out, unrounded, n, map_w)` set meets `fp8_a8_prefill_tma`'s
/// contract with the shared `row_scales`, `m`, `k` and `map_a`; the outputs are disjoint.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8_triple(
    row_scales: *const f32,
    m: u32,
    k: u32,
    map_a: *const u8,
    weight_scales0: *const u16,
    out0: *mut u16,
    unrounded0: *mut f32,
    n0: u32,
    map_w0: *const u8,
    weight_scales1: *const u16,
    out1: *mut u16,
    unrounded1: *mut f32,
    n1: u32,
    map_w1: *const u8,
    weight_scales2: *const u16,
    out2: *mut u16,
    unrounded2: *mut f32,
    n2: u32,
    map_w2: *const u8,
) {
    if m == 0 || n0 % 128 != 0 || n1 % 128 != 0 || n2 % 128 != 0 || k % 128 != 0 || k == 0 {
        return;
    }
    let [thread, global_block, ..] = ptx::coordinates();
    let token_tiles = m.div_ceil(64);
    let split0 = token_tiles * (n0 / 128);
    let split1 = split0 + token_tiles * (n1 / 128);
    let (block, weight_scales, out, unrounded, n, map_w) = if global_block < split0 {
        (global_block, weight_scales0, out0, unrounded0, n0, map_w0)
    } else if global_block < split1 {
        (global_block - split0, weight_scales1, out1, unrounded1, n1, map_w1)
    } else {
        (global_block - split1, weight_scales2, out2, unrounded2, n2, map_w2)
    };
    if block >= token_tiles * (n / 128) {
        return;
    }
    let token_begin = (block % token_tiles) * 64;
    let row_begin = (block / token_tiles) * 128;
    let base = (ptx::shared_base() + 1023) & !1023;
    if thread == 0 {
        for stage in 0..3 {
            ptx::init_barrier(full::<3>(base, stage), 1);
            ptx::init_barrier(empty::<3>(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let (lane, warp) = (thread & 31, thread / 32);
    let output = epilogue::Output {
        row_scales,
        weight_scales,
        out,
        unrounded,
        m,
        n,
        shared: base,
        token_begin,
        row_begin,
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    let maps = Maps { a: map_a, w: map_w };
    let work = Work { base, token_begin, row_begin, k };
    // SAFETY: Block-uniform selection; all 256 threads call with one matrix's operands,
    // which the entry contract covers exactly as for `fp8_a8_prefill_tma_mxf8`.
    unsafe { consume::<true, 3>(maps, work, &output, thread) };
}
