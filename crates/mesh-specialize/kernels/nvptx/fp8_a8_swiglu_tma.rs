// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu and
// src/ops/linear_swiglu/token_major_mma_epilogue.cuh, and from NInfer d44ab584,
// src/ops/linear/fp8/fp8_a8_tma_mma.cuh (+ common/mbarrier.cuh) via `fp8_a8_prefill_tma`.
// Modification notice: Rust NVPTX TMA form of `fp8_a8_swiglu_prefill`. It keeps that
// kernel's arithmetic untouched (same 64 token x 64 channel tile, same ldmatrix fragment
// mapping, same legacy `kind::f8f6f4` MMA sequence, same SwiGLU epilogue module) and
// replaces only the data movement: two cp.async stages become three TMA + mbarrier
// stages. Deviations from NInfer follow `fp8_a8_prefill_tma`: no producer warp (thread 0
// issues tiles after its own empty-barrier wait), the TMA destination is `.shared::cta`
// with maps reached through global pointers (shared `ptx` helpers), and token tails use
// TMA out-of-bounds zero fill. Each stage gathers the 128 weight rows from two tensors
// with eight [128 B, 16 row] boxes: per 32-row warp block, 16 gate rows then the 16 up
// rows of the same channels. `fp8_a8_swiglu_prefill_tma_mxf8` differs only in issuing the
// block-scaled `kind::mxf8f6f4` MMA at unit UE8M0 scales, as `fp8_a8_prefill_tma_mxf8`.
use crate::fp8_a8_prefill::instructions::{Layout, mma, mma_mxf8};
use crate::nvfp4_a4_swiglu_tma::ptx;
#[path = "fp8_a8_swiglu/epilogue.rs"]
mod epilogue;

const STAGES: u32 = 3;
/// 64 tokens x 128 K bytes.
const STAGE_A: u32 = 64 * 128;
/// One 16-row weight box x 128 K bytes; 1,024-aligned at every placement below.
const BOX_W: u32 = 16 * 128;
/// 128 local weight rows x 128 K bytes (eight boxes).
const STAGE_W: u32 = 8 * BOX_W;
/// Bytes one stage's full barrier expects: the activation box plus eight weight boxes.
const STAGE_BYTES: u32 = STAGE_A + STAGE_W;
const BARRIER_BASE: u32 = STAGES * STAGE_BYTES;

/// Dynamic shared bytes: 1,024 of base-alignment slack, three 24,576-byte stages
/// (73,728) and six 8-byte mbarriers rounded to 64. The 64 x 72 BF16 epilogue tile
/// (9,216) aliases stage 0 after the last MMA read.
pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(SHARED_BYTES == 74_816 && 64 * 72 * 2 <= BARRIER_BASE);
const _: () = assert!(STAGE_BYTES == 24_576 && (STAGE_BYTES | STAGE_A | BOX_W) % 1024 == 0);

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    gate: *const u8,
    up: *const u8,
}

#[derive(Clone, Copy)]
struct Work {
    base: u32,
    token_begin: u32,
    channel_begin: u32,
    k: u32,
}

#[inline(always)]
fn full(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * stage
}

#[inline(always)]
fn empty(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * (STAGES + stage)
}

/// Issues K128 tile `k_tile`: one 64-token activation box, then for each 32-row warp
/// block `w` the gate box of channels `channel_begin + 16w..+16` into local rows
/// `32w..32w+16` and the up box of the same channels into rows `32w+16..32w+32`.
///
/// # Safety
/// Thread 0 only, after barrier init, and (for `k_tile >= STAGES`) after the empty
/// barrier of tile `k_tile - STAGES` completed; maps encoded per the entry contract and
/// `channel_begin + 64 <= n` for both weight maps.
#[inline(always)]
unsafe fn issue(maps: Maps, work: Work, k_tile: u32) {
    let barrier = full(work.base, k_tile % STAGES);
    // The full box bytes count toward the transaction even where OOB rows are zero filled.
    ptx::expect_tx(barrier, STAGE_BYTES);
    let stage = work.base + (k_tile % STAGES) * STAGE_BYTES;
    let k = (k_tile * 128) as i32;
    // SAFETY: The empty wait retired every reader of this stage; every destination is a
    // 1,024-aligned box inside it and `barrier` is its initialized full barrier.
    unsafe { ptx::load_tile([stage, barrier], maps.a, [k, work.token_begin as i32]) };
    let weight = stage + STAGE_A;
    for block in 0..4_u32 {
        let channel = (work.channel_begin + 16 * block) as i32;
        let gate = weight + block * 2 * BOX_W;
        // SAFETY: As above; the up box sits one box (2,048 bytes) after the gate box.
        unsafe {
            ptx::load_tile([gate, barrier], maps.gate, [k, channel]);
            ptx::load_tile([gate + BOX_W, barrier], maps.up, [k, channel]);
        }
    }
}

/// Eight warps (2 along tokens x 4 along weight rows), each 32 tokens x 32 rows. The
/// per-output K order is tile, K32 step, exactly as `fp8_a8_swiglu_prefill`. `MXF8`
/// selects `mma_mxf8` (unit scales) over the legacy `mma`; fragments are unchanged.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps` and the epilogue pointers.
#[inline(always)]
unsafe fn consume<const MXF8: bool>(
    maps: Maps, work: Work, output: &epilogue::Output, thread: u32,
) {
    let lane = thread & 31;
    let warp = thread / 32;
    let fragments = Layout { lane, warp_token: warp / 4, warp_row: warp % 4 };
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES.min(tiles) {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
            unsafe { issue(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    let mut accumulators = [[0.0_f32; 4]; 8];
    for k_tile in 0..tiles {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full(work.base, stage), (k_tile / STAGES) & 1);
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
            ptx::arrive(empty(work.base, stage));
        }
        // Thread 0 refills the stage once all eight warps released it; the warp sync
        // reconverges warp 0.
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(empty(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { issue(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    // The epilogue tile aliases the stages: every warp finishes reading first. All
    // issued TMA loads were waited on by every thread, so none is still in flight.
    ptx::sync_consumers();
    // Accumulator index = token * 4 + row frag; row frags 0..2 are gate, 2..4 the up
    // rows of the same channels, so gate and up meet in the same thread.
    macro_rules! store {
        ($token:literal, $row:literal, $gate:literal, $up:literal) => {
            // SAFETY: Each lane owns distinct pairs; M tails are guarded; channels are in range.
            unsafe { output.stage::<$token, $row>(accumulators[$gate], accumulators[$up]) };
        };
    }
    store!(0, 0, 0, 2);
    store!(0, 1, 1, 3);
    store!(1, 0, 4, 6);
    store!(1, 1, 5, 7);
    ptx::sync_consumers();
    // SAFETY: All BF16 pairs are staged; vector stores guard the public token extent.
    unsafe { output.finish(thread) };
}

macro_rules! swiglu_entry {
    ($(#[$doc:meta])* $name:ident, $mxf8:literal) => {
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            _a: *const u8,
            _gate_w: *const u8,
            gate_scales: *const u16,
            _up_w: *const u8,
            up_scales: *const u16,
            row_scales: *const f32,
            out: *mut u16,
            m: u32,
            n: u32,
            k: u32,
            map_a: *const u8,
            map_gate: *const u8,
            map_up: *const u8,
        ) {
            let admitted = (9..=2048).contains(&m) && n % 64 == 0 && k % 128 == 0 && k >= 256;
            if !admitted || n != 17408 || k != 5120 {
                return;
            }
            let [thread, block, ..] = ptx::coordinates();
            let token_tiles = m.div_ceil(64);
            // TokenFast raster, as in `fp8_a8_swiglu_prefill`; a row tile covers 64 output
            // channels.
            let token_begin = (block % token_tiles) * 64;
            let channel_begin = (block / token_tiles) * 64;
            if channel_begin >= n {
                return;
            }
            let base = (ptx::shared_base() + 1023) & !1023;
            if thread == 0 {
                for stage in 0..STAGES {
                    ptx::init_barrier(full(base, stage), 1);
                    ptx::init_barrier(empty(base, stage), 8);
                }
                ptx::fence_barrier_init();
            }
            ptx::sync_all();
            let (lane, warp) = (thread & 31, thread / 32);
            let output = epilogue::Output {
                row_scales, gate_scales, up_scales, out, m, n, shared: base,
                token_begin, channel_begin, lane, warp_token: warp / 4, warp_row: warp % 4,
            };
            let maps = Maps { a: map_a, gate: map_gate, up: map_up };
            let work = Work { base, token_begin, channel_begin, k };
            // SAFETY: Uniform call by all 256 threads; the contract covers maps and outputs, and
            // channel_begin + 64 <= n.
            unsafe { consume::<$mxf8>(maps, work, &output, thread) };
        }
    };
}

swiglu_entry!(
    /// TMA form of `fp8_a8_swiglu_prefill`: bit-identical outputs, three TMA stages.
    ///
    /// # Safety
    /// SM120a. Grid `[n/64 * ceil(m/64),1,1]` (TokenFast raster: token tile = block %
    /// ceil(m/64), row tile = block / ceil(m/64)), block `[256,1,1]`, dynamic shared 74,816
    /// bytes (`SHARED_BYTES`) with the function's limit raised, no static shared. Returns
    /// CTA-uniformly without work unless 9<=m<=2048, n%64==0, k%128==0, k>=256 and
    /// (n,k)==(17408,5120), the only admitted shape; the host owns the same admission.
    /// `gate_scales` and `up_scales` each cover n BF16, `row_scales` m FP32, `out` m*n BF16
    /// (16-byte aligned), all finite, disjoint and live until completion. `_a`, `_gate_w`
    /// and `_up_w` are kept for ABI parity with `fp8_a8_swiglu_prefill` and unused. Maps are
    /// 64-byte-aligned, encoded 128-byte `CUtensorMap`s in global memory (u8, rank 2, dims
    /// `[columns, rows]`, element strides 1, zero OOB fill, swizzle 128B, L2 promotion
    /// none): `map_a` is the E4M3FN activations `[k, m]` with row stride k bytes and box
    /// `[128, 64]`; `map_gate` and `map_up` are `[k, n]` with row stride k bytes and box
    /// `[128, 16]`. Device address arithmetic must fit usize.
    fp8_a8_swiglu_prefill_tma, false
);
swiglu_entry!(
    /// `fp8_a8_swiglu_prefill_tma` with the block-scaled `kind::mxf8f6f4` MMA at unit UE8M0
    /// scales (opt-in `MESH_SPECIALIZE_FP8_SWIGLU_MMA=mxf8`). Same tile, fragments, K order
    /// and SwiGLU epilogue; see `findings/prefill-gemm-regs-20261011.md` for the numerics
    /// argument made for `fp8_a8_prefill_tma_mxf8`.
    ///
    /// # Safety
    /// As `fp8_a8_swiglu_prefill_tma` (same arguments, grid, block, maps, admission and
    /// 74,816 dynamic shared bytes); the device must support `kind::mxf8f6f4` (SM120a).
    fp8_a8_swiglu_prefill_tma_mxf8, true
);
