// SPDX-License-Identifier: Apache-2.0
// See `../a16_verify.rs` for the NInfer source pin and modification notice.
// `fp8_a16_small_t_w16s1` arithmetic on the CTA geometry of NInfer's
// `Fp8A16SlicedKMmaSchedule<4, 16, 7, ca, cg, PaddedZero, 1>` (pin 2c94555b,
// src/ops/linear_attention/gated_delta_net/input_conv/fp8/projection_a16.cu
// `launch_sliced16`, src/ops/linear/kernels/fp8/fp8_a16_sliced_k_mma.cuh): 128 threads,
// one 256-wide K stage, 16 rows per CTA, segmented outputs in one grid. Each of the four
// physical K warps carries four of the sixteen W16 K-slice accumulators, so every output
// keeps the W16 per-slice MMA chains and the W16 pairwise reduction tree bit for bit.
use super::{
    common::{self, ACTIVATION_WARP_BYTES, Planes, ROWS, TILE_K, Warp},
    extra_ptx, ptx,
};

/// Physical K warps per CTA.
const W: u32 = 4;
/// K warps of `fp8_a16_small_t_w16s1` whose accumulators are reproduced.
const V: u32 = 16;
/// K values staged per step: one 64-wide slice per physical warp.
const BLOCK_K: u32 = W * TILE_K;
const CODE_BYTES: u32 = ROWS * BLOCK_K;

struct Tile<'a> {
    w: &'a Warp,
    input: *const u16,
    weight: *const u8,
    k: u32,
    row0: u32,
}

#[inline(always)]
fn activation_slot(t: &Tile<'_>) -> u32 {
    t.w.shared + CODE_BYTES + t.w.warp * ACTIVATION_WARP_BYTES
}

/// Stage K step `sub` (`[sub * 256, sub * 256 + 256)`): 16 code rows of 256 bytes,
/// 16-byte chunks XOR-swizzled by `row & 7`, and this warp's activation slice.
///
/// # Safety
/// `row0 + 16 <= N` and `(sub + 1) * 256 <= K`.
#[inline(always)]
unsafe fn stage(t: &Tile<'_>, sub: u32) {
    let k0 = sub * BLOCK_K;
    for item in 0..ROWS / W {
        let row = t.w.warp * (ROWS / W) + item;
        if t.w.lane < BLOCK_K / 16 {
            let source = u64::from(t.row0 + row) * u64::from(t.k) + u64::from(k0 + t.w.lane * 16);
            let destination = t.w.shared + row * BLOCK_K + (t.w.lane ^ (row & 7)) * 16;
            // SAFETY: Forwarded range contract; 16-byte aligned source and slot.
            unsafe { ptx::copy_cg(destination, t.weight, source) };
        }
    }
    // SAFETY: Forwarded range contract.
    unsafe { common::stage_activation(t.w, t.input, t.k, activation_slot(t), k0) };
    ptx::commit();
}

/// The four k16 MMAs of this warp's 64-value slice, in `fp8_a16_small_t_w16s1` order.
#[inline(always)]
fn consume(t: &Tile<'_>, acc: [f32; 4]) -> [f32; 4] {
    let gid = t.w.lane >> 2;
    let lid = t.w.lane & 3;
    let slot = activation_slot(t);
    let operand = |row: u32, col: u32| {
        let chunk = (t.w.warp * TILE_K + col) >> 4;
        let offset = (chunk ^ (row & 7)) * 16 + (col & 15);
        ptx::widen_pair(ptx::code_pair(t.w.shared + row * BLOCK_K + offset))
    };
    let mut accumulator = acc;
    for k_step in 0..TILE_K / 16 {
        let col = k_step * 16 + lid * 2;
        let a = [
            operand(gid, col),
            operand(gid + 8, col),
            operand(gid, col + 8),
            operand(gid + 8, col + 8),
        ];
        accumulator = ptx::mma(a, common::b_operand(t.w, slot, k_step), accumulator);
    }
    accumulator
}

/// One single-stage step: stage, drain, consume into `acc`, release the stage.
///
/// # Safety
/// As `stage`.
#[inline(always)]
unsafe fn step(t: &Tile<'_>, sub: u32, acc: [f32; 4]) -> [f32; 4] {
    // SAFETY: Forwarded; the previous step's trailing barrier released the stage.
    unsafe { stage(t, sub) };
    ptx::wait_all();
    ptx::barrier();
    let acc = consume(t, acc);
    ptx::barrier();
    acc
}

/// Step `4 g + q` covers K `[g * 1024 + (4 q + warp) * 64, +64)`: W16 warp `4 q + warp`'s
/// slice of W16 group `g`. Accumulator `q` therefore receives exactly that W16 warp's MMA
/// chain, groups in ascending order. Indices are literals, so the four stay in registers.
///
/// # Safety
/// `k % 1024 == 0` and the entry range contract.
#[inline(always)]
unsafe fn mainloop(t: &Tile<'_>) -> [[f32; 4]; 4] {
    let mut acc = [[0.0; 4]; 4];
    let mut sub = 0;
    while sub < t.k / BLOCK_K {
        // SAFETY: `k % 1024 == 0`, so all four steps of this W16 group are in range.
        unsafe {
            acc[0] = step(t, sub, acc[0]);
            acc[1] = step(t, sub + 1, acc[1]);
            acc[2] = step(t, sub + 2, acc[2]);
            acc[3] = step(t, sub + 3, acc[3]);
        }
        sub += V / W;
    }
    acc
}

/// `common::reduce::<16>` over the sixteen W16 slice sums: slot `4 q + warp` holds W16 warp
/// `4 q + warp`; warp zero forms `p_v = s_v + s_(v+1)` for even `v` and then
/// `((p_0 + p_2) + p_4) + ... + p_14`, the W16 order. The plane aliases the stage at byte
/// zero; the mainloop's trailing barrier ended every staged read.
#[inline(always)]
fn reduce(w: &Warp, acc: [[f32; 4]; 4]) -> Option<[f32; 4]> {
    let slot = |v: u32| w.shared + (v * 32 + w.lane) * 16;
    ptx::store_partial(slot(w.warp), acc[0]);
    ptx::store_partial(slot(W + w.warp), acc[1]);
    ptx::store_partial(slot(2 * W + w.warp), acc[2]);
    ptx::store_partial(slot(3 * W + w.warp), acc[3]);
    ptx::barrier();
    if w.warp != 0 {
        // Warp-uniform exit after the final CTA barrier.
        return None;
    }
    let pair = |v: u32| ptx::add4(ptx::partial(slot(v)), ptx::partial(slot(v + 1)));
    let mut sum = pair(0);
    let mut v = 2;
    while v < V {
        sum = ptx::add4(sum, pair(v));
        v += 2;
    }
    Some(sum)
}

struct Segment {
    weight: *const u8,
    scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
}

/// `fp8_a16_small_t_w16s1`'s scale and store epilogue for one 16-row block of `s`.
///
/// # Safety
/// The entry contract for `s`, with `block < s.n / 16`.
#[inline(always)]
unsafe fn run(s: &Segment, input: *const u16, [k, tokens, block]: [u32; 3]) {
    let (thread, _) = ptx::coordinates();
    let warp = Warp::new(thread, extra_ptx::fp8_w4v16_tile(), tokens);
    let tile = Tile {
        w: &warp,
        input,
        weight: s.weight,
        k,
        row0: block * ROWS,
    };
    // SAFETY: The entry contract covers every copy.
    let acc = unsafe { mainloop(&tile) };
    let Some(sum) = reduce(&warp, acc) else {
        return;
    };
    let gid = warp.lane >> 2;
    let lid = warp.lane & 3;
    let mut lane_scale = 0;
    if lid < 2 {
        // SAFETY: row < N; one aligned BF16 scale per output row.
        lane_scale = unsafe { ptx::scale_bits(s.scales, u64::from(tile.row0 + gid + lid * 8) * 2) };
    }
    let top = f32::from_bits(ptx::shuffle(lane_scale, warp.lane & !3) << 16);
    let bottom = f32::from_bits(ptx::shuffle(lane_scale, (warp.lane & !3) + 1) << 16);
    let planes = Planes {
        out: s.out,
        unrounded: s.unrounded,
        n: s.n,
    };
    let (row_a, row_b) = (tile.row0 + gid, tile.row0 + gid + 8);
    let [first, second] = common::token_pair(&warp);
    // SAFETY: Warp zero lane `gid * 4 + lid` exclusively owns these elements.
    unsafe {
        if first < warp.live {
            planes.store(row_a, first, ptx::mul(sum[0], top));
            planes.store(row_b, first, ptx::mul(sum[2], bottom));
        }
        if second < warp.live {
            planes.store(row_a, second, ptx::mul(sum[1], top));
            planes.store(row_b, second, ptx::mul(sum[3], bottom));
        }
    }
}

/// Up to three `fp8_a16_small_t_w16s1` projections of one input in one grid, bit-identical
/// to that kernel per output, on 128-thread CTAs. Blocks below `n0 / 16` compute matrix 0,
/// the next `n1 / 16` matrix 1, the rest matrix 2. A segment with `n == 0` owns no block.
///
/// # Safety
/// Launch `grid = [(n0 + n1 + n2) / 16, 1, 1]`, `block = [128, 1, 1]`, zero dynamic shared
/// bytes, on an SM89+ device, with `k % 1024 == 0` and `1 <= tokens <= 8`. Each segment
/// with `n > 0` satisfies the `fp8_a16_small_t_w16s1` contract with the shared `input`,
/// `k`, and `tokens`, and all output planes are pairwise disjoint.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn fp8_a16_small_t_w4v16_segments(
    input: *const u16,
    weight0: *const u8,
    scale0: *const u16,
    out0: *mut u16,
    unrounded0: *mut f32,
    n0: u32,
    weight1: *const u8,
    scale1: *const u16,
    out1: *mut u16,
    unrounded1: *mut f32,
    n1: u32,
    weight2: *const u8,
    scale2: *const u16,
    out2: *mut u16,
    unrounded2: *mut f32,
    n2: u32,
    k: u32,
    tokens: u32,
) {
    let (_, block) = ptx::coordinates();
    let (first, second) = (n0 / ROWS, (n0 + n1) / ROWS);
    let (segment, local) = if block < first {
        (
            Segment {
                weight: weight0,
                scales: scale0,
                out: out0,
                unrounded: unrounded0,
                n: n0,
            },
            block,
        )
    } else if block < second {
        let s = Segment {
            weight: weight1,
            scales: scale1,
            out: out1,
            unrounded: unrounded1,
            n: n1,
        };
        (s, block - first)
    } else {
        let s = Segment {
            weight: weight2,
            scales: scale2,
            out: out2,
            unrounded: unrounded2,
            n: n2,
        };
        (s, block - second)
    };
    // SAFETY: Forward the entry contract for the selected segment and its local block.
    unsafe { run(&segment, input, [k, tokens, local]) };
}
