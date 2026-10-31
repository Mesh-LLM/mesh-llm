// SPDX-License-Identifier: Apache-2.0
// See `../a16_verify.rs` for the NInfer source pin and modification notice.
// Ports `nvfp4_a16_sliced_k_mma_kernel` (src/ops/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh)
// for `Nvfp4A16SlicedKMmaSchedule<W, 8, S>` and, for the SwiGLU entry, the paired
// `Nvfp4SwiGluRows<8>` row policy with `Nvfp4SwiGluEpilogue`
// (src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_epilogue.cuh). E2M1 codes times their
// raw E4M3 K16 scale are widened to BF16 A fragments (exact); the weight global divisor
// is applied once to the complete FP32 reduction. Weight scales are read in NInfer's
// native M128x4 swizzled layout (the 4-byte cp.async groups stay contiguous).
use super::{
    common::{self, ACTIVATION_WARP_BYTES, Planes, ROWS, TILE_K, Warp},
    extra_ptx, ptx,
};
use crate::nvfp4_linear::swizzled_scale_offset;

/// Source of one CTA's sixteen A-fragment rows. Plain: rows `row0..row0 + 16` of one
/// matrix. Paired: local rows 0..8 are gate channels `row0..row0 + 8` and 8..16 are the
/// same up channels, each from its own matrix.
struct Rows {
    codes: [u64; 2],
    scales: [u64; 2],
    row0: u32,
    paired: bool,
}

impl Rows {
    /// `(code base, scale base, matrix row)` of local row `r`.
    #[inline(always)]
    fn source(&self, r: u32) -> (u64, u64, u32) {
        if !self.paired {
            (self.codes[0], self.scales[0], self.row0 + r)
        } else if r >= 8 {
            (self.codes[1], self.scales[1], self.row0 + (r & 7))
        } else {
            (self.codes[0], self.scales[0], self.row0 + r)
        }
    }
}

struct Tile<'a> {
    w: &'a Warp,
    input: *const u16,
    rows: Rows,
    k: u32,
}

const fn code_row_bytes(warps: u32) -> u32 {
    warps * TILE_K / 2
}
const fn scale_row_bytes(warps: u32) -> u32 {
    warps * TILE_K / 16
}
/// `codes[kStages][16][kBlockK / 2]` then `scales[kStages][16][kBlockK / 16]`.
const fn scale_base(warps: u32, stages: u32) -> u32 {
    stages * ROWS * code_row_bytes(warps)
}
const fn activation_base(warps: u32, stages: u32) -> u32 {
    scale_base(warps, stages) + stages * ROWS * scale_row_bytes(warps)
}

#[inline(always)]
fn activation_slot<const W: u32, const S: u32>(t: &Tile<'_>, stage: u32) -> u32 {
    t.w.shared + activation_base(W, S) + (stage * W + t.w.warp) * ACTIVATION_WARP_BYTES
}

/// `stage_codes`: 16-byte code chunks XOR-swizzled by `row & 7` and one 4-byte scale
/// group per 64 K values, for `16 / W` rows per warp.
///
/// # Safety
/// The rows are in range, `group_k0 + W * 64 <= K`, codes are 16-byte aligned, and the
/// scale plane is 4-byte aligned with `K % 64 == 0`.
#[inline(always)]
unsafe fn stage_weights<const W: u32, const S: u32>(t: &Tile<'_>, stage: u32, group_k0: u32) {
    let chunks = W * TILE_K / 32;
    let tiles = W * TILE_K / 64;
    for item in 0..ROWS / W {
        let row = t.w.warp * (ROWS / W) + item;
        let (codes, scales, parent) = t.rows.source(row);
        let code_base = t.w.shared + (stage * ROWS + row) * code_row_bytes(W);
        let scale_slot = t.w.shared + scale_base(W, S) + (stage * ROWS + row) * scale_row_bytes(W);
        let code_source = u64::from(parent) * u64::from(t.k / 2) + u64::from(group_k0 / 2);
        let scale_group = (group_k0 / 16) as usize;
        if t.w.lane < chunks {
            // SAFETY: Forwarded range and alignment contract.
            unsafe {
                ptx::copy_cg(
                    code_base + (t.w.lane ^ (row & 7)) * 16,
                    codes as *const u8,
                    code_source + u64::from(t.w.lane * 16),
                );
            }
        }
        if t.w.lane < tiles {
            // Groups `scale_group + lane*4..+4` are four contiguous, four-byte-aligned
            // bytes of NInfer's M128x4 swizzled plane.
            let scale_source = swizzled_scale_offset(
                parent as usize,
                scale_group + t.w.lane as usize * 4,
                t.k as usize,
            ) as u64;
            // SAFETY: Forwarded range and alignment contract.
            unsafe { extra_ptx::copy_ca4(scale_slot + t.w.lane * 4, scales as *const u8, scale_source) };
        }
    }
}

#[inline(always)]
unsafe fn stage_group<const W: u32, const S: u32>(t: &Tile<'_>, stage: u32, group: u32) {
    let group_k0 = group * W * TILE_K;
    // SAFETY: The caller passes an in-range group.
    unsafe {
        stage_weights::<W, S>(t, stage, group_k0);
        common::stage_activation(t.w, t.input, t.k, activation_slot::<W, S>(t, stage), group_k0);
    }
    ptx::commit();
}

/// Four k16 MMAs over this warp's 64-value K slice of the staged group.
#[inline(always)]
fn consume<const W: u32, const S: u32>(t: &Tile<'_>, stage: u32, acc: [f32; 4]) -> [f32; 4] {
    let gid = t.w.lane >> 2;
    let lid = t.w.lane & 3;
    let codes = t.w.shared + stage * ROWS * code_row_bytes(W);
    let scales = t.w.shared + scale_base(W, S) + stage * ROWS * scale_row_bytes(W);
    let slot = activation_slot::<W, S>(t, stage);
    let warp_k0 = t.w.warp * TILE_K;
    let operand = |row: u32, col: u32| {
        let byte = (warp_k0 + col) / 2;
        let at = codes + row * code_row_bytes(W) + ((byte / 16) ^ (row & 7)) * 16 + (byte & 15);
        let scale = scales + row * scale_row_bytes(W) + (warp_k0 + col) / 16;
        extra_ptx::scaled_pair(extra_ptx::load_u8(at), extra_ptx::load_u8(scale))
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

#[inline(always)]
unsafe fn mainloop<const W: u32, const S: u32>(t: &Tile<'_>) -> [f32; 4] {
    let groups = t.k / (W * TILE_K);
    let mut acc = [0.0; 4];
    let mut stage = 0;
    while stage < S && stage < groups {
        // SAFETY: stage < groups.
        unsafe { stage_group::<W, S>(t, stage, stage) };
        stage += 1;
    }
    let mut group = 0;
    while group < groups {
        let stage = group % S;
        if S > 1 && group + S - 1 < groups {
            extra_ptx::wait_one();
        } else {
            ptx::wait_all();
        }
        ptx::barrier();
        acc = consume::<W, S>(t, stage, acc);
        ptx::barrier();
        if group + S < groups {
            // SAFETY: Every consumer passed the barrier before this stage is reused.
            unsafe { stage_group::<W, S>(t, stage, group + S) };
        }
        group += 1;
    }
    acc
}

#[inline(always)]
fn begin(warp: &Warp, input: u64, rows: Rows, k: u32) -> Tile<'_> {
    Tile {
        w: warp,
        input: input as *const u16,
        rows,
        k,
    }
}

/// Plain projection: `out = bf16_rn(sum * alpha)` over `[token][n]`.
///
/// # Safety
/// See the entry contracts.
#[inline(always)]
unsafe fn plain<const W: u32, const S: u32>(
    [input, codes, scales]: [u64; 3],
    [out, unrounded]: [u64; 2],
    [n, k, tokens]: [u32; 3],
    alpha: f32,
    shared: u32,
) {
    let (thread, block) = ptx::coordinates();
    let warp = Warp::new(thread, shared, tokens);
    let rows = Rows {
        codes: [codes, 0],
        scales: [scales, 0],
        row0: block * ROWS,
        paired: false,
    };
    let row0 = rows.row0;
    let tile = begin(&warp, input, rows, k);
    // SAFETY: The entry contract covers every copy.
    let acc = unsafe { mainloop::<W, S>(&tile) };
    let Some(sum) = common::reduce::<W>(&warp, acc) else {
        return;
    };
    let planes = Planes {
        out: out as *mut u16,
        unrounded: unrounded as *mut f32,
        n,
    };
    let gid = warp.lane >> 2;
    let [first, second] = common::token_pair(&warp);
    // SAFETY: Warp zero lane `gid * 4 + lid` exclusively owns these elements.
    unsafe {
        if first < warp.live {
            planes.store(row0 + gid, first, ptx::mul(sum[0], alpha));
            planes.store(row0 + gid + 8, first, ptx::mul(sum[2], alpha));
        }
        if second < warp.live {
            planes.store(row0 + gid, second, ptx::mul(sum[1], alpha));
            planes.store(row0 + gid + 8, second, ptx::mul(sum[3], alpha));
        }
    }
}

/// `Nvfp4SwiGluEpilogue::apply_pair`: `store(row, token, silu(gate) * up)`.
/// `NINFER_SILU` selects NInfer's FP32 `x / (1 + expf(-x))` instead of the repository SiLU.
#[inline(always)]
fn swiglu<const NINFER_SILU: bool>(gate: f32, up: f32) -> f32 {
    let silu = if NINFER_SILU {
        crate::silu::silu_ninfer(gate)
    } else {
        crate::silu::silu(gate)
    };
    ptx::mul(silu, up)
}

/// NVFP4 NInfer sliced-K small-token down projection (`Nvfp4SlicedInstance<8, 4, 2>`,
/// K=17408): `out[t * n + r] = bf16_rn(sum * alpha)` with `alpha` the reciprocal weight
/// divisor, plus the FP32 product in `unrounded`.
///
/// # Safety
/// Launch `grid = [n / 16, 1, 1]`, `block = [128, 1, 1]`, zero dynamic shared bytes, on an
/// SM100a/SM120a device, with `n % 16 == 0`, `k % 256 == 0`, `1 <= tokens <= 8`. `input`
/// covers `tokens * k` readable BF16 values and is 16-byte aligned. `codes` covers `n * k /
/// 2` readable bytes (low nibble first), is 16-byte aligned, and `k / 2` is a multiple of
/// 16. `scales` covers `ceil(n / 128) * 128 * k / 16` E4M3 bytes in NInfer's M128x4
/// swizzled layout (the paired entry's gate/up planes likewise) and is 4-byte aligned. `out` and
/// `unrounded` cover `tokens * n` writable BF16 and FP32 values. `alpha` is finite and
/// positive. Outputs are disjoint from every input and each other; allocations stay live.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a16_small_t_w4s2(
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    k: u32,
    tokens: u32,
    alpha: f32,
) {
    // SAFETY: Forward the entry contract.
    unsafe {
        plain::<4, 2>(
            [input as u64, codes as u64, scales as u64],
            [out as u64, unrounded as u64],
            [n, k, tokens],
            alpha,
            extra_ptx::nvfp4_w4s2_tile(),
        );
    }
}

/// Fused NVFP4 gate/up with SwiGLU for small token counts
/// (`Nvfp4SlicedInstance<8, 8, 2>` with `Nvfp4SwiGluRows<8>`, K=5120): one CTA owns eight
/// channels, A rows 0..8 are gate channels and 8..16 the matching up channels.
/// `out[t * channels + c] = bf16_rn(silu(gate * alpha_g) * (up * alpha_u))`.
///
/// # Safety
/// Launch `grid = [channels / 8, 1, 1]`, `block = [256, 1, 1]`, zero dynamic shared bytes,
/// SM100a/SM120a, with `channels % 8 == 0`, `k % 512 == 0`, `1 <= tokens <= 8`. Pointer
/// requirements are those of `nvfp4_a16_small_t_w4s2` for each of the gate and up matrices
/// (`channels` rows each); `out` covers `tokens * channels` writable BF16 values and is
/// disjoint from all inputs. Both alphas are finite and positive.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_small_t_w8s2(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    out: *mut u16,
    channels: u32,
    k: u32,
    tokens: u32,
    gate_alpha: f32,
    up_alpha: f32,
) {
    // SAFETY: Forward the entry contract.
    unsafe {
        swiglu_small_t::<false>(
            input, gate_codes, gate_scales, up_codes, up_scales, out, channels, k, tokens,
            gate_alpha, up_alpha,
        );
    }
}

/// `nvfp4_swiglu_small_t_w8s2` with NInfer's FP32 SiLU in the epilogue.
///
/// # Safety
/// Same contract as `nvfp4_swiglu_small_t_w8s2`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_small_t_w8s2_ninfer_silu(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    out: *mut u16,
    channels: u32,
    k: u32,
    tokens: u32,
    gate_alpha: f32,
    up_alpha: f32,
) {
    crate::grid_dependency::wait();
    // SAFETY: Forward the entry contract.
    unsafe {
        swiglu_small_t::<true>(
            input, gate_codes, gate_scales, up_codes, up_scales, out, channels, k, tokens,
            gate_alpha, up_alpha,
        );
    }
    crate::grid_dependency::launch_dependents();
}

/// Shared body of the small-token SwiGLU entries.
///
/// # Safety
/// Callers forward the `nvfp4_swiglu_small_t_w8s2` entry contract.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn swiglu_small_t<const NINFER_SILU: bool>(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    out: *mut u16,
    channels: u32,
    k: u32,
    tokens: u32,
    gate_alpha: f32,
    up_alpha: f32,
) {
    let (thread, block) = ptx::coordinates();
    let warp = Warp::new(thread, extra_ptx::nvfp4_w8s2_tile(), tokens);
    let rows = Rows {
        codes: [gate_codes as u64, up_codes as u64],
        scales: [gate_scales as u64, up_scales as u64],
        row0: block * (ROWS / 2),
        paired: true,
    };
    let channel0 = rows.row0;
    let tile = begin(&warp, input as u64, rows, k);
    // SAFETY: The entry contract covers every copy.
    let acc = unsafe { mainloop::<8, 2>(&tile) };
    let Some(sum) = common::reduce::<8>(&warp, acc) else {
        return;
    };
    let gid = warp.lane >> 2;
    let [first, second] = common::token_pair(&warp);
    let channel = channel0 + gid;
    let store = |token: u32, gate: f32, up: f32| {
        let value = swiglu::<NINFER_SILU>(ptx::mul(gate, gate_alpha), ptx::mul(up, up_alpha));
        let index = u64::from(token) * u64::from(channels) + u64::from(channel);
        // SAFETY: Warp zero lane `gid * 4 + lid` exclusively owns this element.
        unsafe { ptx::store_bf16(out, index * 2, value) };
    };
    if first < warp.live {
        store(first, sum[0], sum[2]);
    }
    if second < warp.live {
        store(second, sum[1], sum[3]);
    }
}
