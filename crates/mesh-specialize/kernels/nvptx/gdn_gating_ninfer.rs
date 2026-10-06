// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' BF16 GDN gating projection at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d (Neroued/ninfer):
// src/ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_gemm_mma.cuh,
// bf16_gdn_gating_proj_kernels.cu (`launch_bf16_prefill_mma<Bf16Gdn27Geometry, 8|4>`), and
// bf16_gdn_gating_proj_plan.cpp (k27Routes: cols 9..1024 split 8, 1025..2048 split 4).
// Modification notice: Rust NVPTX inline-PTX port of the Qwen3.6/3.8-27B geometry (48
// heads, hidden 5120, 128-token x 16-head x 64-K tiles, two stages, bf16_gdn_swizzle,
// Predicated token variant). NInfer's cooperative grid sync is replaced by two ordinary
// launches: `gdn_gating_ninfer_partial_split{8,4}` run the MMA main loop and write raw FP32
// K-slice partials to the workspace in NInfer's layout, and `gdn_gating_ninfer_finish`
// adds them in fixed split order and applies this repository's gate epilogue
// (`gate_values`: BF16 RNE beta, g, decay) instead of NInfer's expf/log1pf gates; the
// A and B weights are separate BF16 buffers; A_log and dt_bias are FP32.
//
// Per GDN layer, rows 1..=2048 (NInfer routes MMA from 9 columns up):
//
// 1. rows <= 1024: `gdn_gating_ninfer_partial_split8`, grid `[ceil(rows/128), 3, 8]`,
//    block 256 (8 warps, 16 tokens each). rows 1025..=2048:
//    `gdn_gating_ninfer_partial_split4`, grid `[ceil(rows/128), 3, 4]`, block 512 (16
//    warps, 8 tokens each). Static shared `PARTIAL_SHARED_BYTES`, no opt-in.
// 2. `gdn_gating_ninfer_finish`, grid `ceil(rows * 48 / 256)`, block 256, with the
//    same split count (8 or 4).
//
// Workspace: `splits * rows * 96` f32 = `gdn_gating_workspace_bytes(rows, splits)`, indexed
// `[split][token][96]` with logical rows 0..48 = A and 48..96 = B (NInfer's layout).
#![allow(dead_code)]

#[path = "gdn_gating_ninfer/instructions.rs"]
mod instructions;
#[path = "gdn_gating_ninfer/mainloop.rs"]
mod mainloop;

use super::fp8_a16_decode::add_rn;
use crate::gdn_prepare::gate_values;

/// `Bf16Gdn27Geometry::kHeads`.
const HEADS: u32 = 48;
/// `Bf16Gdn27Geometry::kHidden`.
const HIDDEN: u32 = 5120;
/// `Bf16Gdn27Geometry::kBlockN`.
const BLOCK_N: u32 = 128;
/// `kBf16GdnBlockM`.
const BLOCK_M: u32 = 16;
/// `kBf16GdnBlockK`.
const BLOCK_K: u32 = 64;
/// `kBf16GdnKTiles`.
const K_TILES: u32 = HIDDEN / BLOCK_K;
/// `kBf16GdnLogicalRows`: A rows then B rows.
const LOGICAL_ROWS: u32 = 2 * HEADS;

/// x tile bytes per stage: 128 tokens x 64 K x BF16.
const X_STAGE_BYTES: u32 = BLOCK_N * BLOCK_K * 2;
/// Wa or Wb tile bytes per stage: 16 rows x 64 K x BF16.
const W_STAGE_BYTES: u32 = BLOCK_M * BLOCK_K * 2;
/// Shared offsets: x stages, then Wa stages, then Wb stages.
const SM_AW: u32 = 2 * X_STAGE_BYTES;
const SM_BW: u32 = SM_AW + 2 * W_STAGE_BYTES;

/// Static shared bytes of both partial entries (`kBf16GdnSmemBytes<128>`): 40,960.
pub const PARTIAL_SHARED_BYTES: u32 = SM_BW + 2 * W_STAGE_BYTES;
/// Largest row count the plan routes through these kernels (NInfer's split 8/4 range).
pub const MAX_ROWS: u32 = 2048;
/// First row count NInfer routes to MMA (`k27Routes`).
pub const MIN_MMA_ROWS: u32 = 9;
/// Last row count that uses split 8; larger counts use split 4.
pub const SPLIT8_MAX_ROWS: u32 = 1024;

const _: () = {
    assert!(PARTIAL_SHARED_BYTES == 40960);
    assert!(K_TILES == 80 && K_TILES % 8 == 0 && K_TILES % 4 == 0);
    assert!(HEADS % BLOCK_M == 0);
};

/// `splits * rows * 96 * 4` bytes of FP32 partials for `rows` tokens.
pub const fn gdn_gating_workspace_bytes(rows: u32, splits: u32) -> usize {
    splits as usize * rows as usize * LOGICAL_ROWS as usize * 4
}

/// Split-8 K-sliced BF16 MMA partials for both gating projections (NInfer `<27, 8, 8 warps>`).
///
/// For each 128-token x 16-head tile and K slice of 10 tiles of 64, accumulates
/// `A = Wa[16, K] x x^T` and `B = Wb[16, K] x x^T` with `mma.sync m16n8k16` BF16 inputs
/// and FP32 accumulation, and stores the raw sums to `workspace`.
///
/// # Safety
/// Launch `grid = [ceil(rows / 128), 3, 8]`, `block = [256, 1, 1]` with no dynamic shared
/// memory, `1 <= rows <= 2048` (zero rows returns without access). `x` is `rows * 5120`
/// readable BF16 values; `a_weight` and `b_weight` are each `48 * 5120` readable BF16
/// values (row-major `[head][hidden]`); all three are 16-byte aligned and unmodified during
/// the launch. `workspace` is a 16-byte-aligned writable region of
/// `gdn_gating_workspace_bytes(rows, 8)` bytes disjoint from the inputs. Every element is
/// written exactly once, so no zeroing is required. Inputs must be finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_gating_ninfer_partial_split8(
    x: *const u16,
    a_weight: *const u16,
    b_weight: *const u16,
    workspace: *mut f32,
    rows: u32,
) {
    let coordinates = instructions::coordinates_split8();
    // SAFETY: Forwarded launch contract.
    unsafe { mainloop::partial::<8, 8>(x, a_weight, b_weight, workspace, rows, coordinates) };
}

/// Split-4 variant for 1025..=2048 rows (NInfer `<27, 4, 16 warps>`).
///
/// # Safety
/// As `gdn_gating_ninfer_partial_split8`, except `grid = [ceil(rows / 128), 3, 4]`,
/// `block = [512, 1, 1]`, and the workspace holds `gdn_gating_workspace_bytes(rows, 4)`
/// bytes. Any `rows >= 1` is correct; 1025..=2048 is the tuned range.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_gating_ninfer_partial_split4(
    x: *const u16,
    a_weight: *const u16,
    b_weight: *const u16,
    workspace: *mut f32,
    rows: u32,
) {
    let coordinates = instructions::coordinates_split4();
    // SAFETY: Forwarded launch contract.
    unsafe { mainloop::partial::<16, 4>(x, a_weight, b_weight, workspace, rows, coordinates) };
}

/// Sum the K-split partials in split order and write the GDN gate tensors.
///
/// Thread `i` owns `(token, head) = (i / 48, i % 48)`: `a = ((0 + p[0]) + p[1]) + ...` and
/// likewise `b` over splits `0..splits`, then
/// `(beta, g, decay) = gate_values(a, b, a_log[head], dt_bias[head])` with
/// `beta = BF16 RNE of stable_sigmoid(b)`, `g = -exp(a_log) * softplus(a + dt_bias)`,
/// `decay = exp(g)`. The accumulator is not rounded to BF16 first (NInfer's behavior).
///
/// # Safety
/// Launch `grid = [ceil(rows * 48 / 256), 1, 1]`, `block = [256, 1, 1]`; `rows == 0`
/// returns. `splits` is the split count the partial kernel ran (8 or 4, any `>= 1` is
/// accepted). `workspace` is the `[splits][rows][96]` f32 region it wrote; `a_log` and
/// `dt_bias` each hold 48 aligned readable f32 values with `a_log` in [-80, 80]; `beta` is
/// `rows * 48` writable BF16 values and `gate`/`decay` are `rows * 48` writable f32 values
/// (time-major `[row][head]`). All regions are pairwise disjoint and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_gating_ninfer_finish(
    workspace: *const f32,
    a_log: *const f32,
    dt_bias: *const f32,
    beta: *mut u16,
    gate: *mut f32,
    decay: *mut f32,
    rows: u32,
    splits: u32,
) {
    let (block, thread): (u32, u32);
    // SAFETY: Register-only reads of the CTA and thread identifiers.
    unsafe {
        core::arch::asm!(
            "mov.u32 {block}, %ctaid.x;", "mov.u32 {thread}, %tid.x;",
            block = out(reg32) block, thread = out(reg32) thread,
            options(nomem, nostack, pure),
        );
    }
    let index = block as usize * 256 + thread as usize;
    if index >= rows as usize * HEADS as usize {
        return;
    }
    let (token, head) = (index / HEADS as usize, index % HEADS as usize);
    let (mut a_sum, mut b_sum) = (0.0_f32, 0.0_f32);
    let mut split = 0_usize;
    while split < splits as usize {
        let base = (split * rows as usize + token) * LOGICAL_ROWS as usize;
        // SAFETY: `split < splits`, `token < rows`, `head < 48`; inside the workspace.
        let (a, b) = unsafe { (*workspace.add(base + head), *workspace.add(base + HEADS as usize + head)) };
        a_sum = add_rn(a_sum, a);
        b_sum = add_rn(b_sum, b);
        split += 1;
    }
    // SAFETY: Per-head parameters cover 48 f32 values.
    let (log, bias) = unsafe { (*a_log.add(head), *dt_bias.add(head)) };
    let (beta_value, gate_value, decay_value) = gate_values(a_sum, b_sum, log, bias);
    // SAFETY: Each active thread owns one element of each output.
    unsafe {
        beta.add(index).write(beta_value);
        gate.add(index).write(gate_value);
        decay.add(index).write(decay_value);
    }
}
