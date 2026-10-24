// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' src/ops/linear_attention/gated_delta_net/chunked/
// prepare.cu (`prepare_kernel<false>`) at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modification notice: Rust NVPTX port without Q/K normalization (inputs are FP32,
// already L2-normalized, Q pre-scaled), BF16 beta, runtime head and token extents,
// FMA/rounding placement written explicitly, vector shared stores for the BF16 Q/K
// tile. The Q/K tile is rounded to BF16 RN exactly where NInfer rounds it.
use super::instructions::*;
use super::{
    square_index, vector_index, CHUNK_SIZE, CONTROL_CHUNK_BYTES, CONTROL_MQK, CONTROL_PADDING,
    CONTROL_PREFIX, CONTROL_SOLVE, CONTROL_SUFFIX, LOG2E, PREPARE_SHARED_BYTES, QK_CHUNK_BYTES,
    QK_K, QK_Q, STATE_DIM,
};
use core::arch::asm;

// Static shared layout (`PrepareShared`; the 256-byte struct padding is not needed).
const SM_QK: u32 = 0;
const SM_CONTROL: u32 = QK_CHUNK_BYTES;
const SM_PREFIX: u32 = SM_CONTROL + CONTROL_CHUNK_BYTES; // float prefix[16] = G
const SM_BETA: u32 = SM_PREFIX + 64;
const SM_LOWER: u32 = SM_BETA + 64; // float lower[16 * 16]

#[inline(always)]
fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Declares exactly one aligned static CTA scratch buffer.
    unsafe {
        asm!(
            ".shared .align 16 .b8 gdn_chunk_ninfer_prepare_tile[{bytes}];",
            "mov.u32 {base}, gdn_chunk_ninfer_prepare_tile;",
            bytes = const PREPARE_SHARED_BYTES, base = out(reg32) base, options(nostack),
        );
    }
    base
}

/// Inclusive scan over 16 lanes: NInfer's `__shfl_up_sync(0xffff, g, offset, 16)` loop.
#[inline(always)]
fn scan16(mut g: f32, lane: u32) -> f32 {
    let mut offset = 1_u32;
    while offset < CHUNK_SIZE {
        let previous = shfl_up_16(g, offset);
        if lane >= offset {
            g += previous;
        }
        offset <<= 1;
    }
    g
}

/// One accumulator element of K.K^T (lower, warp 0) or Q.K^T (mqk, warp 1).
#[inline(always)]
fn element(acc: f32, i: u32, n: u32, lane: u32, is_k: bool, shared: u32) {
    let r = lane / 4 + (i / 2) * 8;
    let c = n * 8 + (lane & 3) * 2 + (i & 1);
    // Do not evaluate upper-triangle exponentials: g can be strongly negative.
    let value = if r >= c {
        let delta = ld_shared_f32(shared + SM_PREFIX + r * 4) - ld_shared_f32(shared + SM_PREFIX + c * 4);
        acc * exp2_approx(delta * LOG2E)
    } else {
        0.0
    };
    if is_k {
        let lower = if r > c { ld_shared_f32(shared + SM_BETA + r * 4) * value } else { 0.0 };
        st_shared_f32(shared + SM_LOWER + (r * CHUNK_SIZE + c) * 4, lower);
    } else {
        st_shared_f32(shared + SM_CONTROL + CONTROL_MQK + square_index(r, c) * 4, value);
    }
}

/// Builds one chunk's `QkChunk` (per Q/K group) and `ControlChunk` (per value head).
///
/// Inputs: `q`/`k` FP32 `[tokens][qk_heads][128]`, L2-normalized, Q pre-scaled by
/// 1/sqrt(128); `g` FP32 `[tokens][value_heads]` log decay; `beta` BF16 bits
/// `[tokens][value_heads]`. Outputs: `qk_workspace` (`qk_heads * chunks` x 8192 B) and
/// `control_workspace` (`value_heads * chunks` x 2304 B), `chunks = ceil(tokens / 16)`.
///
/// # Safety
/// Launch grid `[value_heads * chunks, 1, 1]`, block `[256, 1, 1]`, dynamic shared 0
/// (static shared 11648 bytes). `value_heads % qk_heads == 0`, `tokens >= 1` (callers use
/// >= 16). `q`/`k`/workspaces are 16-byte aligned (workspaces 256), pointers cover the
/// extents above, finite values, and are live until completion. Invalid dimensions return
/// without effect.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk_ninfer_prepare(
    q: *const f32,
    k: *const f32,
    g: *const f32,
    beta: *const u16,
    qk_workspace: *mut u8,
    control_workspace: *mut u8,
    tokens: u32,
    qk_heads: u32,
    value_heads: u32,
) {
    let load = |r: Rows| -> Tile {
        if r.row >= r.length {
            return ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
        }
        let offset = (u64::from(r.start + r.row) * u64::from(qk_heads) + u64::from(r.qh))
            * u64::from(STATE_DIM)
            + u64::from(r.col);
        // SAFETY: Row is inside the token extent; 8-float groups are 32-byte aligned.
        unsafe {
            let qp = q.add(offset as usize);
            let kp = k.add(offset as usize);
            (ld_global_v4_f32(qp), ld_global_v4_f32(qp.add(4)), ld_global_v4_f32(kp), ld_global_v4_f32(kp.add(4)))
        }
    };
    // SAFETY: The entry contract is the body contract.
    unsafe {
        prepare_with(load, g, beta, [qk_workspace, control_workspace], [tokens, qk_heads, value_heads]);
    }
}

/// Chunk coordinates handed to a Q/K tile loader: the 8-column group of one tile row.
pub(super) struct Rows {
    pub(super) start: u32,
    pub(super) length: u32,
    pub(super) qh: u32,
    pub(super) row: u32,
    pub(super) col: u32,
}

/// Q low/high and K low/high FP32 quads of one thread's 8 columns; zeros past the chunk.
pub(super) type Tile = ([f32; 4], [f32; 4], [f32; 4], [f32; 4]);

/// Shared body of the prepare entries; `load` supplies the (normalized FP32) Q/K tile.
///
/// # Safety
/// The contract of `gdn_chunk_ninfer_prepare`, with `load` valid for every in-range row.
#[inline(always)]
pub(super) unsafe fn prepare_with<L: FnOnce(Rows) -> Tile>(
    load: L,
    g: *const f32,
    beta: *const u16,
    [qk_workspace, control_workspace]: [*mut u8; 2],
    [tokens, qk_heads, value_heads]: [u32; 3],
) {
    if tokens == 0 || qk_heads == 0 || value_heads == 0 || value_heads % qk_heads != 0 {
        return;
    }
    let chunks = tokens.div_ceil(CHUNK_SIZE);
    let block = block_x();
    if u64::from(block) >= u64::from(value_heads) * u64::from(chunks) {
        return;
    }
    let thread = thread_x();
    let lane = thread & 31;
    let head = block % value_heads;
    let chunk = block / value_heads;
    let start = chunk * CHUNK_SIZE;
    let length = if tokens - start < CHUNK_SIZE { tokens - start } else { CHUNK_SIZE };
    let group = value_heads / qk_heads;
    let qh = head / group;
    let row = thread / 16;
    let col = (thread & 15) * 8;
    let shared = shared_base();

    let (q_low, q_high, k_low, k_high) = load(Rows { start, length, qh, row, col });
    // The XOR swizzle only touches bits >= 3, so the 8 elements stay one 16-byte vector.
    let tile = 2 * vector_index(row, col);
    st_shared_v4_u32(
        shared + SM_QK + QK_Q + tile,
        [
            pack_bf16x2(q_low[0], q_low[1]), pack_bf16x2(q_low[2], q_low[3]),
            pack_bf16x2(q_high[0], q_high[1]), pack_bf16x2(q_high[2], q_high[3]),
        ],
    );
    st_shared_v4_u32(
        shared + SM_QK + QK_K + tile,
        [
            pack_bf16x2(k_low[0], k_low[1]), pack_bf16x2(k_low[2], k_low[3]),
            pack_bf16x2(k_high[0], k_high[1]), pack_bf16x2(k_high[2], k_high[3]),
        ],
    );
    if thread < 32 {
        st_shared_u32(shared + SM_CONTROL + CONTROL_PADDING + thread * 4, 0);
    }
    if thread < CHUNK_SIZE {
        let valid = thread < length;
        let offset = u64::from(start + thread) * u64::from(value_heads) + u64::from(head);
        // SAFETY: Valid lanes are inside the token extent of g and beta.
        let (gate, beta_value) = unsafe {
            if valid {
                (*g.add(offset as usize), decode_bf16(*beta.add(offset as usize)))
            } else {
                (0.0, 0.0)
            }
        };
        st_shared_f32(shared + SM_BETA + thread * 4, beta_value);
        let sum = scan16(gate, thread);
        st_shared_f32(shared + SM_PREFIX + thread * 4, sum);
        st_shared_f32(shared + SM_CONTROL + CONTROL_PREFIX + thread * 4, exp2_approx(sum * LOG2E));
        let last = shfl_idx_16(sum, CHUNK_SIZE - 1);
        st_shared_f32(shared + SM_CONTROL + CONTROL_SUFFIX + thread * 4, exp2_approx((last - sum) * LOG2E));
    }
    bar_sync();

    // Both products consume the same represented Q/K that recurrence will load.
    if thread < 64 {
        let is_k = thread < 32;
        let a = shared + SM_QK + if is_k { QK_K } else { QK_Q };
        let key = shared + SM_QK + QK_K;
        let mut acc0 = [0.0_f32; 4];
        let mut acc1 = [0.0_f32; 4];
        let mut offset = 0_u32;
        while offset < STATE_DIM {
            let af = ldmatrix_x4(a + 2 * vector_index((lane & 7) + ((lane >> 3) & 1) * 8, offset + (lane >> 4) * 8));
            let b0 = ldmatrix_x2(key + 2 * vector_index(lane & 7, offset + ((lane >> 3) & 1) * 8));
            let b1 = ldmatrix_x2(key + 2 * vector_index(8 + (lane & 7), offset + ((lane >> 3) & 1) * 8));
            acc0 = mma_bf16(acc0, af, b0);
            acc1 = mma_bf16(acc1, af, b1);
            offset += 16;
        }
        element(acc0[0], 0, 0, lane, is_k, shared);
        element(acc0[1], 1, 0, lane, is_k, shared);
        element(acc0[2], 2, 0, lane, is_k, shared);
        element(acc0[3], 3, 0, lane, is_k, shared);
        element(acc1[0], 0, 1, lane, is_k, shared);
        element(acc1[1], 1, 1, lane, is_k, shared);
        element(acc1[2], 2, 1, lane, is_k, shared);
        element(acc1[3], 3, 1, lane, is_k, shared);
    }
    bar_sync();

    // Forward substitution for (I + L)^-1; lanes 16..31 recompute lanes 0..15.
    if thread < 32 {
        let c = lane & 15;
        let solve = shared + SM_CONTROL + CONTROL_SOLVE;
        let mut r = 0_u32;
        while r < CHUNK_SIZE {
            let mut value = if r == c { 1.0_f32 } else { 0.0 };
            let mut j = 0_u32;
            while j < r {
                let l = ld_shared_f32(shared + SM_LOWER + (r * CHUNK_SIZE + j) * 4);
                value = fma_rn(-l, ld_shared_f32(solve + square_index(j, c) * 4), value);
                j += 1;
            }
            if lane < 16 {
                st_shared_f32(solve + square_index(r, c) * 4, value);
            }
            warp_sync();
            r += 1;
        }
    }
    bar_sync();
    let solve_at = shared + SM_CONTROL + CONTROL_SOLVE + square_index(row, thread & 15) * 4;
    st_shared_f32(solve_at, ld_shared_f32(solve_at) * ld_shared_f32(shared + SM_BETA + (thread & 15) * 4));
    bar_sync();

    // SAFETY: Workspace regions cover the documented (head, chunk) and (qh, chunk) slots;
    // all destinations are 16-byte aligned and each vector has one writer.
    unsafe {
        if thread < CONTROL_CHUNK_BYTES / 16 {
            let slot = u64::from(head) * u64::from(chunks) + u64::from(chunk);
            let destination = control_workspace.add((slot * u64::from(CONTROL_CHUNK_BYTES)) as usize + (thread * 16) as usize);
            st_global_v4_u32(destination, ld_shared_v4_u32(shared + SM_CONTROL + thread * 16));
        }
        // Only the first value head of a group publishes Q/K.
        if head % group == 0 {
            let slot = u64::from(qh) * u64::from(chunks) + u64::from(chunk);
            let base = qk_workspace.add((slot * u64::from(QK_CHUNK_BYTES)) as usize);
            let mut i = thread;
            while i < QK_CHUNK_BYTES / 16 {
                st_global_v4_u32(base.add((i * 16) as usize), ld_shared_v4_u32(shared + SM_QK + i * 16));
                i += 256;
            }
        }
    }
}
