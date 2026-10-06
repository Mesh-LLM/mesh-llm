// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' src/ops/linear_attention/gated_delta_net/chunked/
// recurrence.cu (`chunk_recurrence_kernel<64>`) at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modification notice: Rust NVPTX port of the DV = 64, 256-thread, NT >= kWarps
// schedule (NT = 8, MW = 1, MPW = 8, NPW = 1). State is FP32 `[value_head][key][value]`
// (transposed against NInfer), V is read from the BF16 conv-output row, the output
// scale is 1 (Q is pre-scaled), residual updates use explicit `fma.rn` where nvcc
// contracts `a - b * c`, and dynamic shared memory is an `.extern .shared` window.
use super::instructions::*;
use super::{
    square_index, value_index, vector_index, CHUNK_SIZE, CONTROL_CHUNK_BYTES, CONTROL_MQK,
    CONTROL_PREFIX, CONTROL_SOLVE, CONTROL_SUFFIX, DELTA, QK_CHUNK_BYTES, QK_K, QK_Q,
    SNAPSHOT, STAGE_BYTES, STAGE_VALUE, STATE_DIM,
};
use core::arch::{asm, global_asm};

global_asm!(".extern .shared .align 16 .b8 gdn_chunk_ninfer_recurrence_shared[];");

/// Value columns per CTA (NInfer `DV`).
const DV: u32 = 64;

#[inline(always)]
fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Launch-sized dynamic shared window; reads only its address.
    unsafe {
        asm!("mov.u32 {base}, gdn_chunk_ninfer_recurrence_shared;",
            base = out(reg32) base, options(nomem, nostack));
    }
    base
}

/// Global sources of one CTA's chunk stream.
#[derive(Clone, Copy)]
struct Source {
    /// `qk_workspace + qh * chunks * 8192`.
    qk: *const u8,
    /// `control_workspace + head * chunks * 2304`.
    control: *const u8,
    /// V at this head's first owned value column of token 0 (BF16 elements).
    value: *const u16,
    /// V row stride in elements.
    stride: u64,
    tokens: u32,
}

/// NInfer `load_stage`: QkChunk, ControlChunk and the BF16 value tile, one commit group.
#[inline(always)]
fn load_stage(source: Source, stage: u32, chunk: u32, thread: u32) {
    // SAFETY: Workspace slots (qh, chunk) and (head, chunk) are in range because
    // chunk < chunks; every 16-byte destination has exactly one writer.
    unsafe {
        let qk = source.qk.add(chunk as usize * QK_CHUNK_BYTES as usize);
        let mut i = thread;
        while i < QK_CHUNK_BYTES / 16 {
            cp_async_cg16(stage + i * 16, qk.add((i * 16) as usize));
            i += 256;
        }
        let control = source.control.add(chunk as usize * CONTROL_CHUNK_BYTES as usize);
        let mut i = thread;
        while i < CONTROL_CHUNK_BYTES / 16 {
            cp_async_cg16(stage + QK_CHUNK_BYTES + i * 16, control.add((i * 16) as usize));
            i += 256;
        }
        // 16 rows x 8 vectors = 128 vectors: threads 0..127.
        if thread < CHUNK_SIZE * DV / 8 {
            let row = thread / (DV / 8);
            let col = thread % (DV / 8) * 8;
            let token = chunk * CHUNK_SIZE + row;
            let valid = token < source.tokens;
            let valid_token = if valid { token } else { 0 };
            let src = source.value.add((u64::from(valid_token) * source.stride) as usize + col as usize);
            cp_async_cg16_zfill(
                stage + STAGE_VALUE + (row * DV + col) * 2,
                src.cast::<u8>(),
                if valid { 16 } else { 0 },
            );
        }
    }
    cp_commit();
}

/// NInfer `load_vector_tf32_a`: BF16 K rows expanded exactly to FP32 bits.
#[inline(always)]
fn tf32_a(tile: u32, k: u32, lane: u32) -> [u32; 4] {
    let [low, high] = ldmatrix_x2(tile + 2 * vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k));
    [low << 16, high << 16, low & 0xffff_0000, high & 0xffff_0000]
}

/// NInfer `load_vector_bf16_a`.
#[inline(always)]
fn bf16_a(tile: u32, k: u32, lane: u32) -> [u32; 4] {
    ldmatrix_x4(tile + 2 * vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8))
}

/// NInfer `load_transposed_bf16_a`.
#[inline(always)]
fn transposed_a(tile: u32, key: u32, lane: u32) -> [u32; 4] {
    ldmatrix_x4_t(tile + 2 * vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8))
}

/// NInfer `store_residual<64>`: delta = value - prefix * prediction.
#[inline(always)]
fn store_residual(delta: u32, value: u32, prediction: [f32; 4], prefix: [f32; 2], n: u32, lane: u32) {
    let row = lane / 4;
    let col = n * 8 + (lane & 3) * 2;
    let v0 = ld_shared_u32(value + (row * DV + col) * 2);
    let v1 = ld_shared_u32(value + ((row + 8) * DV + col) * 2);
    // nvcc contracts `v - prefix * prediction` into a negated FMA.
    st_shared_v2_f32(
        delta + 4 * value_index(row, col),
        [
            fma_rn(-prefix[0], prediction[0], decode_bf16(v0 as u16)),
            fma_rn(-prefix[0], prediction[1], f32::from_bits(v0 & 0xffff_0000)),
        ],
    );
    st_shared_v2_f32(
        delta + 4 * value_index(row + 8, col),
        [
            fma_rn(-prefix[1], prediction[2], decode_bf16(v1 as u16)),
            fma_rn(-prefix[1], prediction[3], f32::from_bits(v1 & 0xffff_0000)),
        ],
    );
}

/// NInfer `matrix_delta<64>`: acc += M[16x16, FP32 as TF32] * delta[16 x (n*8..n*8+8)].
#[inline(always)]
fn matrix_delta(mut acc: [f32; 4], matrix: u32, delta: u32, n: u32, lane: u32) -> [f32; 4] {
    let g = lane / 4;
    let t = lane & 3;
    let mut k = 0_u32;
    while k < CHUNK_SIZE {
        let af = ldmatrix_x4(matrix + 4 * square_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 4));
        let b0 = ld_shared_f32(delta + 4 * value_index(k + t, n * 8 + g)).to_bits();
        let b1 = ld_shared_f32(delta + 4 * value_index(k + t + 4, n * 8 + g)).to_bits();
        acc = mma_tf32(acc, af, [b0, b1]);
        k += 8;
    }
    acc
}

/// Chunked Gated DeltaNet recurrence over the whole prompt (NInfer `chunk_recurrence_kernel<64>`).
///
/// Consumes the `gdn_chunk_ninfer_prepare` workspaces. `v` is the BF16 conv-output
/// matrix: row stride `(2 * qk_heads + value_heads) * 128` elements, V of `head` at element
/// offset `2 * qk_heads * 128 + head * 128`. `state_in` / `state_out` are FP32
/// `[value_heads][key 128][value 128]` and may alias (each CTA reads and writes only its
/// own 128x64 slice, reading all of it before the first write). `out` is BF16
/// `[tokens][value_heads][128]`, round-to-nearest-even, no output scale.
///
/// # Safety
/// Launch grid `[value_heads * 2, 1, 1]`, block `[256, 1, 1]`, dynamic shared
/// `RECURRENCE_SHARED_BYTES` = 61952 (the launch must opt in above 48 KiB). Requires
/// `value_heads % qk_heads == 0`, `tokens >= 1` (callers use >= 16); invalid dimensions
/// return without effect. Workspaces are 256-byte aligned and sized by the prepare kernel;
/// `v`, `out` are 16-byte aligned (`v` rows are 16-byte multiples), `state_*` 8-byte
/// aligned; all pointers cover their extents and live until completion. `out` is disjoint
/// from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk_ninfer_recurrence(
    qk_workspace: *const u8,
    control_workspace: *const u8,
    v: *const u16,
    state_in: *const f32,
    state_out: *mut f32,
    out: *mut u16,
    tokens: u32,
    qk_heads: u32,
    value_heads: u32,
) {
    if tokens == 0 || qk_heads == 0 || value_heads == 0 || value_heads % qk_heads != 0 {
        return;
    }
    let block = block_x();
    if block >= value_heads * (STATE_DIM / DV) {
        return;
    }
    let thread = thread_x();
    let lane = thread & 31;
    let warp = thread / 32;
    let g = lane / 4;
    let t = lane & 3;
    let head = block / (STATE_DIM / DV);
    let value_start = block % (STATE_DIM / DV) * DV;
    let chunks = tokens.div_ceil(CHUNK_SIZE);
    let qh = head / (value_heads / qk_heads);
    let base = shared_base();
    let snapshot = base + SNAPSHOT;
    let delta = base + DELTA;
    let n = warp; // n_start = warp, NPW = 1
    let state_offset = head as usize * (STATE_DIM * STATE_DIM) as usize;
    let value_column = value_start + n * 8 + t * 2;

    // SAFETY: Pointer extents are covered by the documented contract.
    let source = unsafe {
        Source {
            qk: qk_workspace.add((u64::from(qh) * u64::from(chunks) * u64::from(QK_CHUNK_BYTES)) as usize),
            control: control_workspace
                .add((u64::from(head) * u64::from(chunks) * u64::from(CONTROL_CHUNK_BYTES)) as usize),
            value: v.add((2 * qk_heads * STATE_DIM + head * STATE_DIM + value_start) as usize),
            stride: u64::from(2 * qk_heads + value_heads) * u64::from(STATE_DIM),
            tokens,
        }
    };

    // MMA accumulators describe S^T[key, value]; key = mi * 16 + g (MW = 1, m_start = 0).
    let mut state = [[0.0_f32; 4]; 8];
    // SAFETY: Vector loads at even value columns; the head slice covers 128x128 floats.
    unsafe {
        let head_state = state_in.add(state_offset);
        unroll8!(MI, {
            let key = MI * 16 + g;
            let low = ld_global_v2_f32(head_state.add((key * STATE_DIM + value_column) as usize));
            let high = ld_global_v2_f32(head_state.add(((key + 8) * STATE_DIM + value_column) as usize));
            state[MI as usize] = [low[0], low[1], high[0], high[1]];
        });
    }
    load_stage(source, base, 0, thread);
    if chunks > 1 {
        load_stage(source, base + STAGE_BYTES, 1, thread);
    }

    let mut chunk = 0_u32;
    while chunk < chunks {
        if chunk + 1 < chunks {
            cp_wait1();
        } else {
            cp_wait0();
        }
        unroll8!(MI, {
            let key = MI * 16 + g;
            let s = state[MI as usize];
            st_shared_v2_f32(snapshot + 4 * value_index(key, n * 8 + t * 2), [s[0], s[1]]);
            st_shared_v2_f32(snapshot + 4 * value_index(key + 8, n * 8 + t * 2), [s[2], s[3]]);
        });
        bar_sync();
        let stage = base + (chunk & 1) * STAGE_BYTES;
        let q_tile = stage + QK_Q;
        let k_tile = stage + QK_K;
        let control = stage + QK_CHUNK_BYTES;
        let prefix_g = ld_shared_f32(control + CONTROL_PREFIX + 4 * g);
        let prefix_g8 = ld_shared_f32(control + CONTROL_PREFIX + 4 * (g + 8));

        let mut prediction = [0.0_f32; 4];
        let mut history = [0.0_f32; 4];
        let mut k = 0_u32;
        while k < STATE_DIM {
            let ka0 = tf32_a(k_tile, k, lane);
            let ka1 = tf32_a(k_tile, k + 8, lane);
            let qa = bf16_a(q_tile, k, lane);
            let b0 = ld_shared_f32(snapshot + 4 * value_index(k + 2 * t, n * 8 + g));
            let b1 = ld_shared_f32(snapshot + 4 * value_index(k + 2 * t + 1, n * 8 + g));
            let b2 = ld_shared_f32(snapshot + 4 * value_index(k + 2 * t + 8, n * 8 + g));
            let b3 = ld_shared_f32(snapshot + 4 * value_index(k + 2 * t + 9, n * 8 + g));
            prediction = mma_tf32(prediction, ka0, [b0.to_bits(), b1.to_bits()]);
            prediction = mma_tf32(prediction, ka1, [b2.to_bits(), b3.to_bits()]);
            history = mma_bf16(history, qa, [pack_bf16x2(b0, b1), pack_bf16x2(b2, b3)]);
            k += 16;
        }
        store_residual(delta, stage + STAGE_VALUE, prediction, [prefix_g, prefix_g8], n, lane);
        bar_sync();

        // Each value tile reads only its own R columns, so R becomes Delta in place.
        let d = matrix_delta([0.0; 4], control + CONTROL_SOLVE, delta, n, lane);
        warp_sync();
        st_shared_v2_f32(delta + 4 * value_index(g, n * 8 + t * 2), [d[0], d[1]]);
        st_shared_v2_f32(delta + 4 * value_index(g + 8, n * 8 + t * 2), [d[2], d[3]]);
        bar_sync();

        history = [history[0] * prefix_g, history[1] * prefix_g, history[2] * prefix_g8, history[3] * prefix_g8];
        let acc = matrix_delta(history, control + CONTROL_MQK, delta, n, lane);
        let t0 = chunk * CHUNK_SIZE + g;
        let o0 = (u64::from(t0) * u64::from(value_heads) + u64::from(head)) * u64::from(STATE_DIM)
            + u64::from(value_start + n * 8 + (lane & 3) * 2);
        // SAFETY: Each (token, head, column pair) has one writer; rows are token-guarded.
        unsafe {
            if t0 < tokens {
                st_global_b32(out.add(o0 as usize), pack_bf16x2(acc[0], acc[1]));
            }
            if t0 + 8 < tokens {
                let row8 = u64::from(value_heads) * u64::from(STATE_DIM) * 8;
                st_global_b32(out.add((o0 + row8) as usize), pack_bf16x2(acc[2], acc[3]));
            }
        }

        // S^T = gamma S^T + K^T diag(suffix) Delta; Delta is rounded to BF16 only here.
        let col = n * 8 + g;
        let s0 = ld_shared_f32(control + CONTROL_SUFFIX + 8 * t);
        let s1 = ld_shared_f32(control + CONTROL_SUFFIX + 8 * t + 4);
        let s8 = ld_shared_f32(control + CONTROL_SUFFIX + 8 * t + 32);
        let s9 = ld_shared_f32(control + CONTROL_SUFFIX + 8 * t + 36);
        let delta_b = [
            pack_bf16x2(
                s0 * ld_shared_f32(delta + 4 * value_index(2 * t, col)),
                s1 * ld_shared_f32(delta + 4 * value_index(2 * t + 1, col)),
            ),
            pack_bf16x2(
                s8 * ld_shared_f32(delta + 4 * value_index(2 * t + 8, col)),
                s9 * ld_shared_f32(delta + 4 * value_index(2 * t + 9, col)),
            ),
        ];
        let decay = ld_shared_f32(control + CONTROL_PREFIX + 4 * (CHUNK_SIZE - 1));
        unroll8!(MI, {
            let s = state[MI as usize];
            let scaled = [s[0] * decay, s[1] * decay, s[2] * decay, s[3] * decay];
            let af = transposed_a(k_tile, MI * 16, lane);
            state[MI as usize] = mma_bf16(scaled, af, delta_b);
        });
        bar_sync();
        if chunk + 2 < chunks {
            load_stage(source, stage, chunk + 2, thread);
        }
        chunk += 1;
    }

    // SAFETY: This thread exclusively owns these state elements; all state_in reads
    // of this CTA's slice completed before the first loop iteration's barrier.
    unsafe {
        let head_state = state_out.add(state_offset);
        unroll8!(MI, {
            let key = MI * 16 + g;
            let s = state[MI as usize];
            st_global_v2_f32(head_state.add((key * STATE_DIM + value_column) as usize), [s[0], s[1]]);
            st_global_v2_f32(head_state.add(((key + 8) * STATE_DIM + value_column) as usize), [s[2], s[3]]);
        });
    }
}
