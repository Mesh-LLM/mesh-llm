// SPDX-License-Identifier: Apache-2.0
// Design reference: NInfer `recurrent_record_kernel` / `gdn_projected_conv_parallel_kernel`
// (record-only variant), which write the per-row key, gate and raw projected rows
// themselves instead of relying on separate device copies. Rust NVPTX only.
//
// Both entries are bit-identical to the existing `gdn_recurrent_ninfer_record` and
// `causal_conv4_bf16_ninfer_silu` for every output the verify forward and the fold
// consume; they additionally write the records that the Fused verify path otherwise
// copies with five device-to-device copies per GDN layer.
use super::gdn_recurrent_ninfer::{
    BLOCK_DV, Coordinates, DV_PER_WARP, MAX_ROWS as RECORD_MAX_ROWS, QK_PER_LANE, STATE_DIM,
    add_rn, apply_gdn_transition, coordinates, decode_bf16, encode_bf16_rne, lane_value, load4,
    load_state_tile, multiply_rn, readout, store4, store_state_tile,
};
use core::arch::asm;

/// Verify row bound of the conv entry (the host verify width).
const CONV_MAX_ROWS: usize = 5;
/// Rows of the `[3, channels]` convolution history.
const HISTORY_ROWS: usize = 3;
/// Threads per CTA of the conv entry; one channel per thread.
const CONV_BLOCK: usize = 64;
/// History rows plus the largest verify row count.
const WINDOW: usize = HISTORY_ROWS + CONV_MAX_ROWS;

#[inline(always)]
fn conv_coordinates() -> (u32, u32) {
    let (block, thread): (u32, u32);
    // SAFETY: Reads the calling thread's 1D CTA and thread coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {thread}, %tid.x;",
            block = out(reg32) block,
            thread = out(reg32) thread,
            options(nomem, nostack),
        )
    };
    (block, thread)
}

/// `window[source]` for a constant-trip-count scan, so the array stays in registers.
#[inline(always)]
fn pick(window: &[u16; WINDOW], wanted: usize) -> u16 {
    let mut value = 0_u16;
    let mut source = 0;
    while source < WINDOW {
        if source == wanted {
            value = window[source];
        }
        source += 1;
    }
    value
}

/// Verify-round GDN convolution that also publishes the fold's inputs.
///
/// Computes exactly `causal_conv4_bf16_ninfer_silu` (tap-ordered `mul.rn`/`add.rn`
/// convolution, BF16 rounding, NInfer FP32 SiLU, BF16 rounding) into `output`, and in
/// the same pass per channel: stores the pre-verify history rows to `pre_history`,
/// the raw `input` rows to `qkv_record`, and replaces `history` with the last three
/// rows of `[history(3), input(rows)]`. The FP32 convolution/SiLU diagnostics of the
/// legacy entry are not written. `history` is read and written in place: only the
/// thread that owns a channel touches that channel's history slots, and all reads
/// precede all writes in that thread.
///
/// # Safety
/// Launch `grid = [channels / 64, 1, 1]` and `block = [64, 1, 1]`. `rows` must be
/// 1..=5 and `channels` a multiple of 64 (other values return without effect).
/// `input` and `qkv_record` cover `rows * channels` BF16, `weight` covers
/// `4 * channels`, `history` and `pre_history` cover `3 * channels`, `output` covers
/// `rows * channels`. `history`, `pre_history`, `qkv_record` and `output` must be
/// mutually disjoint and disjoint from `input` and `weight`, aligned, and live until
/// completion. The host must validate finite inputs.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_verify_conv_v2(
    input: *const u16,
    weight: *const u16,
    history: *mut u16,
    pre_history: *mut u16,
    qkv_record: *mut u16,
    output: *mut u16,
    rows: u32,
    channels: u32,
) {
    crate::grid_dependency::wait();
    let (block, thread) = conv_coordinates();
    let (rows, channels) = (rows as usize, channels as usize);
    let channel = block as usize * CONV_BLOCK + thread as usize;
    if !(1..=CONV_MAX_ROWS).contains(&rows) || channels % CONV_BLOCK != 0 || channel >= channels {
        return;
    }
    let mut window = [0_u16; WINDOW];
    let mut slot = 0;
    while slot < HISTORY_ROWS {
        // SAFETY: `history` covers three rows of `channels` BF16 values.
        window[slot] = unsafe { *history.add(slot * channels + channel) };
        slot += 1;
    }
    let mut row = 0;
    while row < CONV_MAX_ROWS {
        if row < rows {
            // SAFETY: `input` covers `rows` rows of `channels` BF16 values.
            window[HISTORY_ROWS + row] = unsafe { *input.add(row * channels + channel) };
        }
        row += 1;
    }
    let mut taps = [0.0_f32; 4];
    let mut tap = 0;
    while tap < 4 {
        // SAFETY: `weight` covers four tap rows of `channels` BF16 values.
        taps[tap] = decode_bf16(unsafe { *weight.add(tap * channels + channel) });
        tap += 1;
    }
    row = 0;
    while row < CONV_MAX_ROWS {
        if row < rows {
            let mut convolution = 0.0_f32;
            tap = 0;
            while tap < 4 {
                let product = multiply_rn(decode_bf16(pick(&window, row + tap)), taps[tap]);
                convolution = add_rn(convolution, product);
                tap += 1;
            }
            let activation = decode_bf16(encode_bf16_rne(convolution));
            let silu = super::silu::silu_ninfer(activation);
            // SAFETY: Each (row, channel) output has exactly one writing thread.
            unsafe {
                output
                    .add(row * channels + channel)
                    .write(encode_bf16_rne(silu));
                qkv_record
                    .add(row * channels + channel)
                    .write(pick(&window, HISTORY_ROWS + row));
            }
        }
        row += 1;
    }
    slot = 0;
    while slot < HISTORY_ROWS {
        // SAFETY: This thread owns this channel's history slots; all reads are done.
        unsafe {
            pre_history
                .add(slot * channels + channel)
                .write(window[slot]);
            history
                .add(slot * channels + channel)
                .write(pick(&window, rows + slot));
        }
        slot += 1;
    }
    crate::grid_dependency::launch_dependents();
}

/// `gdn_recurrent_ninfer_record` that also stores the fold's `k` and `decay` records.
///
/// The first fourteen arguments, launch shape and arithmetic are exactly those of
/// `gdn_recurrent_ninfer_record`, so `state`, `out`, `unrounded`, `pre_state` and
/// `delta` are bit-identical to it. In addition the CTAs with `state_tile == 0`,
/// `warp == 0` store the loaded `k` lane slices (one CTA per key head, the first
/// value head of its group) to `k_record` with `k`'s `[rows, key_heads, width]`
/// layout, and lane zero stores `decay` to `decay_record` (`[rows, value_heads]`).
///
/// # Safety
/// Every `gdn_record` requirement holds. `k_record` must cover
/// `rows * key_heads * width` writable 16-byte-aligned `f32` values and
/// `decay_record` `rows * value_heads` writable `f32` values, both disjoint from every
/// other argument and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_recurrent_ninfer_record_v2(
    q: *const f32,
    k: *const f32,
    qkv: *const u16,
    beta: *const u16,
    decay: *const f32,
    state: *mut f32,
    out: *mut u16,
    unrounded: *mut f32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
    pre_state: *mut f32,
    delta: *mut f32,
    k_record: *mut f32,
    decay_record: *mut f32,
) {
    crate::grid_dependency::wait();
    let (value_head, state_tile, lane, warp) = coordinates();
    let rows = rows as usize;
    if !(1..=RECORD_MAX_ROWS).contains(&rows)
        || width as usize != STATE_DIM
        || value_head >= value_heads
    {
        return;
    }
    let (key_heads, value_heads) = (key_heads as usize, value_heads as usize);
    let at = Coordinates {
        value_head: value_head as usize,
        dv_base: state_tile as usize * BLOCK_DV + warp as usize * DV_PER_WARP,
        dqk_base: lane as usize * QK_PER_LANE,
    };
    if at.dv_base >= STATE_DIM {
        return;
    }
    let group = value_heads / key_heads;
    let key_head = at.value_head / group;
    let qk_lane = key_head * STATE_DIM + at.dqk_base;
    let qk_stride = key_heads * STATE_DIM;
    let qkv_stride = (2 * key_heads + value_heads) * STATE_DIM;
    let value_row = (2 * key_heads + at.value_head) * STATE_DIM + at.dv_base;
    let output_index = at.value_head * STATE_DIM + at.dv_base + lane as usize;
    let output_stride = value_heads * STATE_DIM;
    let head_offset = at.value_head * STATE_DIM * STATE_DIM;
    let owns_key = state_tile == 0 && warp == 0 && at.value_head % group == 0;
    let owns_decay = state_tile == 0 && warp == 0 && lane == 0;

    // SAFETY: `state` and `pre_state` each cover `value_heads` heads of state.
    let (head, pre_head) = unsafe { (state.add(head_offset), pre_state.add(head_offset)) };
    // SAFETY: `head` covers this value head's `STATE_DIM * STATE_DIM` state.
    let mut tile = unsafe { load_state_tile(head, &at) };
    // SAFETY: This lane exclusively owns these pre-state keys and value columns.
    unsafe { store_state_tile(pre_head, &at, &tile) };
    let mut row = 0;
    while row < rows {
        let gate_index = row * value_heads + at.value_head;
        // SAFETY: Host-validated extents cover this row's Q/K lane slices, gates and V.
        let (key, query, alpha, beta_value, v_local) = unsafe {
            let v_local = if (lane as usize) < DV_PER_WARP {
                decode_bf16(*qkv.add(row * qkv_stride + value_row + lane as usize))
            } else {
                0.0
            };
            (
                load4(k.add(row * qk_stride + qk_lane)),
                load4(q.add(row * qk_stride + qk_lane)),
                *decay.add(gate_index),
                decode_bf16(*beta.add(gate_index)),
                v_local,
            )
        };
        if owns_key {
            // SAFETY: One CTA per key head and row writes each 16-byte key lane slice.
            unsafe { store4(k_record.add(row * qk_stride + qk_lane), key) };
        }
        if owns_decay {
            // SAFETY: One lane per (row, value head) writes this decay element.
            unsafe { decay_record.add(gate_index).write(alpha) };
        }
        let deltas = apply_gdn_transition(&mut tile, &key, v_local, alpha, beta_value);
        let attention = readout(&tile, &query, lane);
        if (lane as usize) < DV_PER_WARP {
            let index = row * output_stride + output_index;
            // SAFETY: Each (row, head, column) element has exactly one writing lane.
            unsafe {
                unrounded.add(index).write(attention);
                out.add(index).write(encode_bf16_rne(attention));
                delta.add(index).write(lane_value(&deltas, lane));
            }
        }
        row += 1;
    }
    // SAFETY: This lane exclusively owns its keys for this warp's value columns.
    unsafe { store_state_tile(head, &at, &tile) };
    crate::grid_dependency::launch_dependents();
}
