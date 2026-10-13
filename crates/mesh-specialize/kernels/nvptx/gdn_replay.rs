use core::arch::asm;

#[inline(always)]
fn value_head_and_column() -> (u32, u32) {
    let value_head: u32;
    let column: u32;
    // SAFETY: Reads the calling thread's CTA and thread coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {value_head}, %ctaid.x;",
            "mov.u32 {column}, %tid.x;",
            value_head = out(reg32) value_head,
            column = out(reg32) column,
            options(nomem, nostack),
        )
    };
    (value_head, column)
}

#[inline(always)]
fn decode_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
fn encode_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = bits & 0x7f80_0000;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0x7f80_0000 && mantissa != 0 {
        return 0x7fc0;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[inline(always)]
fn fp32_multiply_rn(left: f32, right: f32) -> f32 {
    let product: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects.
    unsafe {
        asm!(
            "mul.rn.f32 {product}, {left}, {right};",
            product = out(reg32) product,
            left = in(reg32) left,
            right = in(reg32) right,
            options(nomem, nostack),
        )
    };
    product
}

#[inline(always)]
fn fp32_add_rn(left: f32, right: f32) -> f32 {
    let sum: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects.
    unsafe {
        asm!(
            "add.rn.f32 {sum}, {left}, {right};",
            sum = out(reg32) sum,
            left = in(reg32) left,
            right = in(reg32) right,
            options(nomem, nostack),
        )
    };
    sum
}

#[inline(always)]
fn fp32_subtract_rn(left: f32, right: f32) -> f32 {
    let difference: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects.
    unsafe {
        asm!(
            "sub.rn.f32 {difference}, {left}, {right};",
            difference = out(reg32) difference,
            left = in(reg32) left,
            right = in(reg32) right,
            options(nomem, nostack),
        )
    };
    difference
}

/// Run the Qwen GDN recurrence and record each computed update delta.
///
/// The first twelve arguments and their order match `gdn_recurrent`. The final
/// buffer is row-major `[rows, value_heads, width]`; keys and decay values stay
/// in their caller-owned inputs. A CTA owns one value head and each thread owns
/// one value column, matching the recurrence kernel's state ownership.
///
/// # Safety
/// Launch `grid = [value_heads, 1, 1]` and `block = [width, 1, 1]`. `rows` must
/// be 1..=5, `key_heads` 1..=64, `value_heads` 1..=256 and divisible by
/// `key_heads`, and `width` must be a power of two in 1..=256. The first twelve
/// arguments have the `gdn_recurrent` pointer extents and alignment contract.
/// `replay_delta` must cover `rows * value_heads * width` writable `f32` values.
/// All pointers must be mutually disjoint and live through completion; the host
/// validates finite inputs and rejects non-finite or overflowing outputs.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_recurrent_record(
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
    replay_delta: *mut f32,
) {
    let (value_head, column) = value_head_and_column();
    if value_head >= value_heads || column >= width {
        return;
    }

    let value_head = value_head as usize;
    let column = column as usize;
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let width = width as usize;
    let rows = rows as usize;
    let key_head = value_head / (value_heads / key_heads);
    let state_head_start = value_head * width * width;
    let input_row_width = (2 * key_heads + value_heads) * width;
    let output_row_width = value_heads * width;

    let mut row = 0;
    while row < rows {
        let qk_head_start = (row * key_heads + key_head) * width;
        let qkv_row_start = row * input_row_width;
        let v_start = qkv_row_start + (2 * key_heads + value_head) * width + column;
        let gate_index = row * value_heads + value_head;
        // SAFETY: Row/head indices and host-validated tensor extents cover these inputs.
        let (value, beta_value, decay_value) = unsafe {
            (
                decode_bf16(*qkv.add(v_start)),
                decode_bf16(*beta.add(gate_index)),
                *decay.add(gate_index),
            )
        };

        let mut prediction = 0.0_f32;
        let mut key_index = 0;
        while key_index < width {
            let state_index = state_head_start + key_index * width + column;
            // SAFETY: This CTA/thread exclusively owns this state column.
            let decayed_state = unsafe { fp32_multiply_rn(*state.add(state_index), decay_value) };
            // SAFETY: Q/K tensors contain the mapped unrepeated key head for this row.
            let key_value = unsafe { *k.add(qk_head_start + key_index) };
            let prediction_term = fp32_multiply_rn(decayed_state, key_value);
            prediction = fp32_add_rn(prediction, prediction_term);
            // SAFETY: This CTA/thread exclusively owns this state column.
            unsafe { state.add(state_index).write(decayed_state) };
            key_index += 1;
        }

        let prediction_delta = fp32_subtract_rn(value, prediction);
        let delta = fp32_multiply_rn(prediction_delta, beta_value);
        let output_index = row * output_row_width + value_head * width + column;
        // SAFETY: This CTA/thread owns this distinct replay record element.
        unsafe { replay_delta.add(output_index).write(delta) };

        let mut accumulator = 0.0_f32;
        key_index = 0;
        while key_index < width {
            let state_index = state_head_start + key_index * width + column;
            // SAFETY: This CTA/thread exclusively owns this state column.
            let current_state = unsafe { *state.add(state_index) };
            // SAFETY: Q/K tensors contain the mapped unrepeated key head for this row.
            let key_value = unsafe { *k.add(qk_head_start + key_index) };
            let update = fp32_multiply_rn(key_value, delta);
            let updated_state = fp32_add_rn(current_state, update);
            // SAFETY: This CTA/thread exclusively owns this state column.
            unsafe { state.add(state_index).write(updated_state) };

            // SAFETY: Q contains the mapped unrepeated key head for this row.
            let query_value = unsafe { *q.add(qk_head_start + key_index) };
            let output_term = fp32_multiply_rn(updated_state, query_value);
            accumulator = fp32_add_rn(accumulator, output_term);
            key_index += 1;
        }

        // SAFETY: Each CTA/thread writes one distinct output element in each extent.
        unsafe {
            unrounded.add(output_index).write(accumulator);
            out.add(output_index).write(encode_bf16_rne(accumulator));
        }
        row += 1;
    }
}

/// Replay recorded GDN deltas over a caller-owned base recurrent state.
///
/// `k` is `[rows, key_heads, width]`, `decay` is `[rows, value_heads]`,
/// `delta` is `[rows, value_heads, width]`, and `state` is
/// `[value_heads, width, width]`. The CTA/head and thread/column mapping is
/// identical to `gdn_recurrent_record`.
///
/// # Safety
/// Launch `grid = [value_heads, 1, 1]` and `block = [width, 1, 1]`. `rows` must
/// be 1..=5, `key_heads` 1..=64, `value_heads` 1..=256 and divisible by
/// `key_heads`, and `width` must be a power of two in 1..=256. `k`, `decay`, and
/// `delta` must cover their stated readable extents; `state` must cover
/// `value_heads * width * width` readable and writable `f32` values. All extents
/// and index arithmetic must fit `usize`; pointers must be aligned, mutually
/// disjoint and live until completion. The host validates finite inputs and
/// rejects non-finite or overflowing state updates.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_replay_state(
    k: *const f32,
    decay: *const f32,
    delta: *const f32,
    state: *mut f32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
) {
    let (value_head, column) = value_head_and_column();
    if value_head >= value_heads || column >= width {
        return;
    }

    let value_head = value_head as usize;
    let column = column as usize;
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let width = width as usize;
    let rows = rows as usize;
    let key_head = value_head / (value_heads / key_heads);
    let state_head_start = value_head * width * width;
    let key_row_width = key_heads * width;

    let mut row = 0;
    while row < rows {
        let qk_head_start = row * key_row_width + key_head * width;
        let decay_index = row * value_heads + value_head;
        let delta_index = (row * value_heads + value_head) * width + column;
        // SAFETY: Row/head indices and host-validated extents cover these inputs.
        let (decay_value, delta_value) =
            unsafe { (*decay.add(decay_index), *delta.add(delta_index)) };

        let mut key_index = 0;
        while key_index < width {
            let state_index = state_head_start + key_index * width + column;
            // SAFETY: This CTA/thread exclusively owns this state column.
            let current_state = unsafe { *state.add(state_index) };
            // SAFETY: K contains the mapped unrepeated key head for this row.
            let key_value = unsafe { *k.add(qk_head_start + key_index) };
            let decayed_state = fp32_multiply_rn(current_state, decay_value);
            let update = fp32_multiply_rn(key_value, delta_value);
            let updated_state = fp32_add_rn(decayed_state, update);
            // SAFETY: This CTA/thread exclusively owns this state column.
            unsafe { state.add(state_index).write(updated_state) };
            key_index += 1;
        }
        row += 1;
    }
}

#[inline(always)]
fn fp32_fma_rn(left: f32, right: f32, addend: f32) -> f32 {
    let result: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects.
    unsafe {
        asm!(
            "fma.rn.f32 {result}, {left}, {right}, {addend};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            addend = in(reg32) addend,
            options(nomem, nostack),
        )
    };
    result
}

/// Replay deltas recorded by `gdn_recurrent_ninfer_record` over its saved pre-state.
///
/// Arguments, extents and launch shape match `gdn_replay_state`. Each state element
/// is updated as `fma.rn(decay, state, mul.rn(delta, k))`, the exact operation and
/// operand order of `gdn_recurrent_ninfer`'s `apply_gdn_transition`, so replaying the
/// first `rows` recorded rows reproduces that kernel's state after those rows bit for
/// bit. It must not be paired with `gdn_recurrent_record` deltas (whose live update
/// is a separate multiply and add).
///
/// # Safety
/// Identical to `gdn_replay_state`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_replay_state_fma(
    k: *const f32,
    decay: *const f32,
    delta: *const f32,
    state: *mut f32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
) {
    let (value_head, column) = value_head_and_column();
    if value_head >= value_heads || column >= width {
        return;
    }

    let value_head = value_head as usize;
    let column = column as usize;
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let width = width as usize;
    let rows = rows as usize;
    let key_head = value_head / (value_heads / key_heads);
    let state_head_start = value_head * width * width;
    let key_row_width = key_heads * width;

    let mut row = 0;
    while row < rows {
        let qk_head_start = row * key_row_width + key_head * width;
        let decay_index = row * value_heads + value_head;
        let delta_index = (row * value_heads + value_head) * width + column;
        // SAFETY: Row/head indices and host-validated extents cover these inputs.
        let (decay_value, delta_value) =
            unsafe { (*decay.add(decay_index), *delta.add(delta_index)) };

        let mut key_index = 0;
        while key_index < width {
            let state_index = state_head_start + key_index * width + column;
            // SAFETY: This CTA/thread exclusively owns this state column.
            let current_state = unsafe { *state.add(state_index) };
            // SAFETY: K contains the mapped unrepeated key head for this row.
            let key_value = unsafe { *k.add(qk_head_start + key_index) };
            let update = fp32_multiply_rn(delta_value, key_value);
            let updated_state = fp32_fma_rn(decay_value, current_state, update);
            // SAFETY: This CTA/thread exclusively owns this state column.
            unsafe { state.add(state_index).write(updated_state) };
            key_index += 1;
        }
        row += 1;
    }
}

/// `u64` words in one `gdn_fold_batched` table entry, in this order: `k`, `decay`,
/// `delta`, `pre_state`, `state`, `pre_history`, `qkv`, `history`. The host mirror is
/// `stream_forward/gdn_record/fold.rs::TABLE_FIELDS`.
const FOLD_TABLE_FIELDS: usize = 8;
/// Largest accepted row count a batched fold replays (the verify row count).
const FOLD_MAX_ROWS: usize = 5;
/// Rows of the `[3, channels]` convolution history.
const FOLD_HISTORY_ROWS: usize = 3;

#[inline(always)]
fn fold_coordinates() -> (u32, u32, u32) {
    let value_head: u32;
    let layer: u32;
    let column: u32;
    // SAFETY: Reads the calling thread's CTA and thread coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {value_head}, %ctaid.x;",
            "mov.u32 {layer}, %ctaid.y;",
            "mov.u32 {column}, %tid.x;",
            value_head = out(reg32) value_head,
            layer = out(reg32) layer,
            column = out(reg32) column,
            options(nomem, nostack),
        )
    };
    (value_head, layer, column)
}

/// One `gdn_replay_state` element update: `add.rn(mul.rn(state, decay), mul.rn(k, delta))`.
#[inline(always)]
fn replay_step_separate(state: f32, decay: f32, key: f32, delta: f32) -> f32 {
    let decayed_state = fp32_multiply_rn(state, decay);
    let update = fp32_multiply_rn(key, delta);
    fp32_add_rn(decayed_state, update)
}

/// One `gdn_replay_state_fma` element update: `fma.rn(decay, state, mul.rn(delta, k))`.
#[inline(always)]
fn replay_step_fma(state: f32, decay: f32, key: f32, delta: f32) -> f32 {
    let update = fp32_multiply_rn(delta, key);
    fp32_fma_rn(decay, state, update)
}

/// Shared body of the batched folds. `FMA` selects the `gdn_replay_state_fma` update.
///
/// Each state element's recurrence depends only on that element and the row's
/// decay, key and delta, so loading `pre_state` once, applying rows `0..rows` in
/// order with the per-layer kernel's exact rounded operations, and storing once
/// into `state` produces the bits of copy-then-replay-in-place.
///
/// # Safety
/// The contract of `gdn_fold_batched`.
#[inline(always)]
unsafe fn fold_batched<const FMA: bool>(
    table: *const u64,
    layers: u32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
) {
    let (value_head, layer, column) = fold_coordinates();
    if value_head >= value_heads
        || layer >= layers
        || column >= width
        || rows == 0
        || rows as usize > FOLD_MAX_ROWS
    {
        return;
    }

    let value_head = value_head as usize;
    let column = column as usize;
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let width = width as usize;
    let rows = rows as usize;
    let entry = layer as usize * FOLD_TABLE_FIELDS;
    // SAFETY: The table holds `layers` entries of `FOLD_TABLE_FIELDS` device addresses.
    let field = |index: usize| -> usize { unsafe { *table.add(entry + index) as usize } };
    let k = field(0) as *const f32;
    let decay = field(1) as *const f32;
    let delta = field(2) as *const f32;
    let pre_state = field(3) as *const f32;
    let state = field(4) as *mut f32;
    let pre_history = field(5) as *const u16;
    let qkv = field(6) as *const u16;
    let history = field(7) as *mut u16;

    let key_head = value_head / (value_heads / key_heads);
    let state_head_start = value_head * width * width;
    let key_row_width = key_heads * width;

    // Constant trip counts keep both row arrays in registers after unrolling.
    let mut decays = [0.0_f32; FOLD_MAX_ROWS];
    let mut deltas = [0.0_f32; FOLD_MAX_ROWS];
    let mut row = 0;
    while row < FOLD_MAX_ROWS {
        if row < rows {
            let decay_index = row * value_heads + value_head;
            let delta_index = (row * value_heads + value_head) * width + column;
            // SAFETY: Row/head indices and host-validated extents cover these inputs.
            unsafe {
                decays[row] = *decay.add(decay_index);
                deltas[row] = *delta.add(delta_index);
            }
        }
        row += 1;
    }

    let mut key_index = 0;
    while key_index < width {
        let state_index = state_head_start + key_index * width + column;
        // SAFETY: This CTA/thread exclusively owns this layer's state column; the
        // saved pre-verify state is read only.
        let mut current_state = unsafe { *pre_state.add(state_index) };
        let mut row = 0;
        while row < FOLD_MAX_ROWS {
            if row < rows {
                let qk_head_start = row * key_row_width + key_head * width;
                // SAFETY: K contains the mapped unrepeated key head for this row.
                let key_value = unsafe { *k.add(qk_head_start + key_index) };
                current_state = if FMA {
                    replay_step_fma(current_state, decays[row], key_value, deltas[row])
                } else {
                    replay_step_separate(current_state, decays[row], key_value, deltas[row])
                };
            }
            row += 1;
        }
        // SAFETY: This CTA/thread exclusively owns this layer's state column.
        unsafe { state.add(state_index).write(current_state) };
        key_index += 1;
    }

    // History after `rows` accepted rows is the last three rows of
    // `[pre_history(3), qkv(rows)]`; destination row `r` is combined row `rows + r`.
    let channels = (2 * key_heads + value_heads) * width;
    let threads = value_heads * width;
    let elements = FOLD_HISTORY_ROWS * channels;
    let mut index = value_head * width + column;
    while index < elements {
        let destination_row = index / channels;
        let channel = index - destination_row * channels;
        let combined = rows + destination_row;
        // SAFETY: `combined < 3` indexes the saved history; otherwise
        // `combined - 3 < rows` indexes a recorded QKV row. Each history element is
        // written by exactly one thread of this layer.
        unsafe {
            let value = if combined < FOLD_HISTORY_ROWS {
                *pre_history.add(combined * channels + channel)
            } else {
                *qkv.add((combined - FOLD_HISTORY_ROWS) * channels + channel)
            };
            history.add(index).write(value);
        }
        index += threads;
    }
}

/// Fold every GDN layer's first `rows` recorded rows in one launch (`gdn_replay_state` form).
///
/// `table` is `[layers, 8]` device addresses per layer: `k` `[5, key_heads, width]`
/// f32, `decay` `[5, value_heads]` f32, `delta` `[5, value_heads, width]` f32,
/// `pre_state` `[value_heads, width, width]` f32, `state` (the persistent recurrent
/// state, same shape), `pre_history` `[3, channels]` BF16, `qkv` `[5, channels]` BF16
/// and `history` (the persistent `[3, channels]` BF16 history), with
/// `channels = (2 * key_heads + value_heads) * width`. Writes `state` as
/// `gdn_replay_state` over `pre_state` and the rebuilt history as the per-layer
/// copies would.
///
/// # Safety
/// Launch `grid = [value_heads, layers, 1]` and `block = [width, 1, 1]`. `rows`
/// must be 1..=5 and no more than the recorded rows, `key_heads` 1..=64,
/// `value_heads` 1..=256 and divisible by `key_heads`, `width` a power of two in
/// 1..=256, and `layers` at least 1. Every table address must be aligned, cover
/// its stated extent, and live until completion; each layer's `state` and
/// `history` must be disjoint from every other range of every layer.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_fold_batched(
    table: *const u64,
    layers: u32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
) {
    // SAFETY: Forwarded unchanged under this kernel's contract.
    unsafe { fold_batched::<false>(table, layers, rows, key_heads, value_heads, width) }
}

/// `gdn_fold_batched` with the `gdn_replay_state_fma` update, for deltas recorded
/// by `gdn_recurrent_ninfer_record`.
///
/// # Safety
/// Identical to `gdn_fold_batched`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_fold_batched_fma(
    table: *const u64,
    layers: u32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
) {
    // SAFETY: Forwarded unchanged under this kernel's contract.
    unsafe { fold_batched::<true>(table, layers, rows, key_heads, value_heads, width) }
}
