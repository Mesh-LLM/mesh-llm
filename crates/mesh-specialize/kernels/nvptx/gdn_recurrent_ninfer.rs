// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' Gated DeltaNet recurrent implementation at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/linear_attention/gated_delta_net/recurrent.cuh.
// Modification notice: Rust NVPTX port of the single-token batch-update schedule
// (`recurrent_batch_update_kernel`) restricted to state dim 128 and one state
// slot, looping 1..=15 time-major rows with the state tile held in registers
// (NInfer runs its recurrent path below `kMinTokens = 16`); reads this crate's `[value_head, key, column]` state layout,
// pre-normalized FP32 Q/K, precomputed decay and BF16 beta; writes FP32 and BF16
// RNE outputs; explicit PTX loads, shuffles and rounded FP32 arithmetic.
use core::arch::asm;

/// Ninfer `kStateDim`: the only head width this schedule admits.
pub(super) const STATE_DIM: usize = 128;
/// Ninfer `kDvPerWarp`: value columns owned by one warp.
pub(super) const DV_PER_WARP: usize = 4;
/// Ninfer `kBlockDv = kNumWarps * kDvPerWarp` with `kNumWarps = 4`.
pub(super) const BLOCK_DV: usize = 16;
/// Ninfer `kQkPerLane = kStateDim / kWarpSize`: keys owned by one lane.
pub(super) const QK_PER_LANE: usize = 4;
/// Rows below NInfer's chunked `kMinTokens = 16` use this recurrent schedule.
pub(super) const MAX_ROWS: usize = 15;

/// Ninfer `RecurrentCoordinates` subset for one row and one state slot.
pub(super) struct Coordinates {
    pub(super) value_head: usize,
    /// First value column of this warp, `state_tile * kBlockDv + warp * kDvPerWarp`.
    pub(super) dv_base: usize,
    /// First key of this lane, `lane * kQkPerLane`.
    pub(super) dqk_base: usize,
}

#[inline(always)]
pub(super) fn coordinates() -> (u32, u32, u32, u32) {
    let (value_head, state_tile, lane, warp): (u32, u32, u32, u32);
    // SAFETY: Reads the calling thread's CTA and thread coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {value_head}, %ctaid.x;",
            "mov.u32 {state_tile}, %ctaid.z;",
            "mov.u32 {lane}, %tid.x;",
            "mov.u32 {warp}, %tid.y;",
            value_head = out(reg32) value_head,
            state_tile = out(reg32) state_tile,
            lane = out(reg32) lane,
            warp = out(reg32) warp,
            options(nomem, nostack),
        )
    };
    (value_head, state_tile, lane, warp)
}

#[inline(always)]
pub(super) fn decode_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
pub(super) fn encode_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = bits & 0x7f80_0000;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0x7f80_0000 && mantissa != 0 {
        return 0x7fc0;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[inline(always)]
fn fma_rn(left: f32, right: f32, addend: f32) -> f32 {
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

#[inline(always)]
pub(super) fn multiply_rn(left: f32, right: f32) -> f32 {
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
pub(super) fn add_rn(left: f32, right: f32) -> f32 {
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

/// Ninfer `warp_sum<kWarpSize>`: butterfly offsets 16, 8, 4, 2, 1.
#[inline(always)]
fn warp_sum(mut value: f32) -> f32 {
    let mut offset = 16_u32;
    while offset != 0 {
        let partner: f32;
        // SAFETY: Every lane of the warp executes this full-mask shuffle convergently.
        unsafe {
            asm!(
                "shfl.sync.bfly.b32 {partner}, {value}, {offset}, 0x1f, 0xffffffff;",
                partner = out(reg32) partner,
                value = in(reg32) value,
                offset = in(reg32) offset,
                options(nomem, nostack),
            )
        };
        value = add_rn(value, partner);
        offset >>= 1;
    }
    value
}

/// Ninfer `__shfl_sync(0xffffffff, v_local, r, kWarpSize)`.
#[inline(always)]
fn broadcast(value: f32, source_lane: u32) -> f32 {
    let result: f32;
    // SAFETY: Every lane of the warp executes this full-mask shuffle convergently.
    unsafe {
        asm!(
            "shfl.sync.idx.b32 {result}, {value}, {source_lane}, 0x1f, 0xffffffff;",
            result = out(reg32) result,
            value = in(reg32) value,
            source_lane = in(reg32) source_lane,
            options(nomem, nostack),
        )
    };
    result
}

/// Ninfer `load_vec<float4>`; caller guarantees four readable 16-byte-aligned floats.
#[inline(always)]
pub(super) unsafe fn load4(pointer: *const f32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    // SAFETY: Caller supplies four readable FP32 values at a 16-byte boundary.
    unsafe {
        asm!(
            "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{pointer}];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            pointer = in(reg64) pointer as u64,
            options(nostack, readonly),
        )
    };
    [a, b, c, d]
}

/// Ninfer `store_vec<float4>`; caller guarantees four writable 16-byte-aligned floats.
#[inline(always)]
pub(super) unsafe fn store4(pointer: *mut f32, value: [f32; 4]) {
    // SAFETY: Caller supplies four writable FP32 values at a 16-byte boundary.
    unsafe {
        asm!(
            "st.global.v4.f32 [{pointer}], {{{a}, {b}, {c}, {d}}};",
            pointer = in(reg64) pointer as u64,
            a = in(reg32) value[0],
            b = in(reg32) value[1],
            c = in(reg32) value[2],
            d = in(reg32) value[3],
            options(nostack),
        )
    };
}

/// Ninfer `load_state_tile`, transposed for this crate's `[key, column]` layout:
/// lane key `dqk_base + c` holds value columns `dv_base..dv_base + 4` contiguously,
/// so one vector load fills `state[0..4][c]`.
#[inline(always)]
pub(super) unsafe fn load_state_tile(head: *const f32, at: &Coordinates) -> [[f32; QK_PER_LANE]; DV_PER_WARP] {
    let mut state = [[0.0_f32; QK_PER_LANE]; DV_PER_WARP];
    let mut c = 0;
    while c < QK_PER_LANE {
        // SAFETY: The caller's head pointer covers `STATE_DIM * STATE_DIM` floats.
        let columns = unsafe { load4(head.add((at.dqk_base + c) * STATE_DIM + at.dv_base)) };
        let mut r = 0;
        while r < DV_PER_WARP {
            state[r][c] = columns[r];
            r += 1;
        }
        c += 1;
    }
    state
}

/// Ninfer `store_state_tile` with the same transposition as `load_state_tile`.
#[inline(always)]
pub(super) unsafe fn store_state_tile(head: *mut f32, at: &Coordinates, state: &[[f32; QK_PER_LANE]; DV_PER_WARP]) {
    let mut c = 0;
    while c < QK_PER_LANE {
        let columns = [state[0][c], state[1][c], state[2][c], state[3][c]];
        // SAFETY: This lane exclusively owns these keys for this warp's value columns.
        unsafe { store4(head.add((at.dqk_base + c) * STATE_DIM + at.dv_base), columns) };
        c += 1;
    }
}

/// Ninfer `apply_gdn_transition` (recurrent.cuh:99-117). `alpha` is our
/// precomputed `decay = exp(g)`; Ninfer evaluates `expf(g)` here instead.
/// FMA placement mirrors nvcc's default `-fmad=true` contraction of the source.
/// Returns the per-column update `delta`, identical in every lane of the warp;
/// `gdn_recurrent_ninfer` discards it and `gdn_recurrent_ninfer_record` stores it.
#[inline(always)]
pub(super) fn apply_gdn_transition(
    state: &mut [[f32; QK_PER_LANE]; DV_PER_WARP],
    key: &[f32; QK_PER_LANE],
    v_local: f32,
    alpha: f32,
    beta: f32,
) -> [f32; DV_PER_WARP] {
    let mut deltas = [0.0_f32; DV_PER_WARP];
    let mut r = 0;
    while r < DV_PER_WARP {
        let mut partial = 0.0_f32;
        let mut c = 0;
        while c < QK_PER_LANE {
            partial = fma_rn(state[r][c], key[c], partial);
            c += 1;
        }
        let partial = warp_sum(partial);
        let v_r = broadcast(v_local, r as u32);
        let delta = multiply_rn(beta, fma_rn(-alpha, partial, v_r));
        c = 0;
        while c < QK_PER_LANE {
            state[r][c] = fma_rn(alpha, state[r][c], multiply_rn(delta, key[c]));
            c += 1;
        }
        deltas[r] = delta;
        r += 1;
    }
    deltas
}

/// `values[lane]` for lanes `0..DV_PER_WARP` with constant register indices only
/// (a dynamic index would spill the array to local memory).
#[inline(always)]
pub(super) fn lane_value(values: &[f32; DV_PER_WARP], lane: u32) -> f32 {
    let mut selected = 0.0_f32;
    let mut r = 0;
    while r < DV_PER_WARP {
        if lane == r as u32 {
            selected = values[r];
        }
        r += 1;
    }
    selected
}

/// Ninfer `readout_and_store<false>` (recurrent.cuh:119-137): lane `r` keeps the
/// warp-reduced dot for value column `dv_base + r`. Ninfer's trailing `* scale` is
/// omitted because our Q already carries the `1 / sqrt(width)` factor.
#[inline(always)]
pub(super) fn readout(state: &[[f32; QK_PER_LANE]; DV_PER_WARP], query: &[f32; QK_PER_LANE], lane: u32) -> f32 {
    let mut attention = 0.0_f32;
    let mut r = 0;
    while r < DV_PER_WARP {
        let mut partial = 0.0_f32;
        let mut c = 0;
        while c < QK_PER_LANE {
            partial = fma_rn(state[r][c], query[c], partial);
            c += 1;
        }
        let partial = warp_sum(partial);
        if lane == r as u32 {
            attention = partial;
        }
        r += 1;
    }
    attention
}

/// GDN recurrence for 1..=15 rows with Ninfer's register-resident schedule.
///
/// Argument list, input semantics and state layout match `gdn_recurrent`: state is
/// `[value_heads, width, width]` FP32 indexed `[head][key][column]`; `q` and `k` are
/// already L2-normalized FP32 `[rows, key_heads, width]` (Q also scaled by
/// `1 / sqrt(width)`) by `gdn_qk_norm`, so no normalization happens here; `decay`
/// is `exp(g)` and `beta` the BF16 sigmoid from `gdn_gates`; V is read from the
/// time-major BF16 QKV row. Each CTA owns one value head and 16 value columns;
/// each warp owns 4 columns and each lane 4 keys, holding a 4x4 FP32 state tile in
/// registers. Per Ninfer, the row first decays and predicts with a warp-reduced
/// state-key dot, applies the delta update, then reads out with a warp-reduced
/// state-query dot. Results are reassociated relative to `gdn_recurrent` and are
/// not bit-identical to it. Rows are applied in order; the state tile stays in
/// registers between rows and is stored once.
///
/// # Safety
/// Launch `grid = [value_heads, 1, width / 16]` and `block = [32, 4, 1]`. `rows`
/// must be 1..=15, `width` must be 128, `key_heads` 1..=64, and `value_heads` 1..=256
/// and divisible by `key_heads`; any other `rows` or `width` returns without
/// effect. Extents are those of `gdn_recurrent`. `q`, `k` and
/// `state` must be 16-byte aligned. Pointers must be mutually disjoint and live
/// until completion. The host must validate finite inputs and reject non-finite
/// or overflowing outputs.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_recurrent_ninfer(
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
) {
    let (value_head, state_tile, lane, warp) = coordinates();
    let rows = rows as usize;
    if !(1..=MAX_ROWS).contains(&rows) || width as usize != STATE_DIM || value_head >= value_heads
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
    let key_head = at.value_head / (value_heads / key_heads);
    let qk_lane = key_head * STATE_DIM + at.dqk_base;
    let qk_stride = key_heads * STATE_DIM;
    let qkv_stride = (2 * key_heads + value_heads) * STATE_DIM;
    let value_row = (2 * key_heads + at.value_head) * STATE_DIM + at.dv_base;
    let output_index = at.value_head * STATE_DIM + at.dv_base + lane as usize;
    let output_stride = value_heads * STATE_DIM;

    // SAFETY: `state` covers `value_heads` heads of `STATE_DIM * STATE_DIM` state.
    let head = unsafe { state.add(at.value_head * STATE_DIM * STATE_DIM) };
    // SAFETY: `head` covers this value head's `STATE_DIM * STATE_DIM` state.
    let mut tile = unsafe { load_state_tile(head, &at) };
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
        apply_gdn_transition(&mut tile, &key, v_local, alpha, beta_value);
        let attention = readout(&tile, &query, lane);
        if (lane as usize) < DV_PER_WARP {
            let index = row * output_stride + output_index;
            // SAFETY: Each (row, head, column) output element has exactly one writing lane.
            unsafe {
                unrounded.add(index).write(attention);
                out.add(index).write(encode_bf16_rne(attention));
            }
        }
        row += 1;
    }
    // SAFETY: This lane exclusively owns its keys for this warp's value columns.
    unsafe { store_state_tile(head, &at, &tile) };
}

/// `gdn_recurrent_ninfer` that also records what a speculative fold needs.
///
/// The first twelve arguments, launch shape and arithmetic are exactly those of
/// `gdn_recurrent_ninfer`, so `state`, `out` and `unrounded` are bit-identical to
/// it. In addition, before the first row the loaded register tile is stored to
/// `pre_state` (the pre-verify recurrent state, same `[value_heads, width, width]`
/// layout), and after each row's transition the per-column update `delta` is stored
/// to `delta` as row-major `[rows, value_heads, width]` FP32. Replaying
/// `state = fma(decay, state, delta * k)` over the first `a` rows from `pre_state`
/// (`gdn_replay_state_fma`) reproduces this kernel's state after row `a` bit for bit,
/// because every state element is updated independently with the same operands.
///
/// # Safety
/// Every `gdn_recurrent_ninfer` requirement holds. `pre_state` must cover
/// `value_heads * width * width` writable 16-byte-aligned `f32` values and `delta`
/// `rows * value_heads * width` writable `f32` values; both must be disjoint from
/// every other argument and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_recurrent_ninfer_record(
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
) {
    let (value_head, state_tile, lane, warp) = coordinates();
    let rows = rows as usize;
    if !(1..=MAX_ROWS).contains(&rows) || width as usize != STATE_DIM || value_head >= value_heads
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
    let key_head = at.value_head / (value_heads / key_heads);
    let qk_lane = key_head * STATE_DIM + at.dqk_base;
    let qk_stride = key_heads * STATE_DIM;
    let qkv_stride = (2 * key_heads + value_heads) * STATE_DIM;
    let value_row = (2 * key_heads + at.value_head) * STATE_DIM + at.dv_base;
    let output_index = at.value_head * STATE_DIM + at.dv_base + lane as usize;
    let output_stride = value_heads * STATE_DIM;
    let head_offset = at.value_head * STATE_DIM * STATE_DIM;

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
        let deltas = apply_gdn_transition(&mut tile, &key, v_local, alpha, beta_value);
        let attention = readout(&tile, &query, lane);
        if (lane as usize) < DV_PER_WARP {
            let index = row * output_stride + output_index;
            // SAFETY: Each (row, head, column) element has exactly one writing lane;
            // `delta` shares the `[rows, value_heads, width]` output indexing.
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
}
