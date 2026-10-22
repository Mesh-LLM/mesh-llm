//! Private compressed-KV lane-parallel verify attention. No dispatch registration.
use super::{attention_prompt_ops as ops, attention_split::MAX_SLOTS, attention_split_math as math, kv_fp8 as codec};

#[path = "attention_split_fp8_v2/staging.rs"]
mod staging;
#[path = "attention_split_fp8_v2/state.rs"]
mod state;

const THREADS: usize = 192;
const KEYS: usize = 32;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
const TILE_BYTES: u32 = 16384;

#[derive(Clone, Copy)]
struct Inputs {
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
    partial: *mut f32,
    rows: usize,
    past: usize,
    capacity: usize,
    slots: usize,
    scale: f32,
}

#[inline(always)]
unsafe fn clear_inactive(input: Inputs, place: (usize, usize), thread: usize) {
    let (head, split) = place;
    let mut index = thread;
    while index < input.rows * 6 * STRIDE {
        let row = index / (6 * STRIDE);
        let qhead = head * 6 + (index / STRIDE) % 6;
        let item = index % STRIDE;
        let output = ((row * 24 + qhead) * input.slots + split) * STRIDE + item;
        let value = if item == 0 { f32::NEG_INFINITY } else { 0.0 };
        // SAFETY: Each thread owns disjoint elements of this CTA's inactive slot.
        unsafe { input.partial.add(output).write(value) };
        index += THREADS;
    }
}

#[inline(always)]
unsafe fn compute<const M: usize, const HW: bool>(input: Inputs, place: (usize, usize, usize), thread: usize, base: u32) {
    let (head, split, active) = place;
    let lane = thread % 32;
    let qhead = head * 6 + thread / 32;
    let total = input.past + input.rows;
    let tiles = total.div_ceil(KEYS);
    let begin = tiles * split / active;
    let end = tiles * (split + 1) / active;
    let vbuf = base + 2 * TILE_BYTES;
    let mut state = state::State::<M>::new();
    // SAFETY: All threads write unique K0 words, reading only initialized prefix rows.
    unsafe { staging::stage::<HW>(input, (base, begin * KEYS), head, thread, true) };
    math::barrier();
    for tile in begin..end {
        let step = tile - begin;
        let start = tile * KEYS;
        // SAFETY: Previous PV completed before V reuse; alternate K is no longer read.
        unsafe {
            staging::stage::<HW>(input, (vbuf, start), head, thread, false);
            if tile + 1 < end {
                let next = base + ((step + 1) & 1) as u32 * TILE_BYTES;
                staging::stage::<HW>(input, (next, start + KEYS), head, thread, true);
            }
        }
        let kbuf = base + (step & 1) as u32 * TILE_BYTES;
        // SAFETY: The preceding publication barrier initialized the current K tile.
        let scores = unsafe { state::State::<M>::scores(input, qhead, kbuf, lane) };
        let (probability, alpha) = state.update(input, start + lane, scores);
        math::barrier();
        state.accumulate(vbuf, lane, KEYS.min(total - start), &probability, &alpha);
        math::barrier();
    }
    // SAFETY: One warp owns each query head and every output channel has one writer.
    unsafe { state.store(input, qhead, split, lane) };
}

#[inline(always)]
unsafe fn dispatch<const HW: bool>(input: Inputs, shape: [u32; 3]) {
    if !(2..=8).contains(&input.rows)
        || shape != [24, 4, 256]
        || input.capacity == 0 || input.capacity > 262144
        || input.past == 0 || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0 || input.slots > MAX_SLOTS
        || !(input.scale > 0.0 && input.scale <= f32::MAX)
        || input.q as usize & 15 != 0
    { return; }
    let active = (input.past + input.rows).div_ceil(KEYS).min(input.slots);
    let (thread, head, split) = math::coordinates();
    let (thread, head, split) = (thread as usize, head as usize, split as usize);
    if head >= 4 || split >= input.slots { return; }
    // SAFETY: Shapes and specialization are CTA-uniform; no branch skips a live barrier.
    unsafe {
        if split >= active {
            clear_inactive(input, (head, split), thread);
            return;
        }
        let base = staging::shared_base();
        let place = (head, split, active);
        match input.rows {
            2 => compute::<2, HW>(input, place, thread, base),
            3 => compute::<3, HW>(input, place, thread, base),
            4 => compute::<4, HW>(input, place, thread, base),
            5 => compute::<5, HW>(input, place, thread, base),
            6 => compute::<6, HW>(input, place, thread, base),
            7 => compute::<7, HW>(input, place, thread, base),
            8 => compute::<8, HW>(input, place, thread, base),
            _ => {}
        }
    }
}

/// Compressed verify partials, exact by-value argument order of FP8 fine v1.
///
/// # Safety
/// Launch grid [4,slots,1], block [192,1,1], dynamic shared 0, static shared 49152 B.
/// Q is 16-byte-aligned finite BF16 [rows,24,256]. K/V are E4M3FN
/// [capacity,4,256], scales are aligned FP16 [capacity,4], finite and positive.
/// Initialized prefix is past+rows; no NaN codes are admitted. All allocations
/// are disjoint and live through completion. Partial is aligned FP32
/// [rows,24,slots,258]. Rows 2..8, past>0, past+rows<=capacity<=262144,
/// 1<=slots<=MAX_SLOTS, positive finite scale. Preserve v1 fine slot sizing
/// min(85,ceil((past+rows)/16)); active v2 slots are min(slots,ceil(total/32)).
/// Every admitted slot writes (max,sum,acc256), including neutral inactive slots.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_v2(
    q: *const u16, k: *const u8, v: *const u8,
    k_scale: *const u16, v_scale: *const u16, partial: *mut f32,
    rows: u32, query_heads: u32, kv_heads: u32, width: u32,
    past: u32, capacity: u32, split_slots: u32, scale: f32,
) {
    let input = Inputs { q, k, v, k_scale, v_scale, partial,
        rows: rows as usize, past: past as usize, capacity: capacity as usize,
        slots: split_slots as usize, scale };
    // SAFETY: Caller provides the documented planes and exact launch dimensions.
    unsafe { dispatch::<false>(input, [query_heads, kv_heads, width]) };
}

/// Device-position entry, exact argument order of FP8 fine v1 position.
///
/// # Safety
/// Same as attention_split_fine_fp8_v2. Position is one aligned initialized device
/// u32, updated earlier on the same stream. Grid and buffers cover every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_v2_position(
    q: *const u16, k: *const u8, v: *const u8,
    k_scale: *const u16, v_scale: *const u16, partial: *mut f32,
    position: *const u32, rows: u32, query_heads: u32, kv_heads: u32,
    width: u32, capacity: u32, split_slots: u32, scale: f32,
) {
    // SAFETY: Position is a live aligned scalar, initialized before this launch.
    let past = unsafe { position.read_volatile() };
    let input = Inputs { q, k, v, k_scale, v_scale, partial,
        rows: rows as usize, past: past as usize, capacity: capacity as usize,
        slots: split_slots as usize, scale };
    // SAFETY: Caller provides the documented planes and exact launch dimensions.
    unsafe { dispatch::<false>(input, [query_heads, kv_heads, width]) };
}

/// Hardware-decode twin of `attention_split_fine_fp8_v2` (`MESH_SPECIALIZE_KV_FP8_HW_DECODE`):
/// code pairs convert with `cvt.rn.f16x2.e4m3x2`; output bits are identical.
///
/// # Safety
/// As `attention_split_fine_fp8_v2`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_v2_hw(
    q: *const u16, k: *const u8, v: *const u8,
    k_scale: *const u16, v_scale: *const u16, partial: *mut f32,
    rows: u32, query_heads: u32, kv_heads: u32, width: u32,
    past: u32, capacity: u32, split_slots: u32, scale: f32,
) {
    let input = Inputs { q, k, v, k_scale, v_scale, partial,
        rows: rows as usize, past: past as usize, capacity: capacity as usize,
        slots: split_slots as usize, scale };
    // SAFETY: Caller provides the documented planes and exact launch dimensions.
    unsafe { dispatch::<true>(input, [query_heads, kv_heads, width]) };
}

/// Hardware-decode twin of `attention_split_fine_fp8_v2_position`.
///
/// # Safety
/// As `attention_split_fine_fp8_v2_position`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_v2_hw_position(
    q: *const u16, k: *const u8, v: *const u8,
    k_scale: *const u16, v_scale: *const u16, partial: *mut f32,
    position: *const u32, rows: u32, query_heads: u32, kv_heads: u32,
    width: u32, capacity: u32, split_slots: u32, scale: f32,
) {
    // SAFETY: Position is a live aligned scalar, initialized before this launch.
    let past = unsafe { position.read_volatile() };
    let input = Inputs { q, k, v, k_scale, v_scale, partial,
        rows: rows as usize, past: past as usize, capacity: capacity as usize,
        slots: split_slots as usize, scale };
    // SAFETY: Caller provides the documented planes and exact launch dimensions.
    unsafe { dispatch::<true>(input, [query_heads, kv_heads, width]) };
}
