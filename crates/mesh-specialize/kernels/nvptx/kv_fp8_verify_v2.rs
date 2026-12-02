//! KV_FP8_VERIFY_V2: verify (rows 2..=5) grouped FP8-QK / FP16-PV partials plus a natural merge.
//!
//! Copy of the F1b verify schedule (`kv_fp8_grouped_mma`) with: one FP16 probability plane
//! instead of the hi+lo pair, a barrier-free warp-per-row query transform overlapped with the
//! first cp.async tile, an FP16x2 V convert, an SM-count split rule (host), neutral records that
//! write only their two header words, and a merge that computes split weights once per query.
//! Record layout is the v2 partial layout: FP32 [maximum, sum, accumulator[256]] per split.
use super::{
    attention_prompt_ops as ops, attention_prompt_pipelined::unroll, attention_split_math as math,
    fp8_a8_prefill::instructions::mma_mxf8, kv_fp8 as codec, kv_fp8_hadamard as rotation,
};
use core::arch::{asm, global_asm};

mod merge;
pub(crate) mod query;
mod tile;
mod vector;

const THREADS: usize = 256;
const WARPS: usize = THREADS / 32;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
const GROUP: usize = 6;
const MAX_ROWS: usize = 5;
/// Largest split count: the merge assigns one thread per split.
const MAX_SPLITS: usize = 256;
/// Bytes of one unpadded 256-element BF16 row.
const ROW_BYTES: u32 = 512;
const LOG2_E: f32 = core::f32::consts::LOG2_E;

global_asm!(".extern .shared .align 16 .b8 kv_fp8_verify_v2_tiles[];");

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
fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Address of the module-scope CTA allocation declared above.
    unsafe {
        asm!("mov.u32 {base}, kv_fp8_verify_v2_tiles;", base=out(reg32)base, options(nostack));
    }
    base
}

/// Splits past the last active tile publish only a neutral header; the merge never reads
/// the accumulator of a record whose sum is zero.
#[inline(always)]
unsafe fn write_neutral(input: Inputs, head: usize, split: usize, thread: usize) {
    if thread < input.rows * GROUP {
        let qhead = head * GROUP + thread % GROUP;
        let offset = (((thread / GROUP) * 24 + qhead) * input.slots + split) * STRIDE;
        // SAFETY: Each thread owns the header of one distinct record in this inactive split.
        unsafe {
            input.partial.add(offset).write(f32::NEG_INFINITY);
            input.partial.add(offset + 1).write(0.0);
        }
    }
}

#[inline(always)]
unsafe fn dispatch<const VECTOR: bool, const HOIST: bool>(input: Inputs, qheads: u32, kvheads: u32, width: u32) {
    if !(2..=MAX_ROWS).contains(&input.rows)
        || qheads != 24
        || kvheads != 4
        || width != 256
        || input.capacity == 0
        || input.capacity > 262144
        || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0
        || input.slots > MAX_SPLITS
        || !(input.scale > 0.0 && input.scale <= f32::MAX)
        || (input.q as usize | input.k as usize | input.v as usize) & 15 != 0
    {
        return;
    }
    // NInfer: CausalKvPartition::active with key_shift 8; the host grid already folds the target.
    let active = (input.past + input.rows).div_ceil(256).min(input.slots);
    let (thread, head, split) = math::coordinates();
    let (thread, head, split) = (thread as usize, head as usize, split as usize);
    if head >= 4 || split >= input.slots {
        return;
    }
    // SAFETY: Every CTA takes the same inactive or active branch uniformly.
    unsafe {
        if split >= active {
            write_neutral(input, head, split, thread);
        } else {
            tile::compute::<VECTOR, HOIST>(input, head, split, thread, active, shared_base());
        }
    }
}

/// Verify partial for rows 2..=5.
///
/// # Safety
/// Grid [4,slots,1], block [256,1,1], dynamic shared 78,592 bytes. Q is BF16 [rows,24,256].
/// K codes are Hadamard-rotated, V codes unrotated, both [capacity,4,256] with FP16 scales
/// [capacity,4]. Partial covers rows*24*slots*258 FP32 values; slots 1..=256 and equal to
/// min(ceil(capacity/256), target). Inputs are finite, aligned, disjoint from partial;
/// past+rows<=capacity<=262144. Apply `fp8_kv_verify_v2_merge` afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_verify_v2_kernel(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
    partial: *mut f32,
    rows: u32,
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    past: u32,
    capacity: u32,
    split_slots: u32,
    scale: f32,
) {
    crate::grid_dependency::wait();
    let input = Inputs {
        q,
        k,
        v,
        k_scale,
        v_scale,
        partial,
        rows: rows as usize,
        past: past as usize,
        capacity: capacity as usize,
        slots: split_slots as usize,
        scale,
    };
    // SAFETY: Caller upholds the allocation, launch, and finite-input contracts above.
    unsafe { dispatch::<false, false>(input, query_heads, kv_heads, width) };
    crate::grid_dependency::launch_dependents();
}

/// Device-position form of `fp8_kv_verify_v2_kernel`.
///
/// # Safety
/// Same contract with `past` read from `position` (one initialized aligned device u32 updated
/// earlier on the same stream); slots must cover every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_verify_v2_kernel_position(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
    partial: *mut f32,
    position: *const u32,
    rows: u32,
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    capacity: u32,
    split_slots: u32,
    scale: f32,
) {
    crate::grid_dependency::wait();
    // SAFETY: Position is a live initialized device scalar, stream-ordered before this launch.
    let past = unsafe { position.read_volatile() };
    let input = Inputs {
        q,
        k,
        v,
        k_scale,
        v_scale,
        partial,
        rows: rows as usize,
        past: past as usize,
        capacity: capacity as usize,
        slots: split_slots as usize,
        scale,
    };
    // SAFETY: Caller upholds the same data/launch contract as the by-value variant.
    unsafe { dispatch::<false, false>(input, query_heads, kv_heads, width) };
    crate::grid_dependency::launch_dependents();
}
