//! Hadamard query FP8 QK and FP16 PV grouped attention partials.
use super::{
    attention_prompt_ops as ops, attention_prompt_pipelined::unroll, attention_split::MAX_SLOTS,
    attention_split_math as math, fp8_a8_prefill::instructions::mma_mxf8, kv_fp8 as codec,
    kv_fp8_hadamard as rotation,
};
use core::arch::{asm, global_asm};

const THREADS: usize = 256;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
const GROUP: usize = 6;
const MAX_ROWS: usize = 5;
/// Bytes of one unpadded 256-element BF16 row.
const ROW_BYTES: u32 = 512;

// One extern shared declaration for all four entries. Host launch sizes are width-specific.
global_asm!(".extern .shared .align 16 .b8 kv_fp8_grouped_tiles[];");

mod decode {
    const ROW_TILES: usize = 1;
    const KEYS: usize = 32;
    const CHANNEL_TILES: usize = 4;
    include!("kv_fp8_grouped_mma/tile.rs");
    include!("kv_fp8_grouped_mma/warp.rs");
}
mod verify {
    const ROW_TILES: usize = 2;
    const KEYS: usize = 64;
    const CHANNEL_TILES: usize = 8;
    include!("kv_fp8_grouped_mma/tile.rs");
}
const LOG2_E: f32 = core::f32::consts::LOG2_E;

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
        asm!("mov.u32 {base}, kv_fp8_grouped_tiles;", base=out(reg32)base, options(nostack));
    }
    base
}

/// Neutral records for splits past the last active tile.
#[inline(always)]
unsafe fn clear_inactive(input: Inputs, head: usize, split: usize, thread: usize) {
    let mut index = thread;
    while index < input.rows * GROUP * STRIDE {
        let row = index / (GROUP * STRIDE);
        let qhead = head * GROUP + (index / STRIDE) % GROUP;
        let item = index % STRIDE;
        let output = ((row * 24 + qhead) * input.slots + split) * STRIDE + item;
        let value = if item == 0 { f32::NEG_INFINITY } else { 0.0 };
        // SAFETY: Every thread owns distinct workspace elements in this inactive split.
        unsafe {
            input.partial.add(output).write(value);
        }
        index += THREADS;
    }
}

#[inline(always)]
unsafe fn dispatch<const DECODE: bool, const WARP: bool>(
    input: Inputs,
    qheads: u32,
    kvheads: u32,
    width: u32,
) {
    if DECODE != (input.rows == 1)
        || !(1..=MAX_ROWS).contains(&input.rows)
        || qheads != 24
        || kvheads != 4
        || width != 256
        || input.capacity == 0
        || input.capacity > 262144
        || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0
        || input.slots > MAX_SLOTS
        || !(input.scale > 0.0 && input.scale <= f32::MAX)
        || (input.q as usize | input.k as usize | input.v as usize) & 15 != 0
    {
        return;
    }
    let key_shift = if input.rows == 1 { 7 } else { 8 };
    let active = (input.past + input.rows)
        .div_ceil(1 << key_shift)
        .min(85)
        .min(input.slots);
    let (thread, head, split) = super::attention_split_math::coordinates();
    let (thread, head, split) = (thread as usize, head as usize, split as usize);
    if head >= 4 || split >= input.slots {
        return;
    }
    let base = shared_base();
    // SAFETY: Every CTA takes the same inactive or active branch uniformly.
    unsafe {
        if split >= active {
            clear_inactive(input, head, split, thread);
            return;
        }
        if WARP {
            decode::compute_warp(input, head, split, thread, active, base);
        } else if DECODE {
            decode::compute(input, head, split, thread, active, base);
        } else {
            verify::compute(input, head, split, thread, active, base);
        }
    }
}

/// Grouped tensor-core verify partial: FP32 (maximum, sum, unnormalized accumulator[256])
/// per split, same record layout as `attention_split_fine_bf16_v2`.
///
/// # Safety
/// Grid [4,slots,1], block [256,1,1], dynamic shared 83,712 bytes. Q is BF16 [rows,24,256],
/// rows 2..=5. K codes are Hadamard-rotated, V codes unrotated, both [capacity,4,256]
/// with FP16 scales [capacity,4]. Partial covers rows*24*slots*258 FP32 values.
/// Inputs are finite, aligned and disjoint from partial; past+rows<=capacity<=262144.
/// Inactive slots write neutral records. Apply attention_split_reduce_bf16 afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_kernel(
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
    // SAFETY: Caller upholds the allocation, launch, and finite-input contracts above.
    unsafe {
        dispatch::<false, false>(
            Inputs {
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
            },
            query_heads,
            kv_heads,
            width,
        );
    }
}

/// Device-position form of fp8_kv_grouped_mma_kernel.
///
/// # Safety
/// Same contract as fp8_kv_grouped_mma_kernel with `past` read from `position`
/// (one initialized aligned device u32 updated earlier on the same stream), and the
/// argument order of attention_split_fine_fp8_position. Slots must cover every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_kernel_position(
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
    // SAFETY: Position is a live initialized device scalar, stream-ordered before this launch.
    let past = unsafe { position.read_volatile() };
    // SAFETY: Caller upholds the same data/launch contract as the by-value variant.
    unsafe {
        dispatch::<false, false>(
            Inputs {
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
            },
            query_heads,
            kv_heads,
            width,
        );
    }
}

/// Grouped tensor-core verify partial: FP32 (maximum, sum, unnormalized accumulator[256])
/// per split, same record layout as `attention_split_fine_bf16_v2`.
///
/// # Safety
/// Grid [4,slots,1], block [256,1,1], dynamic shared 40,320 bytes. Q is BF16 [rows,24,256],
/// rows == 1. K codes are Hadamard-rotated, V codes unrotated, both [capacity,4,256]
/// with FP16 scales [capacity,4]. Partial covers rows*24*slots*258 FP32 values.
/// Inputs are finite, aligned and disjoint from partial; past+rows<=capacity<=262144.
/// Inactive slots write neutral records. Apply attention_split_reduce_bf16 afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_decode(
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
    // SAFETY: Caller upholds the allocation, launch, and finite-input contracts above.
    unsafe {
        dispatch::<true, false>(
            Inputs {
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
            },
            query_heads,
            kv_heads,
            width,
        );
    }
}

/// Device-position form of fp8_kv_grouped_mma_decode.
///
/// # Safety
/// Same contract as fp8_kv_grouped_mma_decode with `past` read from `position`
/// (one initialized aligned device u32 updated earlier on the same stream), and the
/// argument order of attention_split_fine_fp8_position. Slots must cover every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_decode_position(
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
    // SAFETY: Caller upholds the same data/launch contract as the by-value variant.
    unsafe {
        dispatch::<true, false>(
            Inputs {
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
            },
            query_heads,
            kv_heads,
            width,
        );
    }
    crate::grid_dependency::launch_dependents();
}

/// Warp-query form of fp8_kv_grouped_mma_decode (`MESH_SPECIALIZE_MTP_FP8_WARP_QUERY`): one
/// warp per packed query row and a rolled QK k-loop; bit-identical partial records.
///
/// # Safety
/// Same contract as fp8_kv_grouped_mma_decode: grid [4,slots,1], block [256,1,1], dynamic
/// shared 40,320 bytes, rows == 1.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_decode_warp(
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
    // SAFETY: Caller upholds the allocation, launch, and finite-input contracts above.
    unsafe {
        dispatch::<true, true>(
            Inputs {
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
            },
            query_heads,
            kv_heads,
            width,
        );
    }
}

/// Device-position form of fp8_kv_grouped_mma_decode_warp.
///
/// # Safety
/// Same contract as fp8_kv_grouped_mma_decode_position.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_decode_warp_position(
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
    // SAFETY: Caller upholds the same data/launch contract as the by-value variant.
    unsafe {
        dispatch::<true, true>(
            Inputs {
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
            },
            query_heads,
            kv_heads,
            width,
        );
    }
    crate::grid_dependency::launch_dependents();
}

/// Lift independent queries without changing the ordinary decode partition or body.
#[inline(always)]
unsafe fn canonical_dispatch(mut input: Inputs, qheads: u32, kvheads: u32, width: u32) {
    let token = super::attention_prompt_fp8_mma_ops::split_id() as usize;
    if !(1..=MAX_ROWS).contains(&input.rows)
        || token >= input.rows
        || input.capacity > 262144
        || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0
        || input.slots > MAX_SLOTS
    {
        return;
    }
    // SAFETY: The caller supplies all rows; token selects disjoint Q and partial rows.
    // Cache planes retain their original absolute bases. The ordinary body alone
    // determines visible length, tile boundaries, arithmetic, and neutral records.
    unsafe {
        input.q = input.q.add(token * 24 * WIDTH);
        input.partial = input.partial.add(token * 24 * input.slots * STRIDE);
        input.past += token;
        input.rows = 1;
        dispatch::<true, false>(input, qheads, kvheads, width);
    }
}

/// Inactive canonical T=1..5 lift of ordinary grouped decode.
///
/// # Safety
/// Same storage/finite-input contract as fp8_kv_grouped_mma_decode, except Q and
/// partial contain `rows` rows. Grid [4,slots,rows], block [256,1,1], dynamic
/// shared 40,320 bytes. All cache rows through past+rows must already be published.
/// Future rows are hidden by each token's own past+token+1 causal bound.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_canonical(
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
    // SAFETY: Caller upholds the allocation and launch contract above.
    unsafe {
        canonical_dispatch(
            Inputs {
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
            },
            query_heads,
            kv_heads,
            width,
        );
    }
}

/// Device-position variant for future graph routing; no production selector.
///
/// # Safety
/// Same contract as fp8_kv_grouped_mma_canonical. Position points to one aligned,
/// initialized device u32, published earlier on the launch stream. The fixed
/// workspace slot stride must cover every replay and past+rows<=capacity.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_canonical_position(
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
    // SAFETY: Position is a live stream-ordered device scalar.
    let past = unsafe { position.read_volatile() };
    // SAFETY: Caller upholds the allocation and launch contract above.
    unsafe {
        canonical_dispatch(
            Inputs {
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
            },
            query_heads,
            kv_heads,
            width,
        );
    }
}
