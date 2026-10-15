//! Private default-unselected BF16 verify v2 query-cache candidate.
//! Grid [4,slots,1], block [192,1,1], static shared 0, dynamic shared 73728 bytes.
//! K0/K1/V retain offsets 0/16384/32768; Q [8,6,256] begins at 49152.
use super::{
    attention_prompt_ops as ops, attention_split::MAX_SLOTS, attention_split_math as math,
};
#[path = "attention_verify_qcache/execution.rs"]
mod execution;
#[path = "attention_verify_qcache/memory.rs"]
mod memory;
#[path = "attention_verify_qcache/state.rs"]
mod state;

const THREADS: usize = 192;
const KEYS: usize = 32;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
const ROW_BYTES: u32 = 512;
const TILE_BYTES: u32 = 16384;
const V_OFFSET: u32 = 32768;
const Q_OFFSET: u32 = 49152;
const LOG2_E: f32 = core::f32::consts::LOG2_E;

#[derive(Clone, Copy)]
struct Inputs {
    q: *const u16,
    k: *const u16,
    v: *const u16,
    partial: *mut f32,
    rows: usize,
    past: usize,
    capacity: usize,
    slots: usize,
    scale: f32,
}

/// Shared-Q verify partial with the exact existing BF16 v2 12-argument ABI.
///
/// # Safety
/// Q is finite BF16 [rows,24,256]; K/V are BF16 [capacity,4,256], finite and
/// initialized below past+rows. Their bases are 16-byte aligned. Rows=2..8,
/// Q24/KV4/D256, positive past, capacity<=262144, past+rows<=capacity,
/// finite positive scale. Initial host admission additionally requires past>=4096.
/// Slots<=512 and slots>=min(85,ceil((past+rows)/16)); initial trial uses 85,
/// capacity40960. Partial is aligned FP32 [rows,24,slots,258], disjoint from inputs.
/// Grid [4,slots,1], block [192,1,1], static shared 0, dynamic shared 73728
/// (the function's max-dynamic-shared attribute must be raised to 73728 first). Invalid device
/// admission returns without writes, so the host must reject before launching.
/// All allocations stay live and inputs immutable until stream completion.
/// Use unchanged attention_split_reduce_bf16 after this producer on the same stream.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_bf16_v2_qcache(
    q: *const u16,
    k: *const u16,
    v: *const u16,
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
    // SAFETY: Caller supplies the documented live, disjoint allocations and launch.
    unsafe {
        execution::dispatch(
            Inputs {
                q,
                k,
                v,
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

/// Device-position form with the exact existing BF16 v2 position 12-argument ABI.
///
/// # Safety
/// Same contract as attention_split_fine_bf16_v2_qcache. Position is one live,
/// initialized aligned device u32, updated before launch on the same stream and
/// immutable during launch. Every replay must meet interval/slots admission;
/// host long-regime selection must cover the entire replay range. Stable Q/K/V,
/// partial and position addresses remain live through graph and reducer completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_bf16_v2_qcache_position(
    q: *const u16,
    k: *const u16,
    v: *const u16,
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
    // SAFETY: Position is an initialized aligned stream-ordered live device scalar.
    let past = unsafe { position.read_volatile() };
    // SAFETY: Caller supplies the documented live, disjoint allocations and launch.
    unsafe {
        execution::dispatch(
            Inputs {
                q,
                k,
                v,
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
