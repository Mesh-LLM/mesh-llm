//! FP16-V forms of the lane-parallel-key split partial (`MESH_SPECIALIZE_KV_V_FP16=on`).
//!
//! Identical to `attention_split_fine_bf16_v2[_position]` except the PV loop reads V words
//! as binary16 through `cvt.f32.f16` instead of as BF16 through a 16-bit shift. Every K, Q,
//! score, softmax and FMA operation is the same instruction on the same operands whenever
//! each stored FP16 V word decodes to the FP32 value of its BF16 source; the guarded append
//! (`attention_kv_append_v_fp16_guarded`) counts every element for which that fails.
use super::{Inputs, dispatch};
use core::arch::asm;

/// Exact FP32 values of two packed binary16 halves (`lo` in bits 0..16).
#[inline(always)]
fn halves(word: u32) -> [f32; 2] {
    let (lo, hi): (f32, f32);
    // SAFETY: Register-only conversions; every binary16 value is exact in FP32.
    unsafe {
        asm!("{{ .reg .b16 l, h;",
            "mov.b32 {{l, h}}, {word};",
            "cvt.f32.f16 {lo}, l;",
            "cvt.f32.f16 {hi}, h; }}",
            word = in(reg32) word, lo = out(reg32) lo, hi = out(reg32) hi,
            options(pure, nomem, nostack));
    }
    [lo, hi]
}

/// The FP16 counterpart of the BF16 `unpack`: same element order.
#[inline(always)]
pub(super) fn unpack(w: [u32; 4]) -> [f32; 8] {
    let [a, b] = halves(w[0]);
    let [c, d] = halves(w[1]);
    let [e, f] = halves(w[2]);
    let [g, h] = halves(w[3]);
    [a, b, c, d, e, f, g, h]
}

/// FP16-V form of `attention_split_fine_bf16_v2` (M=1 decode and 2..=8-row verify).
///
/// # Safety
/// As `attention_split_fine_bf16_v2`, except V is FP16 `[capacity,4,256]` written by
/// `attention_kv_append_v_fp16_guarded` for every position below `past + rows`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_vf16_v2(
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
    // SAFETY: Caller upholds the allocation, launch, and finite-input contracts above.
    unsafe {
        dispatch::<true>(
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

/// Device-position form of `attention_split_fine_vf16_v2` (graph decode and verify).
///
/// # Safety
/// As `attention_split_fine_bf16_v2_position`, with the FP16 V contract above.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_vf16_v2_position(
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
    // SAFETY: Position is a live initialized device scalar, stream-ordered before this launch.
    let past = unsafe { position.read_volatile() };
    // SAFETY: Caller upholds the same data/launch contract as the by-value variant.
    unsafe {
        dispatch::<true>(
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
