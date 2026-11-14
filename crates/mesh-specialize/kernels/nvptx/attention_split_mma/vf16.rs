//! FP16-V forms of the grouped MMA verify partial (`MESH_SPECIALIZE_KV_V_FP16=on`).
//!
//! The BF16 entry feeds staged BF16 V straight into `mma.sync ... .bf16`. Here V is staged
//! from the FP16 cache and every thread rewrites the chunks it copied (after its own
//! `cp.async.wait_group`, before the barrier that publishes V) from FP16 to BF16:
//! `cvt.f32.f16` (exact) then `cvt.rn.bf16x2.f32`. When the stored FP16 word decodes to
//! the FP32 value of its BF16 source (the guarded append counts every element where it
//! does not), that value is a BF16 value, so the rewrite restores the source BF16 bits and
//! every MMA operand, and therefore every output bit, equals the BF16 entry's. Zero-filled
//! tail chunks stay zero.
use super::{CHUNKS, Inputs, THREADS, WIDTH, dispatch, ops, swizzled};
use core::arch::asm;

/// FP16x2 word to BF16x2 word, element order kept.
#[inline(always)]
fn to_bf16x2(word: u32) -> u32 {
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
    ops::pack_bf16x2(lo, hi)
}

/// Rewrite this thread's staged V chunks (the `stage_tile` mapping) from FP16 to BF16.
#[inline(always)]
pub(super) fn convert_own_chunks(vbuf: u32, thread: usize) {
    let mut chunk = thread;
    while chunk < CHUNKS {
        let address = swizzled(vbuf, (chunk / (WIDTH / 8)) as u32, (chunk % (WIDTH / 8)) as u32);
        let (a, b, c, d): (u32, u32, u32, u32);
        // SAFETY: This thread copied (or zero-filled) this aligned chunk and waited for it.
        unsafe {
            asm!("ld.shared.v4.b32 {{{a}, {b}, {c}, {d}}}, [{address}];",
                a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
                address = in(reg32) address, options(nostack));
            asm!("st.shared.v4.b32 [{address}], {{{a}, {b}, {c}, {d}}};",
                address = in(reg32) address, a = in(reg32) to_bf16x2(a), b = in(reg32) to_bf16x2(b),
                c = in(reg32) to_bf16x2(c), d = in(reg32) to_bf16x2(d), options(nostack));
        }
        chunk += THREADS;
    }
}

/// FP16-V form of `attention_split_fine_bf16_mma` (rows 2..=5 verify).
///
/// # Safety
/// As `attention_split_fine_bf16_mma`, except V is FP16 `[capacity,4,256]` written by
/// `attention_kv_append_v_fp16_guarded` for every position below `past + rows`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_vf16_mma(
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
    crate::grid_dependency::wait();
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
    crate::grid_dependency::launch_dependents();
}

/// Device-position form of `attention_split_fine_vf16_mma` (verify graph replay).
///
/// # Safety
/// As `attention_split_fine_bf16_mma_position`, with the FP16 V contract above.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_vf16_mma_position(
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
    crate::grid_dependency::wait();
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
    crate::grid_dependency::launch_dependents();
}
