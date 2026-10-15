use core::arch::asm;

use super::fp8_a16_decode::{bf16_rn, chain_total, load_scale, warp_reduce_sum, warp_rows_at};

#[path = "fp8_pair_loads_first/mainloop.rs"]
mod mainloop;

/// Private loads-first candidate with the baseline pair ABI and arithmetic.
///
/// Only the mainloop load schedule changes: four phases load before their math,
/// followed by two- and one-phase remainders. No reduction interleave, eager scale
/// loads, SiLU change, or aggregate CODEGEN selection is introduced.
///
/// # Safety
/// Launch grid `[ceil(n0/16) + ceil(n1/16), 1, 1]`, block `[256, 1, 1]` on SM89+.
/// Both N values and K are nonzero; K is a multiple of 256. Input covers K finite
/// BF16 values, is 16-byte aligned, and stays immutable until completion. Each
/// weight covers N*K immutable finite E4M3FN bytes and is 8-byte aligned. Each
/// scale covers N immutable finite BF16 values. Each output covers N writable
/// BF16 values. Each unrounded pointer is null or covers N writable FP32 values.
/// All non-null spans are pairwise disjoint, aligned for their element types,
/// addressable without offset overflow, and live until kernel completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_decode_pair_loads_first(
    input: *const u16,
    weight0: *const u8,
    scale0: *const u16,
    out0: *mut u16,
    unrounded0: *mut f32,
    n0: u32,
    weight1: *const u8,
    scale1: *const u16,
    out1: *mut u16,
    unrounded1: *mut f32,
    n1: u32,
    k: u32,
) {
    let block: u32;
    // SAFETY: Register-only CTA identifier read.
    unsafe {
        asm!("mov.u32 {block}, %ctaid.x;", block = out(reg32) block,
            options(pure, nomem, nostack));
    }
    let split = n0.div_ceil(16);
    let (weight, scale, out, unrounded, n, local) = if block < split {
        (weight0, scale0, out0, unrounded0, n0, block)
    } else {
        (weight1, scale1, out1, unrounded1, n1, block - split)
    };
    let Some(warp) = warp_rows_at(n, local) else {
        return;
    };
    // SAFETY: The selected matrix satisfies the immutable input and weight contract.
    let acc = unsafe { mainloop::run(input, weight, &warp, k) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane zero exclusively owns this in-range row; scale is readable.
            let row_scale = unsafe { load_scale(scale.add(row)) };
            let scaled: f32;
            // SAFETY: Register-only RN multiplication, matching the baseline epilogue.
            unsafe {
                asm!("mul.rn.f32 {scaled}, {total}, {scale};",
                    scaled = out(reg32) scaled, total = in(reg32) total,
                    scale = in(reg32) row_scale, options(pure, nomem, nostack));
            }
            if !unrounded.is_null() {
                // SAFETY: A non-null raw output covers N FP32 values, owned by lane zero.
                unsafe { unrounded.add(row).write(scaled) };
            }
            // SAFETY: Output covers N BF16 values; this warp exclusively owns this row.
            unsafe { out.add(row).write(bf16_rn(scaled)) };
        }
    }
}
