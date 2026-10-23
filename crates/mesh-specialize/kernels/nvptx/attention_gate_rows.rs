use super::prefill_small_ops::{add, bf16, coordinates, div, mul, rounded, unroll};
use core::arch::asm;

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let arg = if x >= 0.0 {
        f32::from_bits(x.to_bits() ^ 0x8000_0000)
    } else {
        x
    };
    let exponent = mul(arg, core::f32::consts::LOG2_E);
    let exp: f32;
    // SAFETY: Same register exponential as attention_gate_bf16.
    unsafe {
        asm!("ex2.approx.f32 {o}, {x};", o = out(reg32) exp, x = in(reg32) exponent, options(nomem, nostack))
    };
    let denominator = add(1.0, exp);
    if x >= 0.0 {
        div(1.0, denominator)
    } else {
        div(exp, denominator)
    }
}

#[inline(always)]
unsafe fn load8(input: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller supplies a 16-byte-aligned eight-BF16 pack.
    unsafe {
        asm!("ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];", a=out(reg32) a,b=out(reg32) b,c=out(reg32) c,d=out(reg32) d,p=in(reg64) input,options(nostack))
    };
    [a, b, c, d]
}

/// Eight contiguous channels per lane, including all control diagnostics.
/// # Safety
/// Same buffers as attention_gate_bf16; count divisible by eight, inputs 16-byte aligned.
/// Launch ceil(count/2048) CTAs of 256 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_gate_bf16_rows(
    attention: *const u16,
    gate: *const u16,
    output: *mut u16,
    sigmoid_f32: *mut f32,
    sigmoid_bf16: *mut u16,
    product_f32: *mut f32,
    count: u32,
) {
    let (block, thread) = coordinates();
    let start = (block * 256 + thread) * 8;
    if start >= count {
        return;
    }
    // SAFETY: The live pack is aligned and completely inside both inputs.
    let (a, g) = unsafe {
        (
            load8(attention.add(start as usize)),
            load8(gate.add(start as usize)),
        )
    };
    // Constant pack indices keep `a` and `g` in registers rather than local memory.
    unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7] {
        let shift = (i & 1) * 16;
        let x = bf16((a[i / 2] >> shift) as u16);
        let s = sigmoid(bf16((g[i / 2] >> shift) as u16));
        let bits = rounded(s);
        let product = mul(bf16(bits), x);
        let index = start as usize + i;
        // SAFETY: Unique pack/channel indices own all four disjoint outputs.
        unsafe {
            output.add(index).write(rounded(product));
            sigmoid_bf16.add(index).write(bits);
            sigmoid_f32.add(index).write(s);
            product_f32.add(index).write(product);
        }
    });
}
