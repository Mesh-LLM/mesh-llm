//! Register-only operations for the independently scheduled small prefill kernels.
use core::arch::asm;

// Expand `$body` once per literal with `$i` bound to that `usize`, so every array
// index is a compile-time constant and per-thread arrays stay in registers.
macro_rules! unroll {
    ($i:ident in [$($n:literal),* $(,)?] $body:block) => {{
        $( { let $i: usize = $n; $body } )*
    }};
}
pub(super) use unroll;

#[inline(always)]
pub(super) fn coordinates() -> (u32, u32) {
    let (block, thread): (u32, u32);
    // SAFETY: Register-only CTA coordinates.
    unsafe {
        asm!("mov.u32 {b}, %ctaid.x;", "mov.u32 {t}, %tid.x;", b = out(reg32) block, t = out(reg32) thread, options(nomem, nostack))
    };
    (block, thread)
}

#[inline(always)]
pub(super) fn add(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only explicitly rounded arithmetic.
    unsafe {
        asm!("add.rn.f32 {o}, {a}, {b};", o = out(reg32) out, a = in(reg32) a, b = in(reg32) b, options(nomem, nostack))
    };
    out
}

#[inline(always)]
pub(super) fn mul(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only explicitly rounded arithmetic.
    unsafe {
        asm!("mul.rn.f32 {o}, {a}, {b};", o = out(reg32) out, a = in(reg32) a, b = in(reg32) b, options(nomem, nostack))
    };
    out
}

#[inline(always)]
pub(super) fn div(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only explicitly rounded arithmetic.
    unsafe {
        asm!("div.rn.f32 {o}, {a}, {b};", o = out(reg32) out, a = in(reg32) a, b = in(reg32) b, options(nomem, nostack))
    };
    out
}

#[inline(always)]
pub(super) fn sqrt(a: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only square root.
    unsafe {
        asm!("sqrt.rn.f32 {o}, {a};", o = out(reg32) out, a = in(reg32) a, options(nomem, nostack))
    };
    out
}

#[inline(always)]
pub(super) fn rsqrt(a: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only approximate reciprocal square root, as in the control.
    unsafe {
        asm!("rsqrt.approx.f32 {o}, {a};", o = out(reg32) out, a = in(reg32) a, options(nomem, nostack))
    };
    out
}

#[inline(always)]
pub(super) fn shuffle(a: f32, offset: u32) -> f32 {
    let out: f32;
    // SAFETY: All 32 lanes of a live row participate with the full mask.
    unsafe {
        asm!("shfl.sync.bfly.b32 {o}, {a}, {s}, 31, -1;", o = out(reg32) out, a = in(reg32) a, s = in(reg32) offset, options(nomem, nostack))
    };
    out
}

#[inline(always)]
pub(super) fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
pub(super) fn rounded(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Reduce the same descending binary tree as the 256-thread control for D=128/256.
/// Pairs are contiguous BF16, but even/odd subtrees remain separate until the end.
#[inline(always)]
pub(super) fn square_sum(values: &[u32; 4], width: u32) -> f32 {
    let square = |p: u32, hi: bool| {
        let x = bf16(if hi { (p >> 16) as u16 } else { p as u16 });
        mul(x, x)
    };
    let mut even = square(values[0], false);
    let mut odd = square(values[0], true);
    if width == 256 {
        even = add(even, square(values[2], false));
        odd = add(odd, square(values[2], true));
        even = add(
            even,
            add(square(values[1], false), square(values[3], false)),
        );
        odd = add(odd, add(square(values[1], true), square(values[3], true)));
    } else {
        even = add(even, square(values[1], false));
        odd = add(odd, square(values[1], true));
    }
    let mut offset = 16;
    while offset > 0 {
        even = add(even, shuffle(even, offset));
        odd = add(odd, shuffle(odd, offset));
        offset /= 2;
    }
    let sum = add(even, odd);
    let result: f32;
    // SAFETY: Broadcast lane zero's original descending-tree order to the whole warp.
    unsafe {
        asm!("shfl.sync.idx.b32 {o}, {v}, 0, 31, -1;", o = out(reg32) result, v = in(reg32) sum, options(nomem, nostack))
    };
    result
}

#[inline(always)]
pub(super) unsafe fn load_pairs(
    input: *const u16,
    start: usize,
    lane: u32,
    width: u32,
) -> [u32; 4] {
    let mut values = [0; 4];
    unroll!(i in [0, 1, 2, 3] {
        if (i as u32) < width / 64 {
            // SAFETY: Caller provides a 4-byte aligned 128/256-wide head and lane 0..32.
            values[i] = unsafe {
                *input
                    .add(start)
                    .cast::<u32>()
                    .add(lane as usize + i * 32)
            };
        }
    });
    values
}
