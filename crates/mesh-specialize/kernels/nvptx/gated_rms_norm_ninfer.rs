// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' RMSNorm implementation at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/kernel/rmsnorm.cuh (`rmsnorm_d128_bf16x2_kernel`, gated epilogue).
// Modification notice: Rust NVPTX port for this crate's prefill gated norm; one warp
// owns one 128-wide BF16 row, reduces with `shfl.sync.bfly`, and writes only the BF16
// output. SiLU is FP32 `x / (1 + exp(-x))` with `ex2.approx.f32` for the exponential.

use core::arch::asm;

const WIDTH_PAIRS: usize = 64;
const WARPS_PER_BLOCK: u32 = 4;

#[inline(always)]
fn coordinates() -> (u32, u32) {
    let block: u32;
    let thread: u32;
    // SAFETY: Reads the calling thread's block and thread coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {thread}, %tid.x;",
            block = out(reg32) block,
            thread = out(reg32) thread,
            options(nomem, nostack),
        )
    };
    (block, thread)
}

#[inline(always)]
fn warp_sum(mut value: f32) -> f32 {
    let mut offset = 16_u32;
    while offset > 0 {
        let other: f32;
        // SAFETY: Every lane of the warp reaches this shuffle with the full mask.
        unsafe {
            asm!(
                "shfl.sync.bfly.b32 {other}, {value}, {offset}, 31, -1;",
                other = out(reg32) other,
                value = in(reg32) value,
                offset = in(reg32) offset,
                options(nomem, nostack),
            )
        };
        value += other;
        offset /= 2;
    }
    value
}

#[inline(always)]
fn rsqrt(value: f32) -> f32 {
    let result: f32;
    // SAFETY: Pure register arithmetic.
    unsafe {
        asm!(
            "rsqrt.approx.f32 {result}, {value};",
            result = out(reg32) result,
            value = in(reg32) value,
            options(pure, nomem, nostack),
        )
    };
    result
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    let result: f32;
    // SAFETY: Pure register arithmetic; -log2(e) is 0fBFB8AA3B.
    unsafe {
        asm!(
            "{{",
            ".reg .f32 t;",
            "mul.rn.f32 t, {x}, 0fBFB8AA3B;",
            "ex2.approx.f32 t, t;",
            "add.rn.f32 t, t, 0f3F800000;",
            "div.rn.f32 {result}, {x}, t;",
            "}}",
            result = out(reg32) result,
            x = in(reg32) x,
            options(pure, nomem, nostack),
        )
    };
    result
}

#[inline(always)]
fn low(pair: u32) -> f32 {
    f32::from_bits(pair << 16)
}

#[inline(always)]
fn high(pair: u32) -> f32 {
    f32::from_bits(pair & 0xffff_0000)
}

#[inline(always)]
fn encode_bf16_rne(value: f32) -> u32 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
}

#[inline(always)]
fn epilogue(x: f32, inverse: f32, weight: f32, gate: f32) -> f32 {
    x * inverse * weight * silu(gate)
}

/// NInfer-shaped gated RMSNorm for 128-wide prefill rows.
///
/// `output[row] = bf16(x * rsqrt(mean(x^2) + epsilon) * weight * silu(z))` with all
/// intermediate arithmetic in FP32 and one BF16 rounding.
///
/// # Safety
/// Launch `grid = [ceil(groups / 4), 1, 1]` and `block = [128, 1, 1]`. `x`, `z` and
/// `output` cover `groups * 128` BF16 values and are 4-byte aligned; `weight` covers 128
/// BF16 values. `output` must not alias the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_gated_rms_norm_ninfer(
    x: *const u32,
    z: *const u32,
    weight: *const u32,
    output: *mut u32,
    groups: u32,
    epsilon: f32,
) {
    crate::grid_dependency::wait();
    let (block, thread) = coordinates();
    let lane = (thread & 31) as usize;
    let row = block * WARPS_PER_BLOCK + thread / 32;
    if row >= groups {
        return;
    }
    let base = row as usize * WIDTH_PAIRS;
    let (first, second) = (base + lane, base + lane + 32);
    // SAFETY: The launch contract covers this row's two pairs per lane.
    let (x0, x1) = unsafe { (*x.add(first), *x.add(second)) };
    let (a, b, c, d) = (low(x0), high(x0), low(x1), high(x1));
    let sum = warp_sum(a * a + b * b + c * c + d * d);
    let inverse = rsqrt(sum * (1.0 / 128.0) + epsilon);
    // SAFETY: The launch contract covers gamma and this row's gate pairs.
    let (w0, w1, z0, z1) = unsafe {
        (
            *weight.add(lane),
            *weight.add(lane + 32),
            *z.add(first),
            *z.add(second),
        )
    };
    let pack = |lo: f32, hi: f32| encode_bf16_rne(lo) | (encode_bf16_rne(hi) << 16);
    // SAFETY: Each lane writes its own two pairs of this row.
    unsafe {
        output.add(first).write(pack(
            epilogue(a, inverse, low(w0), low(z0)),
            epilogue(b, inverse, high(w0), high(z0)),
        ));
        output.add(second).write(pack(
            epilogue(c, inverse, low(w1), low(z1)),
            epilogue(d, inverse, high(w1), high(z1)),
        ));
    }
    crate::grid_dependency::launch_dependents();
}
