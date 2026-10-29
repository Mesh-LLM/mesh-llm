// SPDX-License-Identifier: Apache-2.0
//! CHANGED small verify convolution: FP32 projected window, BF16 persistence only.
//! Arithmetic contract inspected at NInfer 2c94555b, input_conv/kernels/conv.cuh
//! and linear_attention/kernels/causal_conv.cuh. Independent Rust implementation.
use super::gdn_recurrent_ninfer::{decode_bf16, encode_bf16_rne};
use core::arch::asm;

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar rounded arithmetic, no memory effects.
    unsafe {
        asm!("fma.rn.f32 {r}, {a}, {b}, {c};", r = out(reg32) result,
            a = in(reg32) a, b = in(reg32) b, c = in(reg32) c,
            options(nomem, nostack));
    }
    result
}

/// FP32 raw projection input; tap-major BF16 weights; time-major BF16 history.
/// Optional FP32 diagnostics are used only by the independent operator check.
///
/// # Safety
/// Launch channels/64 CTAs of 64 threads, rows 2..=3, channels nonzero and divisible
/// by 64. Input/output/record cover rows*channels elements; weights cover 4*channels;
/// history/pre_history cover 3*channels. All pointers have their element alignment,
/// all writable regions are mutually disjoint and disjoint from input/weight.
/// Diagnostics are null or cover rows*channels FP32. All regions remain live until
/// stream completion. Inputs are finite. Only this thread accesses its history channel.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_verify_conv_fp32_window(
    input: *const f32,
    weight: *const u16,
    history: *mut u16,
    pre_history: *mut u16,
    qkv_record: *mut u16,
    output: *mut u16,
    convolution: *mut f32,
    activated: *mut f32,
    rows: u32,
    channels: u32,
) {
    let (block, thread): (u32, u32);
    // SAFETY: Reads hardware coordinates without memory effects.
    unsafe {
        asm!("mov.u32 {b}, %ctaid.x;", "mov.u32 {t}, %tid.x;",
            b = out(reg32) block, t = out(reg32) thread, options(nomem, nostack));
    }
    let (rows, channels) = (rows as usize, channels as usize);
    let channel = block as usize * 64 + thread as usize;
    if !(2..=3).contains(&rows) || channels % 64 != 0 || channel >= channels {
        return;
    }
    // SAFETY: All six history accesses and four weights lie in the validated extents.
    let (mut s0, mut s1, mut s2, taps) = unsafe {
        let h0 = *history.add(channel);
        let h1 = *history.add(channels + channel);
        let h2 = *history.add(2 * channels + channel);
        pre_history.add(channel).write(h0);
        pre_history.add(channels + channel).write(h1);
        pre_history.add(2 * channels + channel).write(h2);
        (
            decode_bf16(h0),
            decode_bf16(h1),
            decode_bf16(h2),
            [
                decode_bf16(*weight.add(channel)),
                decode_bf16(*weight.add(channels + channel)),
                decode_bf16(*weight.add(2 * channels + channel)),
                decode_bf16(*weight.add(3 * channels + channel)),
            ],
        )
    };
    let mut row = 0;
    while row < rows {
        let at = row * channels + channel;
        // SAFETY: This row/channel is within the input extent.
        let projected = unsafe { *input.add(at) };
        let sum = fma(
            projected,
            taps[3],
            fma(s2, taps[2], fma(s1, taps[1], fma(s0, taps[0], 0.0))),
        );
        let value = super::silu::silu_ninfer(sum);
        // SAFETY: This thread owns each output element; optional diagnostics were validated.
        unsafe {
            output.add(at).write(encode_bf16_rne(value));
            qkv_record.add(at).write(encode_bf16_rne(projected));
            if !convolution.is_null() {
                convolution.add(at).write(sum);
            }
            if !activated.is_null() {
                activated.add(at).write(value);
            }
        }
        s0 = s1;
        s1 = s2;
        s2 = projected;
        row += 1;
    }
    // SAFETY: History reads finished before stores, and channels have separate owners.
    unsafe {
        history.add(channel).write(encode_bf16_rne(s0));
        history.add(channels + channel).write(encode_bf16_rne(s1));
        history
            .add(2 * channels + channel)
            .write(encode_bf16_rne(s2));
    }
}
