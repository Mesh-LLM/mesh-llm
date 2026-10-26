// SPDX-License-Identifier: Apache-2.0
//! Inactive ordinary-M1 convolution epilogue, lifted over at most five rows.
use super::fp8_a16_decode::{bf16_rn, fma_rn};

#[inline(always)]
fn decode(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// One thread owns a channel for the entire tiny temporal epilogue.
///
/// # Safety
/// Launch [ceil(channels/64),1,1] blocks of [64,1,1], rows 1..=5,
/// channels 1..=32768. Pointers, in order, cover rows*channels FP32 raw
/// projections, 4*channels BF16 taps, 3*channels mutable BF16 history,
/// 3*channels BF16 prehistory, rows*channels BF16 records and BF16 output.
/// The final two pointers are null or rows*channels FP32 diagnostics.
/// Every region is aligned, mutually disjoint, and live until stream completion.
/// Inputs and accumulations must be finite, including BF16 persistence.
/// No other launch may read/write history concurrently. Input is immutable.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_canonical_conv(
    input: *const f32,
    weight: *const u16,
    history: *mut u16,
    prehistory: *mut u16,
    record: *mut u16,
    output: *mut u16,
    convolution: *mut f32,
    activated: *mut f32,
    rows: u32,
    channels: u32,
) {
    let (block, thread): (u32, u32);
    // SAFETY: Register-only hardware coordinates, no memory effects.
    unsafe {
        core::arch::asm!("mov.u32 {b}, %ctaid.x;", "mov.u32 {t}, %tid.x;",
            b = out(reg32) block, t = out(reg32) thread, options(nomem, nostack));
    }
    let (rows, channels) = (rows as usize, channels as usize);
    let channel = block as usize * 64 + thread as usize;
    if !(1..=5).contains(&rows) || channel >= channels || channels > 32768 {
        return;
    }
    // SAFETY: Caller supplies three history rows and four tap rows; channel is in range.
    let (mut state, taps) = unsafe {
        let state = [
            history.add(channel).read(),
            history.add(channels + channel).read(),
            history.add(2 * channels + channel).read(),
        ];
        for (tap, bits) in state.iter().enumerate() {
            prehistory.add(tap * channels + channel).write(*bits);
        }
        (
            state,
            [
                decode(weight.add(channel).read()),
                decode(weight.add(channels + channel).read()),
                decode(weight.add(2 * channels + channel).read()),
                decode(weight.add(3 * channels + channel).read()),
            ],
        )
    };
    for row in 0..rows {
        let at = row * channels + channel;
        // SAFETY: Valid row/channel, owned by this thread; caller guarantees disjointness.
        unsafe {
            let projected = input.add(at).read();
            let mut sum = fma_rn(taps[0], decode(state[0]), 0.0);
            sum = fma_rn(taps[1], decode(state[1]), sum);
            sum = fma_rn(taps[2], decode(state[2]), sum);
            sum = fma_rn(taps[3], projected, sum);
            let value = super::silu::silu_ninfer(sum);
            let rounded = bf16_rn(projected);
            record.add(at).write(rounded);
            output.add(at).write(bf16_rn(value));
            if !convolution.is_null() {
                convolution.add(at).write(sum);
            }
            if !activated.is_null() {
                activated.add(at).write(value);
            }
            state = [state[1], state[2], rounded];
        }
    }
    // SAFETY: Only this thread reads or writes this channel, including all history rows.
    unsafe {
        for (tap, bits) in state.iter().enumerate() {
            history.add(tap * channels + channel).write(*bits);
        }
    }
}
