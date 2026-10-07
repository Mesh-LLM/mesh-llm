// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' causal convolution prefill kernels at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/kernel/causal_conv1d.cuh (causal_conv1d_prefill_pairs_kernel and
// causal_conv1d_prefill_state_kernel).
// Modification notice: Rust NVPTX port; reads this crate's channel-major `[channels, 4]`
// BF16 weights and `[3, channels]` history; folds the state update into the last row's
// threads instead of a second launch; computes SiLU as x / (1 + exp(-x)) with
// `ex2.approx.f32` for the exponential.

use core::arch::asm;

const BLOCK_THREADS: u32 = 256;

#[inline(always)]
fn coordinates() -> (u32, u32) {
    let block: u32;
    let thread: u32;
    // SAFETY: Reads the calling thread's 1D block and thread coordinates without memory effects.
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
fn fma_rn(left: f32, right: f32, addend: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 arithmetic with no memory or stack effects.
    unsafe {
        asm!(
            "fma.rn.f32 {result}, {left}, {right}, {addend};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            addend = in(reg32) addend,
            options(nomem, nostack),
        )
    };
    result
}

/// NInfer `silu`: x / (1 + exp(-x)), with exp(-x) = 2^(-x * log2(e)).
#[inline(always)]
fn silu(x: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 arithmetic with no memory or stack effects.
    unsafe {
        asm!(
            "mul.rn.f32 {t}, {x}, 0fBFB8AA3B;",
            "ex2.approx.f32 {t}, {t};",
            "add.rn.f32 {t}, {t}, 0f3F800000;",
            "div.rn.f32 {result}, {x}, {t};",
            t = out(reg32) _,
            x = in(reg32) x,
            result = out(reg32) result,
            options(nomem, nostack),
        )
    };
    result
}

#[inline(always)]
fn low(bits: u32) -> f32 {
    f32::from_bits(bits << 16)
}

#[inline(always)]
fn high(bits: u32) -> f32 {
    f32::from_bits(bits & 0xffff_0000)
}

#[inline(always)]
fn encode_bf16_rne(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
        return 0x7fc0;
    }
    (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
}

/// Load the BF16 channel pair at virtual time `time` of history (0..3) then input.
///
/// # Safety
/// `time < rows + 3`, `pair < channels / 2`, and both buffers cover their extents.
#[inline(always)]
unsafe fn load_pair(
    input: *const u32,
    history: *const u32,
    time: usize,
    pair: usize,
    pairs: usize,
) -> u32 {
    if time < 3 {
        // SAFETY: Three history rows of `pairs` u32 words each.
        unsafe { *history.add(time * pairs + pair) }
    } else {
        // SAFETY: Input row `time - 3` is below `rows`.
        unsafe { *input.add((time - 3) * pairs + pair) }
    }
}

/// Prefill causal four-tap convolution with SiLU over channel pairs.
///
/// `input`/`output` are time-major `[rows, channels]` BF16, `weight` is `[channels, 4]`
/// BF16 and `history`/`next_history` are `[3, channels]` BF16, oldest first. Each thread
/// owns one channel pair of one row, accumulates the four taps with FP32 FMA in
/// ascending tap order, applies SiLU in FP32 and rounds once to BF16. The last row's
/// threads write the shifted history.
///
/// # Safety
/// Launch `ceil(channels / 2 / 256) * rows` blocks of `[256, 1, 1]` threads. `channels`
/// must be even and nonzero, `rows` nonzero. Pointers must be 4-byte aligned, cover
/// their extents, and `next_history` and `output` must not alias any input.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn causal_conv4_ninfer_prefill(
    input: *const u16,
    weight: *const u16,
    history: *const u16,
    next_history: *mut u16,
    output: *mut u16,
    rows: u32,
    channels: u32,
) {
    if rows == 0 || channels == 0 || channels % 2 != 0 {
        return;
    }
    let (block, thread) = coordinates();
    let pairs = (channels / 2) as usize;
    let pair_blocks = (channels / 2).div_ceil(BLOCK_THREADS);
    let row = (block / pair_blocks) as usize;
    let pair = ((block % pair_blocks) * BLOCK_THREADS + thread) as usize;
    let rows = rows as usize;
    if row >= rows || pair >= pairs {
        return;
    }
    let input = input.cast::<u32>();
    let history = history.cast::<u32>();
    // Channel pair `pair` owns eight contiguous BF16 taps, read as four u32 words.
    let taps = weight.cast::<u32>();
    let mut accumulators = [0.0_f32; 2];
    let mut tap = 0;
    while tap < 4 {
        // SAFETY: The window position row + tap is below rows + 3.
        let x = unsafe { load_pair(input, history, row + tap, pair, pairs) };
        // SAFETY: Channel 2*pair has taps at word (2*pair*4 + tap) / 2; read both channels.
        let (w0, w1) = unsafe {
            let first = *taps.add(pair * 4 + tap / 2);
            let second = *taps.add(pair * 4 + 2 + tap / 2);
            if tap % 2 == 0 {
                (low(first), low(second))
            } else {
                (high(first), high(second))
            }
        };
        accumulators[0] = fma_rn(w0, low(x), accumulators[0]);
        accumulators[1] = fma_rn(w1, high(x), accumulators[1]);
        tap += 1;
    }
    let packed =
        encode_bf16_rne(silu(accumulators[0])) | (encode_bf16_rne(silu(accumulators[1])) << 16);
    // SAFETY: Each thread owns one output word.
    unsafe { output.cast::<u32>().add(row * pairs + pair).write(packed) };

    if row + 1 == rows {
        let mut slot = 0;
        while slot < 3 {
            // SAFETY: Virtual positions rows..rows+2 are within history + input.
            let value = unsafe { load_pair(input, history, rows + slot, pair, pairs) };
            // SAFETY: The last-row owner writes this pair's unique history slots.
            unsafe {
                next_history
                    .cast::<u32>()
                    .add(slot * pairs + pair)
                    .write(value)
            };
            slot += 1;
        }
    }
}
