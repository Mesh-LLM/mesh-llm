// SPDX-License-Identifier: Apache-2.0
// Derived from the ordinary NVFP4 decode ports beside this file. Their NInfer
// attribution and source pins apply. Modification: independent grid.y token rows.
//! Inactive row lifts. No production selector or dispatch is installed.
use core::arch::asm;

use super::{
    fp8_a16_decode::{add_rn, lane0_load_u16, warp_reduce_pair},
    nvfp4_linear::swizzled_scale_offset,
    nvfp4_swiglu_a16::{
        ACCUMULATOR_CHAINS, Accumulators, CODE_BYTES_PER_LANE, Row, VALUES_PER_LANE,
        VALUES_PER_PHASE, WARP_SIZE, bf16_rn, chain_sum, coordinates, mul_rn, paired_totals_v2,
        phase_pair_v2,
    },
};

#[inline(always)]
fn token() -> usize {
    let row: u32;
    // SAFETY: Register-only read of the independent token CTA coordinate.
    unsafe {
        asm!("mov.u32 {row}, %ctaid.y;", row = out(reg32) row,
            options(pure, nomem, nostack));
    }
    row as usize
}

/// Ordinary loads-first ninfer SiLU arithmetic, K5120, one warp per channel.
///
/// # Safety
/// Block [256,1,1], grid [n/8,tokens,1], zero shared bytes. Require n in
/// 8..=32768 divisible by 8 and tokens in 1..=5. Input is dense [tokens,5120]
/// BF16, 16-byte aligned. Gate/up codes are immutable, 8-byte aligned [n,2560]
/// bytes, low nibble first. Scale planes are native M128x4, each covering
/// ceil(n/128)*128*320 bytes. Output is dense [tokens,n] BF16. All planes are
/// disjoint, aligned to element size, and live through completion. Inverses
/// are positive finite; operands/results are finite. Extra x/y CTAs exit.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_a16_token_rows_k5120(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    activation: *mut u16,
    channels: u32,
    tokens: u32,
    gate_inverse_divisor: f32,
    up_inverse_divisor: f32,
) {
    let token = token();
    if token >= tokens as usize {
        return;
    }
    let rows = [
        Row {
            codes: gate_codes,
            scale: gate_scales,
            inverse_divisor: gate_inverse_divisor,
        },
        Row {
            codes: up_codes,
            scale: up_scales,
            inverse_divisor: up_inverse_divisor,
        },
    ];
    // SAFETY: Token guard selects a complete aligned K5120 input row. The shared
    // helper preserves ten phases, four chains, native scales, and warp reduction.
    let Some((lane, channel, gate, up)) =
        (unsafe { paired_totals_v2(input.add(token * 5120), rows, channels, 5120) })
    else {
        return;
    };
    if lane == 0 {
        let product = mul_rn(super::silu::silu_ninfer(gate), up);
        // SAFETY: Lane zero exclusively owns this token/channel output.
        unsafe {
            activation
                .add(token * channels as usize + channel)
                .write(bf16_rn(product))
        };
    }
}

const K: usize = 17408;
const PHASES: usize = K / VALUES_PER_PHASE;
const ROWS_PER_WARP: usize = 2;
const ROWS_PER_CTA: usize = 16;

/// Ordinary static-K down projection with FP32 add then one BF16 conversion.
///
/// # Safety
/// Block [256,1,1], grid [n/16,tokens,1], zero shared bytes. Require n in
/// 16..=32768 divisible by 16, tokens in 1..=5. Input is immutable dense
/// [tokens,17408] BF16, 16-byte aligned. Codes are immutable [n,8704] bytes,
/// 8-byte aligned. Native M128x4 scales cover ceil(n/128)*128*1088 bytes.
/// Residual/output are dense [tokens,n] BF16, aligned. Output may equal the
/// residual exactly, otherwise all planes are disjoint. Partial overlap is
/// forbidden, as is input/output overlap. Every buffer lives through completion.
/// Inverse is positive finite; operands/results finite. Extra x/y CTAs exit.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a16_linear_add_token_rows_k17408(
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    tokens: u32,
    inverse_divisor: f32,
) {
    let token = token();
    if token >= tokens as usize {
        return;
    }
    let (thread, block) = coordinates();
    let lane = (thread % WARP_SIZE) as usize;
    let warp = (thread / WARP_SIZE) as usize;
    let first_row = block as usize * ROWS_PER_CTA + warp * ROWS_PER_WARP;
    if first_row >= n as usize {
        return;
    }
    let rows_index = [first_row, first_row + 1];
    let rows = rows_index.map(|row| Row {
        codes: codes.wrapping_add(row * (K / 2) + lane * CODE_BYTES_PER_LANE),
        scale: scales.wrapping_add(swizzled_scale_offset(row, lane, K)),
        inverse_divisor,
    });
    // SAFETY: Token and channel guards select complete rows. Every residual is
    // read by its output owner before any possibly aliased output write.
    let (input, residual, out) = unsafe {
        (
            input.add(token * K),
            residual.add(token * n as usize),
            out.add(token * n as usize),
        )
    };
    // SAFETY: Only lane zero dereferences the aligned in-range residual pointers.
    let residuals = unsafe {
        [
            lane0_load_u16(lane, residual.add(rows_index[0])),
            lane0_load_u16(lane, residual.add(rows_index[1])),
        ]
    };
    let activations = input.wrapping_add(lane * VALUES_PER_LANE);
    let mut acc: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; ROWS_PER_WARP];
    let mut first = 0;
    while first < PHASES {
        // SAFETY: The same static seventeen full phase pairs as ordinary down-add.
        acc = unsafe { phase_pair_v2(rows, activations, first, acc) };
        first += 2;
    }
    let (total0, total1) = warp_reduce_pair(chain_sum(acc[0]), chain_sum(acc[1]));
    if lane == 0 {
        for (index, total) in [total0, total1].into_iter().enumerate() {
            let residual = f32::from_bits(residuals[index] << 16);
            // SAFETY: Unique token/channel owner, exact residual alias allowed.
            unsafe {
                out.add(rows_index[index])
                    .write(bf16_rn(add_rn(total, residual)))
            };
        }
    }
}
