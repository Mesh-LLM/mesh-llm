//! Isolated two-phase load scheduling for the current FP32 NInfer SiLU entry.

#[path = "nvfp4_swiglu_loads_first/arithmetic.rs"]
mod arithmetic;
#[path = "nvfp4_swiglu_loads_first/loads.rs"]
mod loads;
#[path = "nvfp4_swiglu_loads_first/schedule.rs"]
mod schedule;

use loads::Row;

/// Loads-first counterpart of `nvfp4_swiglu_a16_act_ninfer_silu`.
///
/// # Safety
/// Launch 256 threads and ceil(channels / 8) CTAs, without shared memory.
/// Require channels in 1..=32768 and width in 64..=32768, divisible by 64.
/// Input is 16-byte aligned and covers width BF16 values. Code planes are
/// 8-byte aligned and cover channels * width / 2 bytes. Native M128x4 scale
/// planes cover ceil(channels / 128) * 128 * width / 16 bytes.
/// Inverses are positive finite FP32 values. Inputs and decoded weights are
/// finite. Activation covers channels aligned BF16 values. All buffers are
/// disjoint and live through completion; input and weights remain immutable.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_a16_act_ninfer_silu_loads_first(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    activation: *mut u16,
    channels: u32,
    width: u32,
    gate_inverse_divisor: f32,
    up_inverse_divisor: f32,
) {
    let matrices = [
        Row { codes: gate_codes, scale: gate_scales, inverse: gate_inverse_divisor },
        Row { codes: up_codes, scale: up_scales, inverse: up_inverse_divisor },
    ];
    // SAFETY: Entry contract supplies aligned immutable spans and exact launch geometry.
    let Some((lane, channel, gate, up)) = (unsafe {
        schedule::totals(input, matrices, channels, width)
    }) else {
        return;
    };
    if lane == 0 {
        let product = arithmetic::mul(arithmetic::silu_ninfer(gate), up);
        // SAFETY: Only lane zero writes its in-range channel in the disjoint output.
        unsafe { activation.add(channel).write(arithmetic::bf16(product)) };
    }
}
