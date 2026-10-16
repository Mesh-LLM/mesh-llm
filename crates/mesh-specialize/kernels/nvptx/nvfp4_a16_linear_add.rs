// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' NVFP4 A16 GEMV and linear-add decode at
// d44ab584: src/ops/linear/nvfp4/nvfp4_a16_gemv.cuh (Nvfp4A16GemvSchedule<8, 2, 16, 4,
// Direct, ...>), src/ops/linear/common/epilogue.cuh (LinearResidualAddEpilogue::apply)
// and src/ops/linear/common/output.cuh (LinearBf16Output::store).
// Modification notice: Rust NVPTX port with a compile-time K of 17408 (the MLP down
// projection), two rows per warp from one row-major canonical E2M1 matrix whose K16
// scales are read in NInfer's M128x4 swizzled layout, one reciprocal weight global
// scale folded into each group coefficient, and separate residual and output pointers.
// The mainloop, chain order, and reduction are the paired `nvfp4_swiglu_a16_act_v2`
// ones (`phase_pair_v2`, `chain_sum`, `warp_reduce_pair`); only the epilogue differs.
use super::{
    fp8_a16_decode::{add_rn, lane0_load_u16, warp_reduce_pair},
    nvfp4_linear::swizzled_scale_offset,
    nvfp4_swiglu_a16::{
        ACCUMULATOR_CHAINS, Accumulators, CODE_BYTES_PER_LANE, Row, VALUES_PER_LANE,
        VALUES_PER_PHASE, WARP_SIZE, bf16_rn, chain_sum, coordinates, phase_pair_v2,
    },
};

/// The MLP down projection's reduction width.
const K: usize = 17408;
/// Phases of 512 values in K; even, so the pair loop has no odd tail.
const PHASES: usize = K / VALUES_PER_PHASE;
const ROWS_PER_WARP: usize = 2;
const WARPS_PER_CTA: usize = 8;
const ROWS_PER_CTA: usize = WARPS_PER_CTA * ROWS_PER_WARP;
const _: () = assert!(K.is_multiple_of(VALUES_PER_PHASE) && PHASES.is_multiple_of(2));
const _: () = assert!(ACCUMULATOR_CHAINS == 4);

/// One-row A16 NVFP4 GEMV with NInfer's residual-add epilogue, K = 17408.
///
/// Eight warps per CTA, two consecutive output rows per warp, sixteen values per lane per
/// 512-value phase, four FP32 FMA chains per row, two-phase loads-first groups. Lane 0 of
/// each warp finishes row `r` as `out[r] = bf16_rn(total + f32(residual[r]))`: the FP32
/// projection total (global scale already folded into the coefficients) plus the BF16
/// residual, rounded to BF16 once with no intermediate BF16 rounding.
///
/// # Safety
/// Launch `grid = [n / 16, 1, 1]`, `block = [256, 1, 1]` with no dynamic shared memory.
/// Require `n % 16 == 0` and `n` in `16..=32768`. `input` covers 17408 BF16 values and is
/// 16-byte aligned. `codes` covers `n * 8704` bytes of low-nibble-first E2M1 codes and is
/// 8-byte aligned. `scales` covers `ceil(n / 128) * 128 * 1088` bytes of finite E4M3 K16
/// scales in the M128x4 swizzled layout and is unmodified during the launch. `residual`
/// and `out` cover `n` aligned BF16 values; `out` may equal `residual` (each element is
/// read before the same thread writes it), and both are disjoint from every other
/// pointer. `inverse_divisor` is finite and positive. Inputs and results are finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a16_linear_add_decode_k17408(
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    inverse_divisor: f32,
) {
    let (thread, block) = coordinates();
    let lane = (thread % WARP_SIZE) as usize;
    let warp = (thread / WARP_SIZE) as usize;
    let first_row = block as usize * ROWS_PER_CTA + warp * ROWS_PER_WARP;
    if first_row >= n as usize {
        // Warp-uniform exit: no later instruction needs this warp's lanes.
        return;
    }
    let rows_index = [first_row, first_row + 1];
    let rows = rows_index.map(|row| Row {
        codes: codes.wrapping_add(row * (K / 2) + lane * CODE_BYTES_PER_LANE),
        scale: scales.wrapping_add(swizzled_scale_offset(row, lane, K)),
        inverse_divisor,
    });
    // SAFETY: Rows are below `n` (`n % 16 == 0`); lane 0 alone dereferences, and each
    // residual element is read before the same thread's possibly aliased output write.
    let residuals = unsafe {
        [
            lane0_load_u16(lane, residual.add(rows_index[0])),
            lane0_load_u16(lane, residual.add(rows_index[1])),
        ]
    };
    let activations = input.wrapping_add(lane * VALUES_PER_LANE);
    let mut acc: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; ROWS_PER_WARP];
    let mut first = 0;
    // Constant trip count (17 pairs), like NInfer's static-K instantiation.
    while first < PHASES {
        // SAFETY: Both phases end at or below K because `first + 2 <= PHASES`.
        acc = unsafe { phase_pair_v2(rows, activations, first, acc) };
        first += 2;
    }
    let (total0, total1) = warp_reduce_pair(chain_sum(acc[0]), chain_sum(acc[1]));
    if lane == 0 {
        for (index, total) in [total0, total1].into_iter().enumerate() {
            let residual = f32::from_bits(residuals[index] << 16);
            // SAFETY: Lane 0 of this warp exclusively owns in-range row `rows_index[index]`.
            unsafe {
                out.add(rows_index[index])
                    .write(bf16_rn(add_rn(total, residual)));
            }
        }
    }
}
