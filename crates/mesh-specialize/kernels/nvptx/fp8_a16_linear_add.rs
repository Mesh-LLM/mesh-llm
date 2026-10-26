// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' FP8 linear-add decode at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d: src/ops/linear_add/fp8/fp8_linear_add_decode.cu
// (Fp8A16GemvSchedule<8, 2, 8, 4, Default, 2, 2> with LinearResidualAddEpilogue),
// src/ops/linear/fp8/fp8_a16_gemv.cuh (unpaired row finish), and
// src/ops/linear/common/epilogue.cuh (LinearResidualAddEpilogue::apply,
// linear_finish_row) with src/ops/linear/common/output.cuh (LinearBf16Output::store).
// Modification notice: Rust NVPTX port with dynamic N/K (K % 256 == 0), guarded tail
// rows, explicit PTX arithmetic, and separate residual input and output pointers
// (NInfer updates the residual in place; both are accepted here). Compile-time-K entries
// (`_k6144`, `_k17408`, for N % 16 == 0) mirror NInfer's static-K instantiation: a rolled
// two-phase loop with a constant trip count that issues all of its loads first.
use core::arch::asm;

use super::fp8_a16_decode::{
    bf16_rn, chain_total, fma_rn, lane0_load_nc_u16, lane0_load_u16, load_scale, mainloop,
    mainloop_static, mainloop_v2, warp_reduce_pair, warp_reduce_sum, warp_rows,
};

#[inline(always)]
pub(super) unsafe fn load_bf16(pointer: *const u16) -> f32 {
    let bits: u32;
    // SAFETY: The caller supplies one aligned, readable BF16 residual value.
    unsafe {
        asm!(
            "ld.global.u16 {bits}, [{pointer}];",
            bits = out(reg32) bits,
            pointer = in(reg64) pointer as u64,
            options(pure, readonly, nostack),
        )
    };
    f32::from_bits(bits << 16)
}

/// One-row A16 GEMV with NInfer's residual-add epilogue.
///
/// Same mainloop and reduction as `fp8_a16_decode`. Lane 0 of each warp finishes
/// row `r` as `out[r] = bf16_rn(fma(total, scale[r], f32(residual[r])))`: NInfer's
/// `total * row_scale` followed by `value + residual.load(row, 0)` with no BF16
/// rounding between the projection and the addition, then `__float2bfloat16_rn`.
/// The single FMA is how nvcc's default `-fmad=true` emits that mul/add pair; the
/// product has no other use.
///
/// # Safety
/// Launch `grid = [ceil(n / 16), 1, 1]`, `block = [256, 1, 1]`, with nonzero `n`,
/// nonzero `k`, and `k % 256 == 0`. `input` must cover `k` readable BF16 values and
/// be 16-byte aligned. `weight` must cover `n * k` readable finite E4M3FN bytes in
/// row-major order, be 8-byte aligned, and stay unmodified during the launch.
/// `weight_scale` and `residual` must each cover `n` readable finite BF16 values, and
/// `out` must cover `n` writable BF16 values. `out` may equal `residual` (each row is
/// read before it is written by the same thread); every other pair of pointers must
/// be disjoint. All pointers must be aligned and live until kernel completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_linear_add_decode(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    k: u32,
) {
    let Some(warp) = warp_rows(n) else {
        // Warp-uniform exit: no later instruction needs this warp's lanes.
        return;
    };
    // SAFETY: The launch contract covers the mainloop's input, weight, and K bounds.
    let acc = unsafe { mainloop(input, weight, &warp, k) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane 0 of this warp exclusively owns in-range row `row`; the
            // residual element is read before the (possibly aliased) output write.
            unsafe {
                let scale = load_scale(weight_scale.add(row));
                let sum = fma_rn(total, scale, load_bf16(residual.add(row)));
                out.add(row).write(bf16_rn(sum));
            }
        }
    }
}

#[inline(always)]
fn bf16_bits_to_f32(bits: u32) -> f32 {
    f32::from_bits(bits << 16)
}

/// `MESH_SPECIALIZE_DECODE_CODEGEN=v2` form of `fp8_a16_linear_add_decode`.
///
/// Same arithmetic and reduction order. Differences are code generation only: the
/// mainloop issues four phases of streaming loads (`ld.global.nc.L1::no_allocate`
/// weights, `ld.global.nc` activations) before their FMAs; both rows' scales and
/// residuals are loaded by lane 0 ahead of the mainloop so the epilogue never waits
/// on a dependent global load; and the two row reductions interleave their shuffles.
///
/// # Safety
/// Same contract as `fp8_a16_linear_add_decode`, and additionally `input` and
/// `weight_scale` are not written during the launch.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_linear_add_decode_v2(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    k: u32,
) {
    let Some(warp) = warp_rows(n) else {
        return;
    };
    let last = warp.n - 1;
    let rows = warp.rows.map(|row| row.min(last));
    // A tail row past N loads nothing (lane 1 never passes the lane-0 predicate), so no
    // warp reads another warp's possibly aliased output row.
    let lanes = warp
        .rows
        .map(|row| if row < warp.n { warp.lane } else { 1 });
    // SAFETY: Rows below N are in range; lane 0 alone dereferences and the residual
    // is read before any (possibly aliased) output write by the same thread.
    let (scales, residuals) = unsafe {
        (
            [
                lane0_load_nc_u16(lanes[0], weight_scale.add(rows[0])),
                lane0_load_nc_u16(lanes[1], weight_scale.add(rows[1])),
            ],
            [
                lane0_load_u16(lanes[0], residual.add(rows[0])),
                lane0_load_u16(lanes[1], residual.add(rows[1])),
            ],
        )
    };
    // SAFETY: The launch contract covers the mainloop's input, weight, and K bounds.
    let acc = unsafe { mainloop_v2(input, weight, &warp, k) };
    let (total0, total1) = warp_reduce_pair(chain_total(acc[0]), chain_total(acc[1]));
    if warp.lane == 0 {
        for (index, total) in [total0, total1].into_iter().enumerate() {
            let row = warp.rows[index];
            if row < warp.n {
                let sum = fma_rn(
                    total,
                    bf16_bits_to_f32(scales[index]),
                    bf16_bits_to_f32(residuals[index]),
                );
                // SAFETY: Lane 0 of this warp exclusively owns in-range row `row`.
                unsafe { out.add(row).write(bf16_rn(sum)) };
            }
        }
    }
}

/// `fp8_a16_linear_add_decode` with a compile-time `K` and no tail rows: the
/// `mainloop_static` loop, then the dynamic entry's reduction and epilogue unchanged.
///
/// # Safety
/// `fp8_a16_linear_add_decode`'s contract with `k == K` and `n % 16 == 0`.
#[inline(always)]
pub(super) unsafe fn linear_add_static<const K: usize>(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
) {
    let Some(warp) = warp_rows(n) else {
        // Warp-uniform exit: no later instruction needs this warp's lanes.
        return;
    };
    // SAFETY: `n % 16 == 0` keeps both of this warp's rows below N; the launch contract
    // covers the input and weight extents for `K`.
    let acc = unsafe { mainloop_static::<K>(input, weight, &warp) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane 0 of this warp exclusively owns in-range row `row`; the
            // residual element is read before the (possibly aliased) output write.
            unsafe {
                let scale = load_scale(weight_scale.add(row));
                let sum = fma_rn(total, scale, load_bf16(residual.add(row)));
                out.add(row).write(bf16_rn(sum));
            }
        }
    }
}

/// `MESH_SPECIALIZE_FP8_ADD_DECODE=static` entry for K = 6144 (GDN and attention
/// output projections). Bit-identical to `fp8_a16_linear_add_decode`.
///
/// # Safety
/// `fp8_a16_linear_add_decode`'s contract with `k == 6144` and `n % 16 == 0`; `k` is
/// accepted for ABI parity and ignored.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_linear_add_decode_k6144(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
) {
    // SAFETY: Forwarded launch contract with K = 6144.
    unsafe { linear_add_static::<6144>(input, weight, weight_scale, residual, out, n) }
}

/// `MESH_SPECIALIZE_FP8_ADD_DECODE=static` entry for K = 17408 (MLP down projection).
/// Bit-identical to `fp8_a16_linear_add_decode`.
///
/// # Safety
/// `fp8_a16_linear_add_decode`'s contract with `k == 17408` and `n % 16 == 0`; `k` is
/// accepted for ABI parity and ignored.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_linear_add_decode_k17408(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
) {
    // SAFETY: Forwarded launch contract with K = 17408.
    unsafe { linear_add_static::<17408>(input, weight, weight_scale, residual, out, n) }
}
