// CHANGED, opt-in prefill epilogue experiment. Structure reference: NInfer
// 2c94555b8a74c3feff25df8a50b767c22961e559,
// src/ops/normalization/rmsnorm/kernel/cta.cuh:43-51. No C++ source copied.
// Unlike that implementation, retain our virtual-512 reduction and all BF16
// rounding. Only sqrt.rn + div.rn becomes rsqrt.approx on the same mean + epsilon.
use core::arch::asm;

#[inline(always)]
pub(super) fn inverse_rms(sum: f32, width: u32, epsilon: f32) -> f32 {
    let factor: f32;
    // SAFETY: Scalar register-only operations; caller supplies nonzero width and
    // positive finite epsilon, just like inverse_rms_rn. No FTZ modifier is used.
    unsafe {
        asm!(
            "div.rn.f32 {mean}, {sum}, {width};",
            "add.rn.f32 {denominator}, {mean}, {epsilon};",
            "rsqrt.approx.f32 {factor}, {denominator};",
            mean = out(reg32) _,
            denominator = out(reg32) _,
            factor = out(reg32) factor,
            sum = in(reg32) sum,
            width = in(reg32) (width as f32),
            epsilon = in(reg32) epsilon,
            options(nomem, nostack),
        )
    };
    factor
}

/// Same ABI and safety contract as `residual_norm_bf16_prefill`; CHANGED inverse.
///
/// # Safety
/// One 256-thread CTA per width-5120 row; all input/output extents, alignment,
/// disjointness, finite inputs and epsilon satisfy the exact entry's contract.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn residual_norm_bf16_prefill_rsqrt(
    residual: *const u16,
    branch: *const u16,
    weight: *const u16,
    sum: *mut u16,
    normalized: *mut u16,
    raw: *mut f32,
    width: u32,
    epsilon: f32,
) {
    // SAFETY: This entry forwards its identical contract to the shared body.
    unsafe {
        super::norm_prefill::residual_body::<true>(
            residual, branch, weight, sum, normalized, raw, width, epsilon,
        )
    };
}

/// Same ABI and safety contract as `embedding_norm_bf16_prefill`; CHANGED inverse.
///
/// # Safety
/// One 256-thread CTA per width-5120 row. The exact entry's input/output contract
/// applies, including null residual and identity-token table/residual alias only.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embedding_norm_bf16_prefill_rsqrt(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    raw: *mut f32,
    width: u32,
    epsilon: f32,
) {
    // SAFETY: This entry forwards its identical contract to the shared body.
    unsafe {
        super::norm_prefill::embedding_body::<true>(
            table, tokens, weight, residual, normalized, raw, width, epsilon,
        )
    };
}
