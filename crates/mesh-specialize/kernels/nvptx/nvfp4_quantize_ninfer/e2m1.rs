//! Pure E2M1 helpers of the NVFP4 group encoders. Kept free of inline assembly so the
//! host build can `#[path]`-include this exact source in its encoder tests
//! (`src/kernels/cuda/stream_forward/prefill_fused_quant.rs`).

/// E2M1 magnitude code with nearest-even ties for values clamped to `[0, 6]`.
#[inline(always)]
pub(super) fn encode_e2m1_magnitude(magnitude: f32) -> u32 {
    u32::from(magnitude > 0.25)
        + u32::from(magnitude >= 0.75)
        + u32::from(magnitude > 1.25)
        + u32::from(magnitude >= 1.75)
        + u32::from(magnitude > 2.5)
        + u32::from(magnitude >= 3.5)
        + u32::from(magnitude > 5.0)
}

/// Input-sign bits of the two BF16 values of `word` at their packed code positions:
/// the low value's sign at bit 3, the high value's at bit 7.
#[inline(always)]
pub(super) fn sign_byte(word: u32) -> u32 {
    ((word >> 12) & 0x08) | ((word >> 24) & 0x80)
}
