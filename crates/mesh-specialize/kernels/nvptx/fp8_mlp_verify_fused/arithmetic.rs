use core::arch::asm;

#[inline(always)]
pub(super) fn token_index() -> u32 {
    let token: u32;
    // SAFETY: Register-only CTA-y read; no memory, alignment, or lifetime access.
    unsafe {
        asm!("mov.u32 {token}, %ctaid.y;", token = out(reg32) token, options(pure, nomem, nostack))
    };
    token
}

#[inline(always)]
pub(super) fn multiply_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only scalar RN multiply; no convergence or memory contract.
    unsafe {
        asm!("mul.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result, left = in(reg32) left, right = in(reg32) right,
            options(pure, nomem, nostack));
    }
    result
}

#[inline(always)]
pub(super) fn decode_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Same bit-rounding boundary as mlp_activation::encode_bf16_rne, including NaN.
#[inline(always)]
#[expect(clippy::cast_possible_truncation, reason = "high 16 bits encode BF16")]
pub(super) fn encode_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
        return 0x7fc0;
    }
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}
