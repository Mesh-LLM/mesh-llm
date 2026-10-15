pub(super) fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(super) fn e4m3(code: u8) -> f32 {
    let magnitude = code & 0x7f;
    let exponent = i32::from(magnitude >> 3);
    let fraction = magnitude & 7;
    let value = if exponent == 0 {
        f32::from(fraction) / 512.0
    } else {
        f32::from(8 + fraction) * 2.0_f32.powi(exponent - 10)
    };
    if code & 0x80 == 0 { value } else { -value }
}

pub(super) fn round_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return 0x7fc0;
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    let bytes = rounded.to_le_bytes();
    u16::from_le_bytes([bytes[2], bytes[3]])
}
