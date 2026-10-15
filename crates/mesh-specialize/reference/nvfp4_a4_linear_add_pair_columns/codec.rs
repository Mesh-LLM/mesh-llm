pub fn e2m1(code: u8) -> f64 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    if code & 8 == 0 { magnitude } else { -magnitude }
}

pub fn e4m3(code: u8) -> f64 {
    let exponent = i32::from((code >> 3) & 15);
    let fraction = f64::from(code & 7);
    let magnitude = if exponent == 0 {
        fraction * 2.0_f64.powi(-9)
    } else {
        (1.0 + fraction / 8.0) * 2.0_f64.powi(exponent - 7)
    };
    if code & 128 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub fn bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return 0x7fc0;
    }
    let upper = u16::from_le_bytes([bits.to_le_bytes()[2], bits.to_le_bytes()[3]]);
    let lower = bits & 0xffff;
    upper.wrapping_add(u16::from(
        lower > 0x8000 || (lower == 0x8000 && upper & 1 != 0),
    ))
}
