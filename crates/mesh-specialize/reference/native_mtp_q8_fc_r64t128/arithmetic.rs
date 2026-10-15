use anyhow::ensure;

pub(super) struct Row {
    pub scalar: f32,
    pub mathematical: f64,
    pub bound: f64,
}

pub(super) fn row(codes: &[u8], scales: &[u16], input: &[u16]) -> anyhow::Result<Row> {
    let mut scalar = 0.0_f32;
    for ((group_codes, group_input), &scale_bits) in codes
        .as_chunks::<32>()
        .0
        .iter()
        .zip(input.as_chunks::<32>().0)
        .zip(scales)
    {
        let mut dot = 0.0_f32;
        for (&code_bits, &activation_bits) in group_codes.iter().zip(group_input) {
            let code = f32::from(i8::from_ne_bytes([code_bits]));
            dot = code.mul_add(bf16(activation_bits), dot);
            ensure!(dot.is_finite(), "FC scalar group overflow");
        }
        scalar = dot.mul_add(half(scale_bits), scalar);
        ensure!(scalar.is_finite(), "FC scalar accumulator overflow");
    }
    let mut mathematical = 0.0_f64;
    let mut absolute = 0.0_f64;
    for (column, (&code_bits, &activation_bits)) in codes.iter().zip(input).enumerate() {
        let term = f64::from(i8::from_ne_bytes([code_bits]))
            * f64::from(bf16(activation_bits))
            * f64::from(half(scales[column / 32]));
        mathematical += term;
        absolute += term.abs();
    }
    let epsilon = f64::EPSILON / 2.0;
    let gamma = 10240.0 * epsilon / (1.0 - 10240.0 * epsilon);
    Ok(Row {
        scalar,
        mathematical,
        bound: 2.0 * gamma * absolute / (1.0 - gamma),
    })
}

pub(super) fn half(bits: u16) -> f32 {
    let exponent = (bits >> 10) & 31;
    let fraction = bits & 1023;
    let sign = u32::from(bits & 0x8000) << 16;
    match exponent {
        0 => {
            let magnitude = f32::from(fraction) * 2.0_f32.powi(-24);
            f32::from_bits(magnitude.to_bits() | sign)
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (u32::from(fraction) << 13)),
        _ => f32::from_bits(sign | (u32::from(exponent + 112) << 23) | (u32::from(fraction) << 13)),
    }
}

pub(super) fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(super) fn round_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    let bytes = rounded.to_le_bytes();
    u16::from_le_bytes([bytes[2], bytes[3]])
}
