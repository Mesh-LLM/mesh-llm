use super::{K, ReferenceError, Validated};

pub(super) struct Dot {
    pub(super) scheduled: f32,
    pub(super) mathematical: f64,
    pub(super) absolute_sum: f64,
}

pub(super) fn row(
    request: &Validated<'_>,
    row: usize,
    token: &[u16],
) -> Result<Dot, ReferenceError> {
    let mut result = Dot {
        scheduled: 0.0,
        mathematical: 0.0,
        absolute_sum: 0.0,
    };
    for group in 0..K / 32 {
        let scale = half(request.scales[row * (K / 32) + group]);
        let mut dot = 0.0_f32;
        for offset in 0..32 {
            let column = group * 32 + offset;
            let code = f32::from(i8::from_ne_bytes([request.codes[row * K + column]]));
            let input = f32::from_bits(u32::from(token[column]) << 16);
            dot = code.mul_add(input, dot);
            let term = f64::from(code) * f64::from(input) * f64::from(scale);
            result.mathematical += term;
            result.absolute_sum += term.abs();
        }
        result.scheduled = dot.mul_add(scale, result.scheduled);
    }
    if !result.scheduled.is_finite() {
        return Err(ReferenceError::NonfiniteResult);
    }
    Ok(result)
}

pub(super) fn half(bits: u16) -> f32 {
    let exponent = (bits >> 10) & 31;
    let fraction = bits & 1023;
    let magnitude = if exponent == 0 {
        f32::from(fraction) * 2.0_f32.powi(-24)
    } else {
        f32::from_bits((u32::from(exponent + 112) << 23) | (u32::from(fraction) << 13))
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

pub(super) fn round_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)).to_le_bytes();
    u16::from_le_bytes([rounded[2], rounded[3]])
}
