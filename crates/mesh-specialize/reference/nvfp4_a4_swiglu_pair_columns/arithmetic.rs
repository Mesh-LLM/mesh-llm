use super::Matrix;

pub(super) fn e2m1(code: u8) -> f64 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    if code & 8 == 0 { magnitude } else { -magnitude }
}

pub(super) fn e4m3(code: u8) -> f64 {
    let exponent = i32::from(code >> 3);
    let fraction = f64::from(code & 7);
    if exponent == 0 {
        fraction / 512.0
    } else {
        (1.0 + fraction / 8.0) * 2.0_f64.powi(exponent - 7)
    }
}

pub(super) fn dot(activation: Matrix<'_>, weight: Matrix<'_>) -> (f64, f64) {
    let mut sum = 0.0;
    let mut absolute = 0.0;
    for (group, (&a_scale, &w_scale)) in activation.scales.iter().zip(weight.scales).enumerate() {
        for byte in 0..8 {
            for shift in [0, 4] {
                let a_code = activation.codes[group * 8 + byte] >> shift;
                let w_code = weight.codes[group * 8 + byte] >> shift;
                let product = e2m1(a_code) * e4m3(a_scale) * e2m1(w_code) * e4m3(w_scale);
                sum += product;
                absolute += product.abs();
            }
        }
    }
    (sum, absolute)
}

pub fn bf16_rne(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)).to_be_bytes();
    u16::from_be_bytes([rounded[0], rounded[1]])
}

/// Separate FP32 multiplies on both branches; CPU exp2 is only an arithmetic oracle.
pub fn epilogue(raw: [f32; 2], factor: f32) -> ([f32; 2], f32, u16) {
    let scaled = raw.map(|value| value * factor);
    let exponent = scaled[0] * f32::from_bits(0xbfb8_aa3b);
    let denominator = exponent.exp2() + 1.0_f32;
    let silu = scaled[0] / denominator;
    let product = silu * scaled[1];
    (scaled, product, bf16_rne(product))
}
