//! Independent logical decoding, inverse rotation, and FP64 attention.
pub(in crate::kernels::cuda) fn bf16(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn half(bits: u16) -> f64 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 31);
    let mantissa = f64::from(bits & 1023);
    if exponent == 0 {
        sign * mantissa * 2_f64.powi(-24)
    } else {
        sign * (1.0 + mantissa / 1024.0) * 2_f64.powi(exponent - 15)
    }
}

fn e4m3(code: u8) -> f64 {
    let sign = if code & 128 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((code >> 3) & 15);
    let fraction = f64::from(code & 7);
    if code & 127 == 127 {
        return f64::NAN;
    }
    if exponent == 0 {
        sign * fraction / 512.0
    } else {
        sign * (1.0 + fraction / 8.0) * 2_f64.powi(exponent - 7)
    }
}

fn hadamard(row: &mut [f64]) {
    for stride in [1, 2, 4, 8, 16, 32, 64, 128] {
        for block in (0..256).step_by(stride * 2) {
            for j in 0..stride {
                let a = row[block + j];
                let b = row[block + j + stride];
                row[block + j] = a + b;
                row[block + j + stride] = a - b;
            }
        }
    }
    for x in row {
        *x /= 16.0;
    }
}

pub(in crate::kernels::cuda) fn decode_cache(
    k: &[u8],
    v: &[u8],
    ks: &[u16],
    vs: &[u16],
    live: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut key = Vec::with_capacity(live * 4 * 256);
    let mut value = Vec::with_capacity(live * 4 * 256);
    for row in 0..live * 4 {
        let mut rotated = [0.0; 256];
        for channel in 0..256 {
            rotated[channel] = e4m3(k[row * 256 + channel]) * half(ks[row]);
            value.push(e4m3(v[row * 256 + channel]) * half(vs[row]));
        }
        hadamard(&mut rotated);
        key.extend(rotated);
    }
    (key, value)
}

pub(in crate::kernels::cuda) fn attention(
    q: &[u16],
    k: &[f64],
    v: &[f64],
    rows: usize,
    past: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; rows * 24 * 256];
    for row in 0..rows {
        for head in 0..24 {
            let base = (row * 24 + head) * 256;
            let scores: Vec<_> = (0..past + row + 1)
                .map(|key| {
                    let kb = (key * 4 + head / 6) * 256;
                    (0..256).map(|c| bf16(q[base + c]) * k[kb + c]).sum::<f64>() / 16.0
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for (key, score) in scores.iter().enumerate() {
                let p = (score - max).exp();
                sum += p;
                let vb = (key * 4 + head / 6) * 256;
                for c in 0..256 {
                    output[base + c] += p * v[vb + c];
                }
            }
            for c in 0..256 {
                output[base + c] /= sum;
            }
        }
    }
    output
}

pub(in crate::kernels::cuda) fn errors(
    a: impl Iterator<Item = f64>,
    b: impl Iterator<Item = f64>,
) -> (f64, f64) {
    let mut max = 0_f64;
    let mut sum = 0.0;
    let mut count = 0_u32;
    for (a, b) in a.zip(b) {
        let error = (a - b).abs();
        if !error.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        max = max.max(error);
        sum += error;
        count += 1;
    }
    (max, sum / f64::from(count))
}
