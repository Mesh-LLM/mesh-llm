pub(super) fn decode(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(super) fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return 0x7fc0;
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    let bytes = rounded.to_be_bytes();
    u16::from_be_bytes([bytes[0], bytes[1]])
}

fn weight(code: u8) -> f32 {
    let exponent = i32::from((code & 0x7f) >> 3);
    let fraction = u16::from(code & 7);
    let magnitude = if exponent == 0 {
        f32::from(fraction) / 512.0
    } else {
        f32::from(8 + fraction) * 2.0_f32.powi(exponent - 10)
    };
    if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

pub(super) fn projection(input: &[u16], codes: &[u8]) -> f32 {
    let mut lanes = [0.0_f32; 32];
    for (lane, total) in lanes.iter_mut().enumerate() {
        let mut chains = [0.0_f32; 4];
        for phase in 0..input.len() / 256 {
            for element in 0..8 {
                let column = phase * 256 + lane * 8 + element;
                let chain = element % 4;
                chains[chain] = weight(codes[column]).mul_add(decode(input[column]), chains[chain]);
            }
        }
        *total = chains.into_iter().fold(0.0_f32, |sum, value| sum + value);
    }
    for offset in [16, 8, 4, 2, 1] {
        let previous = lanes;
        for lane in 0..32 - offset {
            lanes[lane] = previous[lane] + previous[lane + offset];
        }
    }
    lanes[0]
}

pub(super) fn silu(value: f32) -> f32 {
    let exponent = value * f32::from_bits(0xbfb8_aa3b);
    value / (1.0_f32 + exponent.exp2())
}
