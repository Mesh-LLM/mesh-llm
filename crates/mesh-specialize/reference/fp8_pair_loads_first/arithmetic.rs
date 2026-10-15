pub(super) fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(super) fn e4m3(code: u8) -> f32 {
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

pub(super) fn round_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return 0x7fc0;
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    let bytes = rounded.to_le_bytes();
    u16::from_le_bytes([bytes[2], bytes[3]])
}

pub(super) fn scheduled_dot(input: &[f32], weights: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 32];
    for (lane, total) in lanes.iter_mut().enumerate() {
        let mut chains = [0.0_f32; 4];
        for phase in (0..input.len()).step_by(256) {
            for element in 0..8 {
                let index = phase + lane * 8 + element;
                let chain = element % 4;
                chains[chain] = weights[index].mul_add(input[index], chains[chain]);
            }
        }
        *total = chains.into_iter().fold(0.0_f32, |sum, chain| sum + chain);
    }
    for distance in [16, 8, 4, 2, 1] {
        let previous = lanes;
        for lane in 0..32 {
            let partner = if lane + distance < 32 {
                lane + distance
            } else {
                lane
            };
            lanes[lane] = previous[lane] + previous[partner];
        }
    }
    lanes[0]
}
