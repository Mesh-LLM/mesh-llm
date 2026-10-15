use super::{Input, Matrix};

const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

pub(super) fn scale(code: u8) -> f32 {
    let exponent = i32::from((code >> 3) & 15);
    let fraction = f32::from(code & 7);
    let magnitude = if exponent == 0 {
        fraction * 2.0_f32.powi(-9)
    } else {
        (1.0 + fraction / 8.0) * 2.0_f32.powi(exponent - 7)
    };
    if code & 128 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn weight(matrix: Matrix<'_>, shape: (usize, usize), position: usize) -> (f32, f64) {
    let (channel, width) = shape;
    let group = position / 16;
    let row_tile = channel / 128;
    let group_tile = group / 4;
    let tile = row_tile * (width / 64) + group_tile;
    let within = (channel & 31) * 16 + ((channel & 127) / 32) * 4 + (group & 3);
    let scale = scale(matrix.scales[tile * 512 + within]);
    let coefficient = scale * matrix.inverse;
    let byte = matrix.codes[channel * (width / 2) + position / 2];
    let code = (byte >> ((position & 1) * 4)) & 15;
    let magnitude = MAGNITUDES[usize::from(code & 7)];
    let value = if code & 8 == 0 { magnitude } else { -magnitude };
    (
        value * coefficient,
        f64::from(value) * f64::from(scale) * f64::from(matrix.inverse),
    )
}

pub(super) fn dot(input: &Input<'_>, matrix: Matrix<'_>, channel: usize) -> (f32, f64, f64) {
    let mut lanes = [[0.0_f32; 4]; 32];
    let mut wide = 0.0_f64;
    let mut absolute = 0.0_f64;
    for position in 0..input.width {
        let value = f32::from_bits(u32::from(input.activation[position]) << 16);
        let (weight, wide_weight) = weight(matrix, (channel, input.width), position);
        let lane = (position % 512) / 16;
        let chain = position % 4;
        lanes[lane][chain] = weight.mul_add(value, lanes[lane][chain]);
        let product = wide_weight * f64::from(value);
        wide += product;
        absolute += product.abs();
    }
    let mut sums = lanes.map(|chains| chains.into_iter().fold(0.0_f32, |sum, chain| sum + chain));
    for offset in [16, 8, 4, 2, 1] {
        let previous = sums;
        for lane in 0..32 {
            let partner = if lane + offset < 32 {
                lane + offset
            } else {
                lane
            };
            sums[lane] = previous[lane] + previous[partner];
        }
    }
    (sums[0], wide, absolute)
}
