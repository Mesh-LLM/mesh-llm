use super::{Input, Matrix, logical_to_native};

pub(super) struct Fixture {
    shape: [usize; 3],
    pub activation_codes: Vec<u8>,
    pub activation_scales: Vec<u8>,
    pub gate_codes: Vec<u8>,
    pub gate_scales: Vec<u8>,
    pub up_codes: Vec<u8>,
    pub up_scales: Vec<u8>,
}

impl Fixture {
    pub fn new(shape: [usize; 3]) -> Self {
        let [rows, channels, width] = shape;
        let mut activation_codes = vec![0; rows * width / 2];
        let mut activation_scales = vec![0; rows * width / 16];
        let mut gate_codes = vec![0; channels * width / 2];
        let mut up_codes = vec![0; channels * width / 2];
        let mut gate_scales = vec![0; channels * width / 16];
        let mut up_scales = vec![0; channels * width / 16];
        // Hand products 1,-2,4,-1,1 cross both halves, stages, and scale slots.
        let terms = [
            (0, 2, 0x38),
            (17, 10, 0x40),
            (64, 2, 0x48),
            (129, 10, 0x38),
            (width - 16, 2, 0x38),
        ];
        for row in 0..rows {
            for &(position, code, scale) in &terms {
                activation_codes[row * width / 2 + position / 2] |= code << ((position % 2) * 4);
                activation_scales[row * width / 16 + position / 16] = scale;
            }
        }
        for channel in 0..channels {
            for &(position, _, _) in &terms {
                gate_codes[channel * width / 2 + position / 2] |= 2 << ((position % 2) * 4);
                up_codes[channel * width / 2 + position / 2] |= 4 << ((position % 2) * 4);
                gate_scales[channel * width / 16 + position / 16] = 0x38;
                up_scales[channel * width / 16 + position / 16] = 0x38;
            }
        }
        Self {
            shape,
            activation_codes,
            activation_scales,
            gate_codes,
            up_codes,
            gate_scales: logical_to_native([channels, width], &gate_scales).unwrap(),
            up_scales: logical_to_native([channels, width], &up_scales).unwrap(),
        }
    }

    pub fn input(&self) -> Input<'_> {
        Input {
            shape: self.shape,
            factor: 0.5,
            activation: Matrix {
                codes: &self.activation_codes,
                scales: &self.activation_scales,
            },
            gate: Matrix {
                codes: &self.gate_codes,
                scales: &self.gate_scales,
            },
            up: Matrix {
                codes: &self.up_codes,
                scales: &self.up_scales,
            },
        }
    }
}
