//! Deterministic synthetic operands for the small-T verify check.
//!
//! Values are built from encoded fields, never by rounding a float, so every code is
//! finite by construction: mixed-sign BF16 activations in [2^-3, 2^2), mixed-sign E4M3FN
//! weights with magnitude codes 0..0x57 (zero, subnormals, up to 15), mixed-sign nonzero
//! BF16 row scales in [2^-7, 2^-3), all sixteen E2M1 nibbles, and positive nonzero E4M3
//! group scales in [2^-3, 3.75].

use crate::stream_verify_small_t_reference::{Nvfp4Projection, Shape};

/// SplitMix64; one draw per encoded value.
pub(in crate::kernels::cuda) struct Stream(u64);

/// One NVFP4 matrix: `[n][k / 2]` codes, `[n][k / 16]` E4M3 group scales, reciprocal
/// weight divisor.
pub(in crate::kernels::cuda) struct Nvfp4Matrix {
    pub(in crate::kernels::cuda) codes: Vec<u8>,
    pub(in crate::kernels::cuda) scales: Vec<u8>,
    pub(in crate::kernels::cuda) alpha: f32,
}

impl Stream {
    pub(in crate::kernels::cuda) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0xd1b5_4a32_d192_ed03) ^ 0x5be7_a2c1_0f3e_9d41)
    }

    fn bytes(&mut self) -> [u8; 8] {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)).to_le_bytes()
    }

    /// BF16 with sign from `b1`, biased exponent `exponent0 + b1 % span`, mantissa `b0`.
    fn bf16(&mut self, exponent0: u8, span: u8) -> u16 {
        let [b0, b1, ..] = self.bytes();
        let sign = u16::from(b1 & 0x80) << 8;
        sign | (u16::from(exponent0 + (b1 & 0x7f) % span) << 7) | u16::from(b0 & 0x7f)
    }

    pub(in crate::kernels::cuda) fn activations(&mut self, count: usize) -> Vec<u16> {
        (0..count).map(|_| self.bf16(124, 5)).collect()
    }

    pub(in crate::kernels::cuda) fn bf16_scales(&mut self, count: usize) -> Vec<u16> {
        (0..count).map(|_| self.bf16(120, 4)).collect()
    }

    pub(in crate::kernels::cuda) fn e4m3_weights(&mut self, count: usize) -> Vec<u8> {
        (0..count)
            .map(|_| {
                let [b0, ..] = self.bytes();
                (b0 & 0x80) | ((b0 & 0x7f) % 0x58)
            })
            .collect()
    }

    pub(in crate::kernels::cuda) fn nvfp4_matrix(
        &mut self,
        [n, k]: [usize; 2],
        alpha: f32,
    ) -> Nvfp4Matrix {
        let codes = (0..n * k / 2).map(|_| self.bytes()[0]).collect();
        let scales = (0..n * k / 16)
            .map(|_| 0x20 + self.bytes()[0] % 0x28)
            .collect();
        Nvfp4Matrix {
            codes,
            scales,
            alpha,
        }
    }
}

impl Nvfp4Matrix {
    /// The device upload form of `scales`: NInfer's M128x4 swizzled plane over whole 128-row
    /// tiles (the layout the NVFP4 kernels read since b4736da12a); `scales` stays row-major
    /// for the reference.
    pub(in crate::kernels::cuda) fn swizzled_scales(&self, [n, k]: [usize; 2]) -> Vec<u8> {
        let groups = k / 16;
        let mut swizzled = vec![0; n.div_ceil(128) * 128 * groups];
        for row in 0..n {
            for group in 0..groups {
                swizzled[crate::nvfp4_linear_reference::swizzled_scale_offset(row, group, k)] =
                    self.scales[row * groups + group];
            }
        }
        swizzled
    }

    pub(in crate::kernels::cuda) fn projection<'a>(
        &'a self,
        input: &'a [u16],
        shape: Shape,
    ) -> Nvfp4Projection<'a> {
        Nvfp4Projection {
            input,
            codes: &self.codes,
            scales: &self.scales,
            alpha: self.alpha,
            shape,
        }
    }
}
