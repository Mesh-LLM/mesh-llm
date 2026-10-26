//! Logical FP64 oracle assembled from existing NVFP4 reference/codec owners.
//! No device-chain emulation or artifact parser.
use crate::kernels::canonical_nvfp4_rows::Operator;
use crate::{
    entry_reference::{bf16_to_f32, round_bf16},
    nvfp4_linear_reference::Matrix,
    nvfp4_swiglu_a16_reference::{self as swiglu, SwiGluInput},
};
use anyhow::Result;

#[derive(Clone, Copy, Debug)]
pub enum Pattern {
    Random,
    Cancellation,
    Boundary,
}

pub struct Weight {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>, // Logical row-major, swizzled only at device upload.
    pub divisor: f32,
}

pub struct Fixture {
    pub op: Operator,
    pub n: usize,
    pub tokens: usize,
    pub input: Vec<u16>,
    pub residual: Vec<u16>,
    pub gate: Weight,
    pub up: Weight,
}

impl Fixture {
    pub fn new(op: Operator, n: usize, tokens: usize, pattern: Pattern) -> Self {
        let k = op.width();
        let mut state = 0x9824_ab19_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut input = (0..tokens * k)
            .map(|_| round_bf16((next() % 2049) as f32 / 512.0 - 2.0))
            .collect::<Vec<_>>();
        let residual = (0..tokens * n)
            .map(|_| round_bf16((next() % 2049) as f32 / 128.0 - 8.0))
            .collect();
        let mut weight = || Weight {
            codes: (0..n * k / 2).map(|_| next() as u8).collect(),
            scales: (0..n * k / 16)
                .map(|_| 0x30 + (next() % 16) as u8)
                .collect(),
            divisor: 64.0,
        };
        let mut gate = weight();
        let mut up = weight();
        match pattern {
            Pattern::Random => {}
            Pattern::Cancellation | Pattern::Boundary => {
                input.fill(0);
                for (t, row) in input.chunks_exact_mut(k).enumerate() {
                    match pattern {
                        Pattern::Cancellation => {
                            row[0] = round_bf16(65536.0);
                            row[128] = round_bf16(-65536.0);
                            row[k - 1] = round_bf16((t + 1) as f32);
                        }
                        Pattern::Boundary => {
                            row[0] = round_bf16(if t % 2 == 0 { 1.0 } else { -1.0 });
                            row[1] = round_bf16(if t % 2 == 0 {
                                1.0 / 256.0
                            } else {
                                -1.0 / 256.0
                            });
                        }
                        Pattern::Random => unreachable!(),
                    }
                }
                for w in [&mut gate, &mut up] {
                    w.codes.fill(0x22);
                    w.scales.fill(0x38);
                    w.divisor = 1.0;
                }
            }
        }
        Self {
            op,
            n,
            tokens,
            input,
            residual,
            gate,
            up,
        }
    }

    pub fn reverse(&mut self) {
        let k = self.op.width();
        for t in 0..self.tokens / 2 {
            let other = self.tokens - 1 - t;
            for i in 0..k {
                self.input.swap(t * k + i, other * k + i);
            }
            for c in 0..self.n {
                self.residual.swap(t * self.n + c, other * self.n + c);
            }
        }
    }

    pub fn channels(&self) -> Vec<usize> {
        let mut channels = (0..16).map(|i| i * (self.n - 1) / 15).collect::<Vec<_>>();
        channels.extend([0, self.n - 1, self.op.channels_per_cta().min(self.n - 1)]);
        channels.sort_unstable();
        channels.dedup();
        channels
    }

    pub fn expected(&self, token: usize, channel: usize) -> Result<Expected> {
        let k = self.op.width();
        // Reuse the established logical A16 FP64 owner on only one sampled channel.
        let result = swiglu::run(SwiGluInput {
            activation_bf16: &self.input[token * k..(token + 1) * k],
            gate: matrix(&self.gate, channel, k),
            up: matrix(
                match self.op {
                    Operator::SwiGlu => &self.up,
                    Operator::DownAdd => &self.gate,
                },
                channel,
                k,
            ),
            width: k,
        })?;
        Ok(match self.op {
            Operator::SwiGlu => {
                let gate = result.gate_dot[0];
                let exponential = (-gate.abs()).exp();
                let sigmoid = if gate >= 0.0 {
                    1.0 / (1.0 + exponential)
                } else {
                    exponential / (1.0 + exponential)
                };
                let value = gate * sigmoid * result.up_dot[0];
                // Existing SwiGLU scaled error 1e-4 plus final BF16 half-spacing.
                Expected {
                    value,
                    limit: value.abs() / 256.0
                        + 1.0e-4 * result.activation_absolute_sum[0].max(1.0),
                }
            }
            Operator::DownAdd => {
                let residual = f64::from(bf16_to_f32(self.residual[token * self.n + channel]));
                let value = result.gate_dot[0] + residual;
                // Exactly nvfp4_a16_down_trial's established tolerance, no margin.
                Expected {
                    value,
                    limit: value.abs() / 256.0
                        + 2.0e-5 * (result.gate_absolute_sum[0] + residual.abs()),
                }
            }
        })
    }
}

pub struct Expected {
    pub value: f64,
    pub limit: f64,
}

fn matrix(w: &Weight, channel: usize, k: usize) -> Matrix<'_> {
    Matrix {
        packed: &w.codes[channel * k / 2..(channel + 1) * k / 2],
        scales: &w.scales[channel * k / 16..(channel + 1) * k / 16],
        rows: 1,
        global: w.divisor,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_when_cancellation_leaves_token_dependent_terms() {
        // Given opposing exact terms and zero residuals.
        let mut f = Fixture::new(Operator::DownAdd, 16, 5, Pattern::Cancellation);
        f.residual.fill(0);
        // When the existing FP64 owner evaluates sampled channels.
        let actual = (0..5)
            .map(|t| f.expected(t, 0).unwrap().value)
            .collect::<Vec<_>>();
        // Then the small token-dependent term survives independently of GPU chains.
        assert_eq!(actual, [1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn permutation_when_inputs_and_residuals_move_together() {
        // Given five distinguishable rows.
        let mut f = Fixture::new(Operator::DownAdd, 16, 5, Pattern::Boundary);
        let before = (0..5)
            .map(|t| f.expected(t, 0).unwrap().value)
            .collect::<Vec<_>>();
        // When token rows are reversed.
        f.reverse();
        // Then each oracle value moves to precisely the reversed coordinate.
        for t in 0..5 {
            assert_eq!(f.expected(t, 0).unwrap().value, before[4 - t]);
        }
    }

    #[test]
    fn sampling_when_real_width_requires_bounded_cpu_work() {
        // Given a real-width SwiGLU fixture.
        let f = Fixture::new(Operator::SwiGlu, 136, 1, Pattern::Random);
        // When selecting bounded channels.
        let channels = f.channels();
        // Then swizzle boundaries and both ends are represented without full oracle work.
        assert!(channels.len() <= 17);
        assert!(channels.contains(&0) && channels.contains(&8) && channels.contains(&135));
    }
}
