//! Deterministic operands for `kv-v-fp16-exact-check`.
use crate::attention_v_fp16_reference::{bf16_to_fp16, fp16_value};
use crate::entry_reference::round_bf16;

use super::{QUERY_ROW, ROW, TAIL};

fn mix(index: usize, seed: u32) -> u32 {
    let mut x = (index as u32).wrapping_mul(0x9e37_79b9) ^ seed;
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Model-like BF16: mostly |v| < 0.25 with a heavy tail to 1, signed.
fn real(index: usize, seed: u32) -> u16 {
    let x = mix(index, seed);
    let unit = f32::from((x & 0xffff) as u16) / 65_536.0 - 0.5;
    let scale = if x >> 28 == 0 { 2.0 } else { 0.5 };
    round_bf16(unit * scale)
}

/// Adversarial V: every 97th word is out of FP16's exact range (alternating 65536-scale
/// magnitudes and BF16 subnormal-range values finer than 2^-24), the rest real-shaped.
fn adversarial(index: usize, seed: u32) -> u16 {
    match (index % 97, index / 97 % 6) {
        (0, 0) => 0x4780, // 65536.0 -> FP16 infinity
        (0, 1) => 0xc7c0, // -98304.0
        (0, 2) => 0x3381, // ~6.0e-8 with bits below 2^-24
        (0, 3) => 0x8001, // negative BF16 subnormal
        (0, 4) => 0x7fc0, // canonical quiet NaN
        (0, _) => 0x7f80, // infinity is counted as overflow
        _ => real(index, seed),
    }
}

pub(super) struct Inputs {
    /// `[context + TAIL, 4, 256]` BF16 words.
    pub(super) k: Vec<u16>,
    pub(super) v: Vec<u16>,
}

impl Inputs {
    pub(super) fn new(context: usize, hostile: bool) -> Self {
        let tokens = context + TAIL;
        Self {
            k: (0..tokens * ROW).map(|i| real(i, 311)).collect(),
            v: (0..tokens * ROW)
                .map(|i| {
                    if hostile {
                        adversarial(i, 971)
                    } else {
                        real(i, 971)
                    }
                })
                .collect(),
        }
    }

    /// Prepared queries of tokens `[start, start + rows)`, `[rows, 24, 256]`.
    pub(super) fn query(&self, start: usize, rows: usize) -> Vec<u16> {
        (start * QUERY_ROW..(start + rows) * QUERY_ROW)
            .map(|i| real(i, 17))
            .collect()
    }

    pub(super) fn bytes(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Host count of V words in `[0, tokens)` whose FP16 image does not read back exactly.
    pub(super) fn inexact_v(&self, tokens: usize) -> usize {
        self.v[..tokens * ROW]
            .iter()
            .filter(|&&w| {
                let value = f32::from_bits(u32::from(w) << 16);
                !value.is_finite() || fp16_value(bf16_to_fp16(w)) != f64::from(value)
            })
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_data_is_exact_and_adversarial_data_is_not() {
        let real = Inputs::new(256, false);
        assert_eq!(real.inexact_v(256 + TAIL), 0);
        let hostile = Inputs::new(256, true);
        let expected = (0..(256 + TAIL) * ROW).filter(|i| i % 97 == 0).count();
        assert_eq!(hostile.inexact_v(256 + TAIL), expected);
    }
}
