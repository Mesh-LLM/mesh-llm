use super::*;
use crate::entry_reference::round_bf16;

struct Fixture {
    shape: Shape,
    q: Vec<u16>,
    k: Vec<u8>,
    v: Vec<u8>,
    ks: Vec<u16>,
    vs: Vec<u16>,
}

impl Fixture {
    fn uniform(rows: usize, past: usize) -> Self {
        let capacity = past + rows + 17;
        let shape = Shape {
            rows,
            past,
            capacity,
            scale: 0.0625,
        };
        let mut fixture = Self {
            shape,
            q: vec![0; rows * 24 * 256],
            k: vec![0x7f; capacity * 4 * 256],
            v: vec![0xff; capacity * 4 * 256],
            ks: vec![0x7c00; capacity * 4],
            vs: vec![0; capacity * 4],
        };
        for token in 0..past + rows {
            for head in 0..4 {
                let index = token * 4 + head;
                fixture.ks[index] = 0x3c00;
                fixture.vs[index] = 0x3c00;
                fixture.k[index * 256..(index + 1) * 256].fill(0);
                let code = [0x38, 0x40, 0x48, 0x50][head];
                fixture.v[index * 256..(index + 1) * 256].fill(if token % 2 == 0 {
                    code
                } else {
                    code | 0x80
                });
            }
        }
        fixture
    }

    fn input(&self) -> Inputs<'_> {
        Inputs {
            q: &self.q,
            k: &self.k,
            v: &self.v,
            k_scale: &self.ks,
            v_scale: &self.vs,
        }
    }
}

#[test]
fn causal_gqa_means_when_all_verify_rows_cross_tile_boundaries() {
    for rows in 2..=8 {
        for past in [1, 23, 31, 32, 63, 65] {
            let fixture = Fixture::uniform(rows, past);
            let result = run(fixture.input(), fixture.shape).unwrap();
            for row in 0..rows {
                let count = past + row + 1;
                for head in 0..24 {
                    let magnitude = [1.0, 2.0, 4.0, 8.0][head / 6];
                    let expected = if count % 2 == 0 {
                        0.0
                    } else {
                        magnitude / count as f32
                    };
                    for channel in 0..256 {
                        let actual = result.unrounded[(row * 24 + head) * 256 + channel];
                        assert!((actual - expected).abs() <= 1.0e-7);
                    }
                }
            }
        }
    }
}

#[test]
fn staging_preserves_frozen_codec_when_codes_and_scales_are_extreme() {
    let mut fixture = Fixture::uniform(8, 1);
    let scales = [1, 0x03ff, 0x0400, 0x3555, 0x3c00, 0x7bff];
    for row in 0..36 {
        fixture.ks[row] = scales[row % scales.len()];
        fixture.vs[row] = scales[(row + 1) % scales.len()];
        for code in 0..256 {
            let finite = if code & 127 == 127 {
                0
            } else {
                u8::try_from(code).unwrap()
            };
            fixture.k[row * 256 + code] = finite;
            fixture.v[row * 256 + code] = finite;
        }
    }
    let staged = stage(fixture.input(), fixture.shape).unwrap();
    for row in 0..36 {
        for code in 0..256 {
            let byte = fixture.k[row * 256 + code];
            let exponent = i32::from((byte & 127) >> 3);
            let fraction = f64::from(byte & 7);
            let magnitude = if exponent == 0 {
                fraction / 512.0
            } else {
                (8.0 + fraction) * 2.0_f64.powi(exponent - 10)
            };
            let value = if byte & 128 == 0 {
                magnitude
            } else {
                -magnitude
            };
            for (scale_bits, actual) in [
                (fixture.ks[row], staged.k[row * 256 + code]),
                (fixture.vs[row], staged.v[row * 256 + code]),
            ] {
                let exp = i32::from((scale_bits >> 10) & 31);
                let frac = f64::from(scale_bits & 1023);
                let scale = if exp == 0 {
                    frac * 2.0_f64.powi(-24)
                } else {
                    (1024.0 + frac) * 2.0_f64.powi(exp - 25)
                };
                assert_eq!(actual, round_bf16((value * scale) as f32));
            }
        }
    }
}

#[test]
fn oracle_rejects_invalid_prefix_when_tail_poison_is_ignored() {
    let mut fixture = Fixture::uniform(2, 31);
    assert!(run(fixture.input(), fixture.shape).is_ok());
    fixture.k[0] = 0x7f;
    assert!(run(fixture.input(), fixture.shape).is_err());
    fixture.k[0] = 0;
    fixture.vs[0] = 0;
    assert!(run(fixture.input(), fixture.shape).is_err());
}

#[test]
fn established_gates_reject_error_and_wrong_bf16_rounding() {
    let fixture = Fixture::uniform(3, 32);
    let expected = run(fixture.input(), fixture.shape).unwrap();
    assert_eq!(
        compare(&expected.unrounded, &expected.output, &expected).unwrap()["all_passed"],
        true
    );
    let mut raw = expected.unrounded.clone();
    raw[0] += 0.01;
    assert_eq!(
        compare(&raw, &expected.output, &expected).unwrap()["all_passed"],
        false
    );
    let mut bits = expected.output.clone();
    bits[1] ^= 1;
    assert_eq!(
        compare(&expected.unrounded, &bits, &expected).unwrap()["all_passed"],
        false
    );
}

#[test]
fn partial_coverage_rejects_poison_when_every_record_must_be_written() {
    let shape = Shape {
        rows: 8,
        past: 25,
        capacity: 64,
        scale: 0.0625,
    };
    let slots = 85;
    let mut partial = vec![f32::NAN; shape.rows * 24 * slots * 258];
    assert!(validate_partial(&partial, shape, slots).is_err());
    for row in 0..shape.rows {
        for head in 0..24 {
            for slot in 0..slots {
                let start = ((row * 24 + head) * slots + slot) * 258;
                partial[start..start + 258].fill(0.0);
                let visible = slot == 0 || (slot == 1 && row == 7);
                partial[start] = if visible { 0.0 } else { f32::NEG_INFINITY };
                partial[start + 1] = if visible { 1.0 } else { 0.0 };
            }
        }
    }
    assert!(validate_partial(&partial, shape, slots).is_ok());
    for item in [0, 1, 2, 257] {
        let mut poisoned = partial.clone();
        poisoned[item] = f32::NAN;
        assert!(validate_partial(&poisoned, shape, slots).is_err());
        poisoned = partial.clone();
        poisoned[2 * 258 + item] = f32::NAN;
        assert!(validate_partial(&poisoned, shape, slots).is_err());
    }
}

#[test]
fn logical_softmax_uses_scaled_complete_dot_when_scores_are_nonuniform() {
    let mut fixture = Fixture::uniform(2, 1);
    fixture.q.fill(round_bf16(1.0));
    fixture.k.fill(0);
    fixture.v.fill(0);
    for token in 0..3 {
        for head in 0..4 {
            let start = (token * 4 + head) * 256;
            fixture.k[start] = [0, 0x38, 0xb8][token];
            fixture.v[start..start + 256].fill([0x38, 0x40, 0x48][token]);
        }
    }
    let result = run(fixture.input(), fixture.shape).unwrap();
    for row in 0..2 {
        let scores = [0.0_f64, 0.0625, -0.0625];
        let weights: Vec<f64> = scores[..row + 2].iter().map(|score| score.exp()).collect();
        let denominator: f64 = weights.iter().sum();
        let expected: f64 = weights
            .iter()
            .zip([1.0, 2.0, 4.0])
            .map(|(weight, value)| weight * value)
            .sum::<f64>()
            / denominator;
        assert!(
            result.unrounded[row * 24 * 256..(row + 1) * 24 * 256]
                .iter()
                .all(|actual| (f64::from(*actual) - expected).abs() < 1.0e-6)
        );
    }
}
