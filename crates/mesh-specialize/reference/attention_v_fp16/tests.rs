use super::{bf16_to_fp16, cache, fixtures, fp16_value, prompt};

#[path = "../../kernels/nvptx/attention_v_fp16_class.rs"]
mod device_class;

#[test]
fn all_bf16_words_match_the_device_conversion_classes() {
    let mut counts = [0_u32; 4];
    for bits in 0..=u16::MAX {
        let value = f32::from_bits(u32::from(bits) << 16);
        let rounded = fp16_value(bf16_to_fp16(bits));
        let expected = if value.is_nan() {
            Some(device_class::NAN)
        } else if rounded.is_infinite() {
            Some(device_class::OVERFLOW)
        } else if rounded.to_bits() != f64::from(value).to_bits() {
            assert!(value.abs() < 2.0_f32.powi(-14));
            Some(device_class::SUBNORMAL)
        } else {
            None
        };
        let actual = device_class::classify(bits, (rounded as f32).to_bits());
        assert_eq!(actual, expected, "{bits:#06x}");
        counts[actual.unwrap_or(3)] += 1;
    }
    assert_eq!(counts.iter().sum::<u32>(), 65_536);
    assert_eq!(counts[device_class::NAN], 254);
    assert_eq!(counts[3], 8704);
}

#[test]
fn conversion_matches_literal_expectations_when_signed_and_at_rounding_boundaries() {
    for case in fixtures::CONVERSIONS {
        let actual = bf16_to_fp16(case.bf16);
        assert_eq!(actual, case.fp16, "{}: {:04x}", case.label, case.bf16);
    }
}

#[test]
fn conversion_keeps_exact_values_when_bf16_is_in_half_normal_range() {
    for magnitude in 0x3880_u16..=0x477f {
        for sign in [0, 0x8000] {
            let source = magnitude | sign;
            let actual = fp16_value(bf16_to_fp16(source));
            let expected = f64::from(f32::from_bits(u32::from(source) << 16));
            assert_eq!(actual.to_bits(), expected.to_bits(), "{source:04x}");
        }
    }
}

#[test]
fn conversion_preserves_nan_class_when_source_is_nan() {
    for fraction in 1..=127 {
        for sign in [0, 0x8000] {
            let actual = bf16_to_fp16(sign | 0x7f80 | fraction);
            assert!(fp16_value(actual).is_nan());
            assert_ne!(actual & 0x0200, 0);
        }
    }
}

#[test]
fn append_matches_literal_cache_image_when_past_rows_and_launch_tails_vary() {
    for &shape in fixtures::APPEND_SHAPES {
        let fixture = fixtures::append_fixture(shape).unwrap();
        let mut actual = fixture.initial;

        cache::append(shape, (&fixture.keys, &fixture.values), &mut actual).unwrap();

        assert_eq!(actual, fixture.expected, "{shape:?}");
    }
}

#[test]
fn append_rejects_overrun_before_mutation_when_past_reaches_capacity() {
    let fixture = fixtures::append_fixture(fixtures::APPEND_SHAPES[0]).unwrap();
    let mut actual = fixture.initial.clone();
    let shape = cache::AppendShape {
        past: fixture.shape.capacity,
        ..fixture.shape
    };

    let result = cache::append(shape, (&fixture.keys, &fixture.values), &mut actual);

    assert!(result.is_err());
    assert_eq!(actual, fixture.initial);
}

#[test]
fn prompt_observes_causal_prefix_and_gqa_when_unused_rows_are_poisoned() {
    for &shape in prompt::SHAPES {
        let query = vec![0; shape.rows * 6144];
        let mut keys = vec![0x7fc0; shape.capacity * 1024];
        let mut values = vec![0x7e00; shape.capacity * 1024];
        keys[..(shape.past + shape.rows) * 1024].fill(0);
        for token in 0..shape.past + shape.rows {
            for head in 0..4 {
                for channel in 0..256 {
                    let magnitude = [0x3c00, 0x4000, 0x4200, 0x4400][head];
                    let sign = if (token + channel) % 2 == 0 {
                        0
                    } else {
                        0x8000
                    };
                    values[(token * 4 + head) * 256 + channel] = magnitude | sign;
                }
            }
        }
        let input = prompt::Input {
            query_bf16: &query,
            keys_bf16: &keys,
            values_fp16: &values,
        };
        for row in [0, shape.rows - 1] {
            for head in [0, 5, 6, 11, 12, 17, 18, 23] {
                for channel in [0, 1, 255] {
                    let count = shape.past + row + 1;
                    let numerator = if count % 2 == 0 {
                        0.0
                    } else {
                        f64::from(u32::try_from(head / 6 + 1).unwrap())
                    };
                    let expected = numerator / f64::from(u32::try_from(count).unwrap())
                        * if channel % 2 == 0 { 1.0 } else { -1.0 };

                    let actual =
                        prompt::channel(&input, shape, prompt::Coordinate { row, head, channel })
                            .unwrap();

                    assert!((actual - expected).abs() < 1.0e-14);
                }
            }
        }
    }
}

#[test]
fn prompt_uses_bf16_qk_when_two_scores_are_distinct() {
    let shape = prompt::Shape {
        rows: 1,
        past: 1,
        capacity: 3,
    };
    let mut query = vec![0; 6144];
    let mut keys = vec![0; 3072];
    let mut values = vec![0; 3072];
    query[0] = 0x4080;
    keys[1024] = 0x4080;
    values[0] = 0x3c00;
    values[1024] = 0xc000;
    keys[2048..].fill(0x7fc0);
    values[2048..].fill(0x7e00);
    let input = prompt::Input {
        query_bf16: &query,
        keys_bf16: &keys,
        values_fp16: &values,
    };

    let actual = prompt::channel(
        &input,
        shape,
        prompt::Coordinate {
            row: 0,
            head: 0,
            channel: 0,
        },
    )
    .unwrap();

    let expected = (1.0 - 2.0 * std::f64::consts::E) / (1.0 + std::f64::consts::E);
    assert!((actual - expected).abs() < 1.0e-14);
}

#[test]
fn prompt_preserves_subnormal_v_when_only_one_key_is_visible() {
    let shape = prompt::Shape {
        rows: 1,
        past: 0,
        capacity: 1,
    };
    let query = vec![0; 6144];
    let keys = vec![0; 1024];
    let values = vec![0x8001; 1024];
    let input = prompt::Input {
        query_bf16: &query,
        keys_bf16: &keys,
        values_fp16: &values,
    };

    let actual = prompt::channel(
        &input,
        shape,
        prompt::Coordinate {
            row: 0,
            head: 23,
            channel: 255,
        },
    )
    .unwrap();

    assert_eq!(actual.to_bits(), (-2.0_f64.powi(-24)).to_bits());
}

/// `MESH_SPECIALIZE_KV_V_FP16` guard predicate, over every BF16 word: the FP16 word reads
/// back as the identical FP32 bits iff the value is zero, infinite, |v| in [2^-24, 65280]
/// with bits FP16 can hold (all normals below 65536, subnormal-range values that are
/// multiples of 2^-24). Everything else (|v| >= 65536 finite, finer subnormals, NaN) is
/// counted by the guarded append. -0 keeps its sign.
#[test]
fn readback_is_exact_exactly_inside_the_fp16_lattice() {
    let mut exact = 0_u32;
    for bits in 0..=u16::MAX {
        let value = f32::from_bits(u32::from(bits) << 16);
        let half = bf16_to_fp16(bits);
        let back = fp16_value(half);
        let same = !value.is_nan() && back.to_bits() == f64::from(value).to_bits();
        let magnitude = f64::from(value.abs());
        let representable = value.is_infinite()
            || magnitude == 0.0
            || (magnitude <= 65_504.0 && (magnitude * 2.0_f64.powi(24)).fract() == 0.0);
        assert_eq!(same, representable, "{bits:#06x}");
        exact += u32::from(same);
    }
    // Per sign: 30 binades [2^-14, 2^16) x 128 normals, plus BF16 values in [2^-24, 2^-14)
    // whose 8 significant bits fit the FP16 subnormal step: 2^k in binade 2^(k-24), k=0..9.
    let subnormal: u32 = (0..10).map(|k| 1_u32 << k.min(7)).sum();
    assert_eq!(exact, 4 + 2 * (30 * 128 + subnormal));
}
