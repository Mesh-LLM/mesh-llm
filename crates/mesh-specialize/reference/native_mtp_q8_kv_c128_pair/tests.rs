use super::{
    K, PARENT_ROWS, Pair, Plane, ROWS, ReferenceError, Request, Validated, arithmetic,
    mismatch_counts, run,
};

fn fixture(tokens: usize) -> (Vec<u8>, Vec<u16>, Vec<u16>) {
    (
        vec![0; PARENT_ROWS * K],
        vec![0x3c00; PARENT_ROWS * (K / 32)],
        vec![0; tokens * K],
    )
}

#[test]
fn parent_offsets_when_decoy_rows_are_live_select_distinct_k_and_v() {
    let (mut codes, mut scales, mut input) = fixture(1);
    for row in [0, 1_024, 6_143, 7_168, 13_311] {
        codes[row * K] = 127;
    }
    codes[6_144 * K] = 0x80;
    codes[13_312 * K + 31] = 0xff;
    scales[6_144 * 160] = 0xb800;
    scales[13_312 * 160] = 0x4000;
    input[0] = 0x3f80;
    input[31] = 0x4000;

    let pair = run(Request {
        codes: &codes,
        scales: &scales,
        input: &input,
    })
    .expect("pair");

    assert_eq!(pair.key.output_bf16[0], 0x4280);
    assert_eq!(pair.value.output_bf16[0], 0xc080);
    assert!(pair.key.output_bf16[1..].iter().all(|word| *word == 0));
    assert!(pair.value.output_bf16[1..].iter().all(|word| *word == 0));
}

#[test]
fn serial_groups_when_large_terms_cancel_preserve_small_middle_loss() {
    let (mut codes, mut scales, mut input) = fixture(1);
    for group in 0..3 {
        codes[6_144 * K + group * 32] = 1;
        input[group * 32] = 0x4000;
    }
    scales[6_144 * 160] = 0x7bff;
    scales[6_144 * 160 + 1] = 0x0001;
    scales[6_144 * 160 + 2] = 0xfbff;
    let request = Validated::try_from(Request {
        codes: &codes,
        scales: &scales,
        input: &input,
    })
    .expect("finite signed scales");

    let dot = arithmetic::row(&request, 6_144, &input).expect("dot");

    assert_eq!(dot.scheduled.to_bits(), 0);
    assert_eq!(dot.mathematical, 2.0_f64.powi(-23));
}

#[test]
fn token_tails_when_last_column_is_live_keep_last_token_and_both_last_rows() {
    let (mut codes, scales, _) = fixture(0);
    codes[(6_144 + ROWS - 1) * K + K - 1] = 3;
    codes[(13_312 + ROWS - 1) * K + K - 1] = 0xfe;
    for tokens in [1, 2, 5, 7, 15, 16, 17, 31, 32, 33, 127, 128, 129] {
        let mut input = vec![0; tokens * K];
        input[(tokens - 1) * K + K - 1] = 0x3f00;
        let request = Validated::try_from(Request {
            codes: &codes,
            scales: &scales,
            input: &input,
        })
        .expect("tail fixture");

        let key = arithmetic::row(&request, 7_167, &input[(tokens - 1) * K..]).expect("key");
        let value = arithmetic::row(&request, 14_335, &input[(tokens - 1) * K..]).expect("value");

        assert_eq!(arithmetic::round_bf16(key.scheduled), 0x3fc0);
        assert_eq!(arithmetic::round_bf16(value.scheduled), 0xbf80);
    }
}

#[test]
fn rne_when_positive_and_negative_ties_have_even_or_odd_upper_words_rounds_even() {
    let values = [0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000];

    let words = values.map(|bits| arithmetic::round_bf16(f32::from_bits(bits)));

    assert_eq!(words, [0x3f80, 0x3f82, 0xbf80, 0xbf82]);
}

#[test]
fn poison_reruns_when_both_repeats_are_identically_wrong_fail_the_oracle() {
    let plane = || Plane {
        scheduled_f32: vec![1.0],
        output_bf16: vec![0x3f80],
        mathematical_f64: vec![1.0],
        absolute_sum_f64: vec![1.0],
    };
    let expected = Pair {
        key: plane(),
        value: plane(),
    };

    let counts = [0x7fc1, 0xdead]
        .map(|poison| mismatch_counts(&expected, &[poison], &[poison]).expect("extents"));

    assert_eq!(counts, [[1, 1], [1, 1]]);
    assert_eq!(mismatch_counts(&expected, &[0x3f80], &[0x4000]), Ok([0, 1]));
}

#[test]
fn validation_when_planes_are_sliced_or_inputs_nonfinite_rejects_them() {
    let (codes, scales, mut input) = fixture(1);
    assert!(matches!(
        Validated::try_from(Request {
            codes: &codes[K..],
            scales: &scales,
            input: &input
        }),
        Err(ReferenceError::ParentExtent)
    ));
    input[0] = 0x7f80;

    let result = Validated::try_from(Request {
        codes: &codes,
        scales: &scales,
        input: &input,
    });

    assert!(matches!(result, Err(ReferenceError::ActivationDomain)));
}

#[test]
fn c128_geometry_when_tokens_end_inside_a_cta_writes_each_live_word_once() {
    for tokens in [0_usize, 1, 2, 5, 7, 15, 16, 17, 31, 32, 33, 127, 128, 129] {
        let mut visits = vec![0_u8; tokens * ROWS];

        for window in 0..tokens.div_ceil(128) {
            for row_tile in 0..64 {
                for thread in 0..256 {
                    let lane = thread % 32;
                    let warp = thread / 32;
                    for fragment in 0..2 {
                        for index in 0..4 {
                            let token = window * 128
                                + warp * 16
                                + fragment * 8
                                + (lane % 4) * 2
                                + index % 2;
                            let row = row_tile * 16 + lane / 4 + (index / 2) * 8;
                            if token < tokens {
                                visits[token * ROWS + row] += 1;
                            }
                        }
                    }
                }
            }
        }

        assert!(visits.iter().all(|count| *count == 1), "T={tokens}");
    }
}
