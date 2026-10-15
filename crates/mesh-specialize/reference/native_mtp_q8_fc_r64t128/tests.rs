use super::{GROUPS, K, N, Parent, arithmetic, run};

#[test]
fn signed_group_result_when_scales_are_negative_and_codes_include_minimum() {
    // Given
    let mut codes = vec![0; K];
    let mut scales = vec![0; GROUPS];
    codes[0] = 0x80;
    codes[32] = 0x7f;
    scales[0] = 0xbc00;
    scales[1] = 0x4000;
    let input = vec![0x3f80; K];
    // When
    let output = arithmetic::row(&codes, &scales, &input).expect("signed fixture");
    // Then
    assert_eq!(output.scalar.to_bits(), 382.0_f32.to_bits());
    assert_eq!(output.mathematical.to_bits(), 382.0_f64.to_bits());
    assert_eq!(arithmetic::round_bf16(output.scalar), 0x43bf);
}

#[test]
fn sequential_groups_when_large_terms_cancel_a_small_neighbor() {
    // Given
    let mut codes = vec![0; K];
    let scales = vec![0x3c00; GROUPS];
    let mut input = vec![0; K];
    for (column, bits) in [(0, 0x4b80), (32, 0x3f80), (64, 0xcb80)] {
        codes[column] = 1;
        input[column] = bits;
    }
    // When
    let output = arithmetic::row(&codes, &scales, &input).expect("cancellation fixture");
    // Then
    assert_eq!(output.scalar.to_bits(), 0.0_f32.to_bits());
    assert_eq!(output.mathematical.to_bits(), 1.0_f64.to_bits());
    assert!(output.bound < 0.001);
}

#[test]
fn group_dot_when_cancellation_occurs_inside_one_group() {
    // Given
    let mut codes = vec![0; K];
    codes[..3].fill(1);
    let mut input = vec![0; K];
    input[..3].copy_from_slice(&[0x4b80, 0x3f80, 0xcb80]);
    let scales = vec![0x3c00; GROUPS];
    // When
    let output = arithmetic::row(&codes, &scales, &input).expect("group fixture");
    // Then
    assert_eq!(output.scalar.to_bits(), 0.0_f32.to_bits());
    assert_eq!(output.mathematical.to_bits(), 1.0_f64.to_bits());
}

#[test]
fn rne_when_final_value_is_an_even_or_odd_bf16_tie() {
    // Given
    let even = 1.0_f32 + 1.0 / 256.0;
    let odd = 1.0_f32 + 3.0 / 256.0;
    let ties = [even, odd, -even, -odd];
    // When
    let rounded = ties.map(arithmetic::round_bf16);
    // Then
    assert_eq!(rounded, [0x3f80, 0x3f82, 0xbf80, 0xbf82]);
}

#[test]
fn fp16_decode_when_signed_zero_or_subnormal_is_supplied() {
    // Given
    let words = [0x8000, 0x0001, 0x8001, 0xbc00];
    // When
    let decoded = words.map(arithmetic::half).map(f32::to_bits);
    // Then
    assert_eq!(
        decoded,
        [0x8000_0000, 0x3380_0000, 0xb380_0000, 0xbf80_0000]
    );
}

#[test]
fn token_major_outputs_when_full_parent_has_127_128_or_129_tokens() {
    // Given
    let mut codes = vec![0; N * K];
    let mut scales = vec![0; N * GROUPS];
    for row in [0, 63, 64, N - 1] {
        codes[row * K + K - 1] = 0x80;
        scales[row * GROUPS + GROUPS - 1] = 0xbc00;
    }
    let parent = Parent::new(&codes, &scales).expect("complete parent");
    for tokens in [127, 128, 129] {
        let mut input = vec![0; tokens * K];
        for token in 0..tokens {
            input[token * K + K - 1] = if token % 2 == 0 { 0x3f80 } else { 0xbf80 };
        }
        // When
        let output = run(&parent, &input, &[N - 1, 64, 63, 0]).expect("tail fixture");
        // Then
        let expected: Vec<_> = (0..tokens)
            .flat_map(|token| [if token % 2 == 0 { 0x4300 } else { 0xc300 }; 4])
            .collect();
        assert_eq!(output.output_bf16, expected);
    }
}

#[test]
fn boundary_rejection_when_planes_inputs_or_rows_are_invalid() {
    // Given
    let codes = vec![0; N * K];
    let scales = vec![0; N * GROUPS];
    let parent = Parent::new(&codes, &scales).expect("complete parent");
    let mut input = vec![0; K];
    // When
    let absent_row = run(&parent, &input, &[N]);
    let repeated_row = run(&parent, &input, &[0, 0]);
    let short_input = run(&parent, &input[..K - 1], &[0]);
    input[0] = 0x7fc1;
    let poisoned_input = run(&parent, &input, &[0]);
    let short_parent = Parent::new(&codes[..codes.len() - 1], &scales);
    // Then
    assert!(absent_row.is_err());
    assert!(repeated_row.is_err());
    assert!(short_input.is_err());
    assert!(poisoned_input.is_err());
    assert!(short_parent.is_err());
}

#[test]
fn scale_rejection_when_full_parent_contains_nonfinite_fp16() {
    // Given
    let codes = vec![0; N * K];
    let mut scales = vec![0; N * GROUPS];
    scales[N * GROUPS - 1] = 0xfc00;
    // When
    let parent = Parent::new(&codes, &scales);
    // Then
    assert!(parent.is_err());
}
