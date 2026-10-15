use super::{Matrix, arithmetic, run};

#[test]
fn signed_dense_dot_when_k_covers_every_four_phase_remainder() {
    // Given
    for phases in 1..=8 {
        let input: Vec<u16> = (0..phases * 256)
            .map(|index| if index % 2 == 0 { 0x4000 } else { 0xbf80 })
            .collect();
        let weights: Vec<u8> = (0..input.len())
            .map(|index| if index % 2 == 0 { 0xb8 } else { 0x40 })
            .collect();
        // When
        let outputs = run(
            &input,
            [
                Matrix {
                    weights: &weights,
                    scales: &[0x3f00],
                },
                Matrix {
                    weights: &weights,
                    scales: &[0xbf80],
                },
            ],
        )
        .unwrap();
        // Then
        let magnitude = f32::from(u16::try_from(input.len()).unwrap());
        assert_eq!(
            outputs[0].unrounded_fp32[0].to_bits(),
            (-magnitude).to_bits()
        );
        assert_eq!(
            outputs[1].unrounded_fp32[0].to_bits(),
            (2.0 * magnitude).to_bits()
        );
    }
}

#[test]
fn signed_outputs_when_both_matrices_have_tail_rows_and_distinct_scales() {
    // Given
    let input = vec![0x3f80; 768];
    let weights0 = vec![0x38; 17 * input.len()];
    let weights1 = vec![0xb8; 19 * input.len()];
    let scales0: Vec<u16> = (0..17)
        .map(|row| if row % 2 == 0 { 0x3f00 } else { 0xbf00 })
        .collect();
    let scales1: Vec<u16> = (0..19)
        .map(|row| if row % 2 == 0 { 0x4000 } else { 0xc000 })
        .collect();
    // When
    let outputs = run(
        &input,
        [
            Matrix {
                weights: &weights0,
                scales: &scales0,
            },
            Matrix {
                weights: &weights1,
                scales: &scales1,
            },
        ],
    )
    .unwrap();
    // Then
    for (matrix, output) in outputs.iter().enumerate() {
        assert_eq!(output.output_bf16.len(), [17, 19][matrix]);
        for (row, &value) in output.unrounded_fp32.iter().enumerate() {
            let expected: f32 = match (matrix, row % 2) {
                (0, 0) => 384.0,
                (0, _) => -384.0,
                (1, 0) => -1536.0,
                (1, _) => 1536.0,
                _ => unreachable!(),
            };
            assert_eq!(value.to_bits(), expected.to_bits());
            assert_eq!(output.output_bf16[row], arithmetic::round_bf16(expected));
        }
    }
}

#[test]
fn chain_order_retains_baseline_loss_when_products_cancel_across_phases() {
    // Given
    let mut input = vec![0; 1792];
    for (index, value) in [(0, 0x4b80), (256, 0x3f80), (512, 0xcb80), (768, 0x3f80)] {
        input[index] = value;
    }
    let weights0 = vec![0x38; input.len()];
    let weights1 = vec![0xb8; input.len()];
    // When
    let outputs = run(
        &input,
        [
            Matrix {
                weights: &weights0,
                scales: [0x3f80].as_slice(),
            },
            Matrix {
                weights: &weights1,
                scales: [0xc000].as_slice(),
            },
        ],
    )
    .unwrap();
    // Then
    assert_eq!(outputs[0].unrounded_fp32[0].to_bits(), 1.0_f32.to_bits());
    assert_eq!(outputs[1].unrounded_fp32[0].to_bits(), 2.0_f32.to_bits());
    assert_eq!(outputs[0].oracle_fp64[0].to_bits(), 2.0_f64.to_bits());
    assert_eq!(outputs[1].oracle_fp64[0].to_bits(), 4.0_f64.to_bits());
}

#[test]
fn signed_zero_when_scale_sign_changes() {
    // Given
    let input = vec![0x3f80; 256];
    let weights = vec![0x38; 256];
    // When
    let outputs = run(
        &input,
        [
            Matrix {
                weights: &weights,
                scales: [0].as_slice(),
            },
            Matrix {
                weights: &weights,
                scales: [0x8000].as_slice(),
            },
        ],
    )
    .unwrap();
    // Then
    assert_eq!(outputs[0].unrounded_fp32[0].to_bits(), 0);
    assert_eq!(outputs[1].unrounded_fp32[0].to_bits(), 0x8000_0000);
    assert_eq!(outputs[0].output_bf16, [0]);
    assert_eq!(outputs[1].output_bf16, [0x8000]);
}

#[test]
fn nearest_even_when_scaled_total_is_bf16_midpoint() {
    // Given
    let mut input = vec![0; 256];
    input[0] = 0x3f80;
    input[1] = 0x3b80;
    let weights0 = vec![0x38; 256];
    let mut weights1 = weights0.clone();
    weights1[1] = 0x44;
    // When
    let outputs = run(
        &input,
        [
            Matrix {
                weights: &weights0,
                scales: [0x3f80].as_slice(),
            },
            Matrix {
                weights: &weights1,
                scales: [0x3f80].as_slice(),
            },
        ],
    )
    .unwrap();
    // Then
    assert_eq!(outputs[0].unrounded_fp32[0].to_bits(), 0x3f80_8000);
    assert_eq!(outputs[1].unrounded_fp32[0].to_bits(), 0x3f81_8000);
    assert_eq!(outputs[0].output_bf16, [0x3f80]);
    assert_eq!(outputs[1].output_bf16, [0x3f82]);
}

#[test]
fn rejects_invalid_input_when_second_matrix_contains_nan() {
    // Given
    let input = vec![0x3f80; 256];
    let weights0 = vec![0x38; 256];
    let weights1 = vec![0xff; 256];
    // When
    let result = run(
        &input,
        [
            Matrix {
                weights: &weights0,
                scales: [0x3f80].as_slice(),
            },
            Matrix {
                weights: &weights1,
                scales: [0x3f80].as_slice(),
            },
        ],
    );
    // Then
    assert!(result.is_err());
}
