use super::*;

#[test]
fn every_prefix_matches_serial_m1_and_preserves_persisted_bits() {
    // Given fixed full windows, when evaluating each prefix, then match serial M1.
    for case in CASES {
        let (input, weights, old) = fixture(case, 5, 65);
        for prefix in 1..=5 {
            let result = run(&input[..prefix * 65], &weights, &old, prefix, 65).unwrap();
            let mut history = old.clone();
            for row in 0..prefix {
                let one = run(&input[row * 65..(row + 1) * 65], &weights, &history, 1, 65).unwrap();
                assert_eq!(
                    result.convolution[row * 65..(row + 1) * 65]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    one.convolution
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                history = one.history;
            }
            assert_eq!(result.history, history);
            assert_eq!(
                result.record,
                input[..prefix * 65]
                    .iter()
                    .copied()
                    .map(round_bf16)
                    .collect::<Vec<_>>()
            );
            for i in 0..result.convolution.len() {
                assert!(
                    (f64::from(result.convolution[i]) - result.wide[i]).abs()
                        <= 1e-6 + 2e-6 * result.absolute_sums[i]
                );
            }
        }
    }
}

#[test]
fn older_lowbits_are_discarded_but_current_lowbits_survive() {
    // Given non-BF16 raw projections, when convolving, then only older taps round.
    for rows in 1..=5 {
        let (input, weights, old) = fixture("lowbits", rows, 1);
        let got = run(&input, &weights, &old, rows, 1).unwrap();
        let wrong = fp32_window(&input, &weights, &old, rows, 1);
        if rows > 1 {
            assert_ne!(got.convolution[1].to_bits(), wrong[1].to_bits());
        }
        let current = run(&input, &[0, 0, 0, 0x3f80], &old, rows, 1).unwrap();
        assert_eq!(
            current
                .convolution
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            input.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn current_tap_is_fused_and_signed_zero_history_is_bit_exact() {
    // Given cancellation below product rounding, when using tap 3, then retain FMA residual.
    let x = f32::from_bits(0x3f80_0001);
    let w = 1.0078125_f32;
    let got = run(
        &[x],
        &[0, 0, round_bf16(-w), round_bf16(w)],
        &[0, 0, 0x3f80],
        1,
        1,
    )
    .unwrap();
    assert_eq!(got.convolution[0].to_bits(), w.mul_add(x, -w).to_bits());
    assert_ne!(
        got.convolution[0].to_bits(),
        (std::hint::black_box(w * x) - w).to_bits()
    );
    let zero = run(&[-0.0], &[0x3f80; 4], &[0x8000; 3], 1, 1).unwrap();
    assert_eq!(zero.record, [0x8000]);
    assert_eq!(zero.history, [0x8000; 3]);
}

#[test]
fn unused_suffix_cannot_change_prefix_convolution_or_fold_history() {
    // Given a full record window, when folding any prefix, then ignore its suffix.
    let (input, weights, old) = fixture("random", 5, 3);
    let full = run(&input, &weights, &old, 5, 3).unwrap();
    let joined: Vec<_> = old.iter().chain(&full.record).copied().collect();
    for prefix in 1..=5 {
        let short = run(&input[..prefix * 3], &weights, &old, prefix, 3).unwrap();
        assert_eq!(short.history, joined[prefix * 3..(prefix + 3) * 3]);
        assert_eq!(
            short
                .convolution
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            full.convolution[..prefix * 3]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        let mut changed = input.clone();
        changed[prefix * 3..].fill(1e20);
        let changed = run(&changed, &weights, &old, 5, 3).unwrap();
        assert_eq!(
            short
                .convolution
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            changed.convolution[..prefix * 3]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn rejects_bad_shapes_nonfinite_and_persistence_overflow() {
    // Given unsupported operands, when invoking the oracle, then fail before indexing.
    for rows in [0, 6, usize::MAX] {
        assert!(run(&[], &[], &[], rows, 1).is_err());
    }
    assert!(run(&[0.0], &[0; 4], &[0; 3], 2, 1).is_err());
    for value in [f32::NAN, f32::INFINITY, f32::MAX] {
        assert!(run(&[value], &[0; 4], &[0; 3], 1, 1).is_err());
    }
}
