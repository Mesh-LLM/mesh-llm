use super::{Error, Inputs, K, codec, exact, fixtures, oracle};

#[test]
fn signed_scales_match_oracle_when_final_phase_and_n_tails_are_present() {
    // Given: the last column alone contributes, including odd warp/CTA tails.
    for n in [1, 2, 3, 15, 16, 17, 31, 32, 33, 65] {
        let fixture = fixtures::signed_tail(n);
        // When: evaluate the specified FP32 schedule.
        let result = exact(fixture.inputs()).unwrap();
        // Then: independently known signed results and the FP64 oracle agree.
        let expected: Vec<_> = (0..n)
            .map(|row| [0x4020, 0x3fc0, 0x3f00, 0x3f00][row % 4])
            .collect();
        assert_eq!(result.bf16, expected);
        assert_eq!(result.bf16, oracle(fixture.inputs()).unwrap());
    }
}

#[test]
fn exact_schedule_preserves_loss_when_same_chain_cancels_across_four_phases() {
    // Given: 2^24, 1, -2^24, 1 enter one chain in consecutive phases.
    let fixture = fixtures::cancellation();
    // When: run the schedule independently of the device load batching.
    let result = exact(fixture.inputs()).unwrap();
    // Then: FP32 retains 1; the independent FP64 dot retains 2.
    assert_eq!(result.totals[0].to_bits(), 1.0_f32.to_bits());
    assert_eq!(result.bf16, [0x3f80]);
    assert_eq!(oracle(fixture.inputs()).unwrap(), [0x4000]);
}

#[test]
fn residual_add_rounds_once_when_even_and_odd_bf16_ties_are_reached() {
    // Given: dots 1+1/128, 1+3/128, 1+1/256; residuals +1,+1,-1.
    let fixture = fixtures::residual_rounding();
    // When: perform the fused residual epilogue.
    let result = exact(fixture.inputs()).unwrap();
    // Then: ties choose even, and projection-first BF16 rounding would lose row 2.
    assert_eq!(result.bf16, [0x4000, 0x4002, 0x3b80]);
    assert_eq!(result.bf16, oracle(fixture.inputs()).unwrap());
    let prematurely_rounded = codec::bf16(codec::round_bf16(result.totals[2])) - 1.0;
    assert_ne!(codec::round_bf16(prematurely_rounded), result.bf16[2]);
}

#[test]
fn fused_epilogue_retains_product_error_when_residual_cancels_rounded_product() {
    // Given: dot 1+2^-17, scale 1+2^-7, and residual -1.
    let mut fixture = fixtures::residual_rounding();
    fixture.input[2] = 0x3b80;
    fixture.scale[2] = 0x3f81;
    // When: finish with a single FP32 FMA.
    let result = exact(fixture.inputs()).unwrap();
    // Then: cancellation exposes the half-ULP lost by separate FP32 mul/add.
    assert_eq!(
        result.fused[2].to_bits(),
        (131201.0_f32 / 16777216.0).to_bits()
    );
    let product = result.totals[2] * codec::bf16(fixture.scale[2]);
    assert_ne!(result.fused[2].to_bits(), (product - 1.0).to_bits());
    assert_eq!(result.bf16, oracle(fixture.inputs()).unwrap());
}

#[test]
fn logical_codec_handles_signed_zero_subnormals_and_finite_extremes() {
    // Given: independently represented E4M3 endpoints and signed zeros.
    let codes = [0, 0x80, 1, 0x81, 0x7e, 0xfe];
    // When: decode without device FP8 conversion instructions.
    let decoded = codes.map(codec::e4m3).map(f32::to_bits);
    // Then: signs, smallest subnormal, and maximum finite values are exact.
    assert_eq!(
        decoded,
        [0.0_f32, -0.0, 1.0 / 512.0, -1.0 / 512.0, 448.0, -448.0].map(f32::to_bits)
    );
}

#[test]
fn reference_rejects_wrong_static_width_before_any_arithmetic() {
    // Given: an otherwise valid fixture with K6144 instead of K17408.
    let fixture = fixtures::signed_tail(1);
    let inputs = Inputs {
        input: &fixture.input[..6144],
        ..fixture.inputs()
    };
    // When: cross the reference boundary.
    let result = exact(inputs);
    // Then: shape rejection precedes indexing or decoding.
    assert_eq!(result.unwrap_err(), Error::Shape);
}

#[test]
fn reference_rejects_nonfinite_operands_at_the_boundary() {
    // Given: NaN E4M3 code at the last in-range address.
    let mut fixture = fixtures::signed_tail(1);
    fixture.weight[K - 1] = 0xff;
    // When: cross the reference boundary.
    let result = exact(fixture.inputs());
    // Then: no arithmetic model silently accepts NaN codes.
    assert_eq!(result.unwrap_err(), Error::Nonfinite);
}
