use super::*;

#[test]
fn signed_levels_and_scale_edges_when_decoded() {
    let magnitudes: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for code in 0..16_u8 {
        let expected = magnitudes[usize::from(code & 7)] * if code < 8 { 1.0 } else { -1.0 };
        assert_eq!(arithmetic::e2m1(code).to_bits(), expected.to_bits());
    }
    for (code, expected) in [
        (0, 0.0),
        (1, 1.0 / 512.0),
        (0x38, 1.0),
        (0x40, 2.0),
        (126, 448.0),
    ] {
        assert_eq!(arithmetic::e4m3(code), expected);
    }
}

#[test]
fn native_coordinates_when_crossing_row_and_group_tiles() {
    let fixtures = [
        (0, 0, 0),
        (31, 3, 499),
        (32, 0, 4),
        (63, 4, 1012),
        (64, 7, 523),
        (127, 7, 1023),
        (128, 0, 4096),
        (129, 5, 4625),
    ];
    let mut native = vec![0; 8192];
    for (index, &(row, group, expected)) in fixtures.iter().enumerate() {
        assert_eq!(scales::offset([row, group, 512]), expected);
        native[expected] = u8::try_from(index + 1).unwrap();
    }
    let logical = native_to_logical([256, 512], &native).unwrap();
    for (index, &(row, group, _)) in fixtures.iter().enumerate() {
        assert_eq!(logical[row * 32 + group], u8::try_from(index + 1).unwrap());
    }
    assert_eq!(logical_to_native([256, 512], &logical).unwrap(), native);
}

#[test]
fn both_branches_round_factor_before_silu_when_near_fp32_tie() {
    let raw = [f32::from_bits(0x3f80_0001); 2];
    let (scaled, _, _) = epilogue(raw, f32::from_bits(0x3f80_0001));
    assert_eq!(scaled.map(f32::to_bits), [0x3f80_0002; 2]);
}

#[test]
fn bf16_rounds_even_when_product_is_a_halfway_value() {
    for (bits, expected) in [
        (0x3f80_8000, 0x3f80),
        (0x3f81_8000, 0x3f82),
        (0xbf81_8000, 0xbf82),
        (0x7fc0_0001, 0x7fc0),
    ] {
        assert_eq!(bf16_rne(f32::from_bits(bits)), expected);
    }
}

#[test]
fn fp32_silu_has_single_bf16_rounding_when_gate_is_fractional() {
    let (scaled, product, rounded) = epilogue([3.0, 6.0], 0.5);
    assert_eq!(scaled, [1.5, 3.0]);
    assert!((product - 3.679_085).abs() < 0.000_002);
    assert_eq!(rounded, 0x406b);
}

#[path = "fixtures.rs"]
mod fixtures;

#[test]
fn cancellation_and_tails_when_three_stage_and_scale_slots_wrap() {
    for rows in [255, 256, 257, 511, 512, 513] {
        let fixture = fixtures::Fixture::new([rows, 64, 512]);
        let output = run(&fixture.input()).unwrap();
        assert_eq!(output.raw, vec![[3.0, 6.0]; rows * 64]);
        assert_eq!(output.absolute, vec![[9.0, 18.0]; rows * 64]);
        assert_eq!(output.bf16, vec![0x406b; rows * 64]);
    }
}

#[test]
fn full_k_extent_when_width_is_5120() {
    let fixture = fixtures::Fixture::new([1, 64, 5120]);
    let output = run(&fixture.input()).unwrap();
    assert_eq!(output.raw, vec![[3.0, 6.0]; 64]);
}

#[test]
fn row_and_channel_identity_when_crossing_token_and_native_scale_boundaries() {
    let [rows, channels, width] = [257, 192, 512];
    let mut activation_codes = vec![0; rows * width / 2];
    let mut activation_scales = vec![0x38; rows * width / 16];
    let mut gate_codes = vec![0; channels * width / 2];
    let mut up_codes = vec![0; channels * width / 2];
    let mut gate_logical = vec![0x38; channels * width / 16];
    let mut up_logical = vec![0x38; channels * width / 16];
    for row in 0..rows {
        let position = (row % 32) * 16;
        activation_codes[row * width / 2 + position / 2] = 2;
        activation_scales[row * width / 16 + position / 16] = if row >= 256 { 0x40 } else { 0x38 };
    }
    for channel in 0..channels {
        for group in 0..32 {
            gate_codes[channel * width / 2 + group * 8] = if channel % 2 == 0 { 2 } else { 10 };
            up_codes[channel * width / 2 + group * 8] = 2;
            gate_logical[channel * 32 + group] = if group % 2 == 0 { 0x38 } else { 0x40 };
            up_logical[channel * 32 + group] = if channel >= 128 { 0x48 } else { 0x38 };
        }
    }
    let gate_scales = logical_to_native([channels, width], &gate_logical).unwrap();
    let up_scales = logical_to_native([channels, width], &up_logical).unwrap();
    let input = Input {
        shape: [rows, channels, width],
        factor: 0.5,
        activation: Matrix {
            codes: &activation_codes,
            scales: &activation_scales,
        },
        gate: Matrix {
            codes: &gate_codes,
            scales: &gate_scales,
        },
        up: Matrix {
            codes: &up_codes,
            scales: &up_scales,
        },
    };
    let output = run(&input).unwrap();
    for row in 0..rows {
        for channel in 0..channels {
            let activation = if row >= 256 { 2.0 } else { 1.0 };
            let gate = activation
                * if row % 2 == 0 { 1.0 } else { 2.0 }
                * if channel % 2 == 0 { 1.0 } else { -1.0 };
            let up = activation * if channel >= 128 { 4.0 } else { 1.0 };
            assert_eq!(output.raw[row * channels + channel], [gate, up]);
        }
    }
}

#[test]
fn rejects_wrong_extents_and_admission_when_constructed() {
    let fixture = fixtures::Fixture::new([1, 64, 512]);
    for shape in [[0, 64, 512], [1, 63, 512], [1, 64, 256], [1, 64, 384]] {
        let mut input = fixture.input();
        input.shape = shape;
        assert!(run(&input).is_err());
    }
    for plane in 0..6 {
        let mut input = fixture.input();
        match plane {
            0 => input.activation.codes = &fixture.activation_codes[1..],
            1 => input.activation.scales = &fixture.activation_scales[1..],
            2 => input.gate.codes = &fixture.gate_codes[1..],
            3 => input.gate.scales = &fixture.gate_scales[1..],
            4 => input.up.codes = &fixture.up_codes[1..],
            5 => input.up.scales = &fixture.up_scales[1..],
            _ => unreachable!(),
        }
        assert!(run(&input).is_err());
    }
    for factor in [0.0, -1.0, f32::INFINITY, f32::NAN] {
        let mut input = fixture.input();
        input.factor = factor;
        assert!(run(&input).is_err());
    }
}
