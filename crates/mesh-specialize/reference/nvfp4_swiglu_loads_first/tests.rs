use super::{Error, Input, Matrix, oracle, run};

#[test]
fn signed_weights_and_scales_preserve_gate_up_when_channels_cross_native_tiles() {
    let width = 64;
    let channels = 129;
    let activation = vec![0x3f80; width];
    let gate_codes = vec![0x22; channels * width / 2];
    let up_codes = vec![0xbb; channels * width / 2];
    let gate_scales = vec![0xb8; 256 * width / 16];
    let up_scales = vec![0x30; 256 * width / 16];
    let input = Input {
        activation: &activation,
        gate: Matrix {
            codes: &gate_codes,
            scales: &gate_scales,
            inverse: 0.5,
        },
        up: Matrix {
            codes: &up_codes,
            scales: &up_scales,
            inverse: 0.25,
        },
        channels,
        width,
    };

    let output = run(&input).unwrap();

    assert_eq!(output.len(), channels);
    for channel in output {
        assert_eq!(channel.gate_fp32.to_bits(), (-32.0_f32).to_bits());
        assert_eq!(channel.up_fp32.to_bits(), (-12.0_f32).to_bits());
    }
}

#[test]
fn cancellation_preserves_phase_chain_order_when_large_values_cancel() {
    let width = 1088;
    let mut activation = vec![0; width];
    activation[0] = 0x4b80;
    activation[512] = 0x3f80;
    activation[1024] = 0xcb80;
    let codes = vec![0x22; width / 2];
    let scales = vec![0x38; 128 * width / 16];
    let matrix = Matrix {
        codes: &codes,
        scales: &scales,
        inverse: 1.0,
    };
    let input = Input {
        activation: &activation,
        gate: matrix,
        up: matrix,
        channels: 1,
        width,
    };

    let output = run(&input).unwrap();

    assert_eq!(output[0].gate_fp32.to_bits(), 0.0_f32.to_bits());
    assert_eq!(output[0].gate_fp64.to_bits(), 1.0_f64.to_bits());
}

#[test]
fn tail_contributes_when_width_has_partial_phase_or_static_k() {
    for width in [64, 448, 512, 576, 960, 1024, 1088, 1536, 5120, 5184, 32768] {
        let mut activation = vec![0; width];
        activation[width - 1] = 0x3f80;
        let scales = vec![0x38; 128 * width / 16];
        let codes = vec![0x22; 9 * width / 2];
        let matrix = Matrix {
            codes: &codes,
            scales: &scales,
            inverse: 1.0,
        };
        let input = Input {
            activation: &activation,
            gate: matrix,
            up: matrix,
            channels: 9,
            width,
        };

        let output = run(&input).unwrap();

        for channel in output {
            assert_eq!(channel.gate_fp32.to_bits(), 1.0_f32.to_bits(), "K={width}");
        }
    }
}

#[test]
fn native_scale_tiles_select_distinct_rows_when_channel_crosses_32_and_128() {
    let width = 576;
    let channels = 129;
    let mut activation = vec![0; width];
    activation[575] = 0x3f80;
    let codes = vec![0x22; channels * width / 2];
    let mut scales = vec![0; 256 * width / 16];
    let offsets = [(0, 4099), (31, 4595), (32, 4103), (127, 4607), (128, 8707)];
    for (_, offset) in offsets {
        scales[offset] = 0xb8;
    }
    let matrix = Matrix {
        codes: &codes,
        scales: &scales,
        inverse: 1.0,
    };
    let input = Input {
        activation: &activation,
        gate: matrix,
        up: matrix,
        channels,
        width,
    };

    let output = run(&input).unwrap();

    for (channel, result) in output.iter().enumerate() {
        let expected: f32 = if offsets.iter().any(|&(row, _)| row == channel) {
            -1.0
        } else {
            0.0
        };
        assert_eq!(
            result.gate_fp32.to_bits(),
            expected.to_bits(),
            "row={channel}"
        );
    }
}

#[test]
fn finite_e4m3_decodes_when_sign_subnormal_and_maximum_are_present() {
    let cases = [
        (0x01, 1.0_f32 / 512.0),
        (0x81, -1.0 / 512.0),
        (0x38, 1.0),
        (0xb8, -1.0),
        (0x7e, 448.0),
        (0xfe, -448.0),
    ];

    let output = cases.map(|(code, _)| oracle::scale(code).to_bits());

    assert_eq!(output, cases.map(|(_, value)| value.to_bits()));
}

#[test]
fn rejects_invalid_width_when_not_multiple_of_64() {
    let matrix = Matrix {
        codes: [].as_slice(),
        scales: [].as_slice(),
        inverse: 1.0,
    };
    let input = Input {
        activation: [].as_slice(),
        gate: matrix,
        up: matrix,
        channels: 1,
        width: 80,
    };

    let output = run(&input);

    assert_eq!(output.unwrap_err(), Error::Shape);
}
