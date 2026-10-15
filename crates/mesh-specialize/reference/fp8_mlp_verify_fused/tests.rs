use super::*;

#[test]
fn token_and_channel_outputs_when_all_small_rows_and_tile_tails() {
    // Given: gate selects token[0], up selects token[1], signed channel scales.
    for rows in 2..=5 {
        for n in [15, 16, 17, 31, 32, 33] {
            let shape = Shape { rows, n, k: 256 };
            let mut input = vec![0; rows * 256];
            let token_bits = [0x3f80, 0xbf80, 0x4000, 0xc000, 0x4040];
            let mut gate = vec![0; n * 256];
            let mut up = gate.clone();
            let mut scales = vec![0x3f80; n];
            for token in 0..rows {
                input[token * 256] = token_bits[token];
                input[token * 256 + 1] = 0x4000;
            }
            for channel in 0..n {
                gate[channel * 256] = 0x38;
                up[channel * 256 + 1] = 0x38;
                if channel % 2 == 1 {
                    scales[channel] = 0xbf80;
                }
            }
            let inputs = Inputs {
                shape,
                input: &input,
                gate: Matrix {
                    codes: &gate,
                    scales: &scales,
                },
                up: Matrix {
                    codes: &up,
                    scales: &scales,
                },
            };
            // When
            let result = run(&inputs).unwrap();
            // Then: each token is distinct, including the final masked channel tile.
            let activated = [0x3f3b, 0xbe8a, 0x3fe2, 0xbe74, 0x4037];
            for (token, &bits) in token_bits.iter().take(rows).enumerate() {
                for channel in 0..n {
                    let index = token * n + channel;
                    let sign = if channel % 2 == 0 { 0 } else { 0x8000 };
                    assert_eq!(result.gate[index], bits ^ sign);
                    assert_eq!(result.up[index], 0x4000 ^ sign);
                    if sign == 0 {
                        assert_eq!(result.activation.activated[index], activated[token]);
                        assert_eq!(result.activation.output[index], activated[token] + 0x80);
                    }
                }
            }
            assert_eq!(result.activation.output.len(), rows * n);
        }
    }
}

#[test]
fn exact_projection_when_signed_cancellation_subnormal_and_ties() {
    // Given: 2^24 + 1 - 2^24 + 1 = 2 in FP64; separate channels are BF16 ties.
    let mut input = vec![0; 512];
    for token in input.chunks_exact_mut(256) {
        token[..6].copy_from_slice(&[0x4b80, 0x3f80, 0xcb80, 0x3f80, 0x3b80, 0x3c40]);
    }
    let mut codes = vec![0; 4 * 256];
    codes[..4].fill(0x38);
    codes[256 + 1] = 0x38;
    codes[256 + 4] = 0x38;
    codes[512 + 1] = 0x38;
    codes[512 + 5] = 0x38;
    codes[768 + 1] = 0x01;
    let scales = [0xbf00, 0x3f80, 0x3f80, 0x3f80];
    let inputs = Inputs {
        shape: Shape {
            rows: 2,
            n: 4,
            k: 256,
        },
        input: &input,
        gate: Matrix {
            codes: &codes,
            scales: &scales,
        },
        up: Matrix {
            codes: &codes,
            scales: &scales,
        },
    };
    // When
    let result = run(&inputs).unwrap();
    // Then: -1, ties 1+1/256 -> 1 and 1+3/256 -> 1+2/128, E4M3 min subnormal.
    assert_eq!(result.gate, [0xbf80, 0x3f80, 0x3f82, 0x3b00].repeat(2));
    assert_eq!(
        result.gate_scaled,
        [-1.0, 1.00390625, 1.01171875, 0.001953125].repeat(2)
    );
}

#[test]
fn signed_zero_when_negative_zero_scale_and_subnormal_input() {
    // Given: BF16 minimum subnormal times E4M3 one, plus a negative-zero scale.
    let mut input = vec![0; 512];
    input[0] = 1;
    input[256] = 1;
    let mut codes = vec![0; 512];
    codes[0] = 0x38;
    codes[256] = 0x38;
    let scales = [0x3f80, 0x8000];
    let inputs = Inputs {
        shape: Shape {
            rows: 2,
            n: 2,
            k: 256,
        },
        input: &input,
        gate: Matrix {
            codes: &codes,
            scales: &scales,
        },
        up: Matrix {
            codes: &codes,
            scales: &scales,
        },
    };
    // When
    let result = run(&inputs).unwrap();
    // Then: SiLU of minimum BF16 subnormal ties to zero; -0 * -0 is +0.
    assert_eq!(result.gate, [1, 0x8000, 1, 0x8000]);
    assert_eq!(result.activation.activated, [0, 0x8000, 0, 0x8000]);
    assert_eq!(result.activation.output, [0; 4]);
}

#[test]
fn rejects_when_shape_extent_or_finite_contract_is_invalid() {
    // Given
    let input = vec![0; 512];
    let codes = vec![0; 256];
    let scales = [0x3f80];
    let mut inputs = Inputs {
        shape: Shape {
            rows: 2,
            n: 1,
            k: 256,
        },
        input: &input,
        gate: Matrix {
            codes: &codes,
            scales: &scales,
        },
        up: Matrix {
            codes: &codes,
            scales: &scales,
        },
    };
    // When/Then: each independent invalid boundary must reject before arithmetic.
    for shape in [
        Shape {
            rows: 1,
            n: 1,
            k: 256,
        },
        Shape {
            rows: 6,
            n: 1,
            k: 256,
        },
        Shape {
            rows: 2,
            n: 0,
            k: 256,
        },
        Shape {
            rows: 2,
            n: 32769,
            k: 256,
        },
        Shape {
            rows: 2,
            n: 1,
            k: 0,
        },
        Shape {
            rows: 2,
            n: 1,
            k: 255,
        },
        Shape {
            rows: 2,
            n: 1,
            k: 33024,
        },
    ] {
        inputs.shape = shape;
        assert!(run(&inputs).is_err());
    }
    inputs.shape = Shape {
        rows: 2,
        n: 1,
        k: 256,
    };
    inputs.input = &input[..511];
    assert!(run(&inputs).is_err());
    inputs.input = &input;
    inputs.gate.codes = &codes[..255];
    assert!(run(&inputs).is_err());
    inputs.gate.codes = &codes;
    inputs.up.scales = &[];
    assert!(run(&inputs).is_err());
    inputs.up.scales = &scales;
    for bad in [0x7f80, 0xff80, 0x7fc0] {
        let mut poisoned = input.clone();
        poisoned[511] = bad;
        inputs.input = &poisoned;
        assert!(run(&inputs).is_err());
        inputs.input = &input;
        let poisoned_scale = [bad];
        inputs.up.scales = &poisoned_scale;
        assert!(run(&inputs).is_err());
        inputs.up.scales = &scales;
    }
    for bad in [0x7f, 0xff] {
        let mut poisoned = codes.clone();
        poisoned[255] = bad;
        inputs.up.codes = &poisoned;
        assert!(run(&inputs).is_err());
        inputs.up.codes = &codes;
    }
}

#[test]
fn includes_last_phase_when_k_is_odd_even_or_maximum_phase_count() {
    // Given: only the very last K element contributes, including K=32768.
    for k in [256, 512, 768, 32768] {
        let mut input = vec![0; 2 * k];
        input[k - 1] = 0x4000;
        input[2 * k - 1] = 0x4000;
        let mut codes = vec![0; k];
        codes[k - 1] = 0x38;
        let scales = [0x3f80];
        let inputs = Inputs {
            shape: Shape { rows: 2, n: 1, k },
            input: &input,
            gate: Matrix {
                codes: &codes,
                scales: &scales,
            },
            up: Matrix {
                codes: &codes,
                scales: &scales,
            },
        };
        // When
        let result = run(&inputs).unwrap();
        // Then: gate=up=2, BF16 SiLU=1.765625, product=3.53125.
        assert_eq!(result.gate, [0x4000; 2]);
        assert_eq!(result.activation.activated, [0x3fe2; 2]);
        assert_eq!(result.activation.unrounded, [3.53125; 2]);
        assert_eq!(result.activation.output, [0x4062; 2]);
    }
}
