use super::{
    HistoryInput, Input, Shape,
    arithmetic::{bf16, butterfly},
    history_prefixes, run,
    test_fixture::*,
};

#[test]
fn rejects_invalid_shapes_and_every_operand_extent() {
    let fixture = Fixture::new(1, 1, 1);
    for shape in [
        Shape {
            rows: 0,
            ..fixture.shape
        },
        Shape {
            rows: 6,
            ..fixture.shape
        },
        Shape {
            width: 64,
            ..fixture.shape
        },
        Shape {
            key_heads: 0,
            ..fixture.shape
        },
        Shape {
            key_heads: usize::MAX,
            ..fixture.shape
        },
        Shape {
            value_heads: 0,
            ..fixture.shape
        },
        Shape {
            value_heads: 257,
            ..fixture.shape
        },
        Shape {
            key_heads: 2,
            value_heads: 3,
            ..fixture.shape
        },
    ] {
        assert!(run(&fixture.input(), &fixture.initial, &shape).is_err());
    }
    let input = fixture.input();
    for invalid in [
        Input { q: &[], ..input },
        Input { k: &[], ..input },
        Input { qkv: &[], ..input },
        Input { beta: &[], ..input },
        Input {
            decay: &[],
            ..input
        },
    ] {
        assert!(run(&invalid, &fixture.initial, &fixture.shape).is_err());
    }
    assert!(run(&input, &[], &fixture.shape).is_err());
    assert!(super::validation::extent(usize::MAX, 2).is_err());
}

#[test]
fn rejects_nonfinite_inputs_even_in_unused_qkv_and_later_rows() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for operand in 0..6 {
            let mut fixture = Fixture::new(2, 1, 1);
            match operand {
                0 => fixture.q[128] = bad,
                1 => fixture.k[128] = bad,
                2 => {
                    fixture.qkv[0] =
                        u16::from_be_bytes([bad.to_be_bytes()[0], bad.to_be_bytes()[1]])
                }
                3 => fixture.beta[1] = 0x7fc1,
                4 => fixture.decay[1] = bad,
                5 => fixture.initial[129] = bad,
                _ => unreachable!(),
            }
            assert!(run(&fixture.input(), &fixture.initial, &fixture.shape).is_err());
        }
    }
}

#[test]
fn rejects_gate_values_outside_closed_unit_interval() {
    for value in [-0.5, 1.5] {
        let mut fixture = Fixture::new(1, 1, 1);
        fixture.beta[0] = bf(value);
        assert!(run(&fixture.input(), &fixture.initial, &fixture.shape).is_err());
        fixture.beta[0] = 0;
        fixture.decay[0] = value;
        assert!(run(&fixture.input(), &fixture.initial, &fixture.shape).is_err());
    }
}

#[test]
fn rejects_fp32_chain_and_butterfly_overflow_from_finite_inputs() {
    let mut fixture = Fixture::new(1, 1, 1);
    fixture.k[0] = 2.0;
    fixture.initial[0] = f32::MAX;
    assert!(run(&fixture.input(), &fixture.initial, &fixture.shape).is_err());
    let mut lanes = [0.0_f32; 32];
    lanes[0] = f32::MAX;
    lanes[16] = f32::MAX;
    assert!(butterfly(lanes, at(), "prediction").is_err());
}

#[test]
fn rejects_delta_key_overflow_and_bf16_readout_overflow() {
    let mut fixture = Fixture::new(1, 1, 1);
    fixture.k[0] = f32::MAX;
    fixture.beta[0] = bf(1.0);
    fixture.decay[0] = 0.0;
    let start = fixture.value_index(0, 0);
    fixture.qkv[start] = bf(2.0);
    assert!(run(&fixture.input(), &fixture.initial, &fixture.shape).is_err());
    fixture.k[0] = 0.0;
    fixture.q[0] = 1.0;
    fixture.beta[0] = 0;
    fixture.decay[0] = 1.0;
    fixture.initial[0] = f32::MAX;
    assert!(run(&fixture.input(), &fixture.initial, &fixture.shape).is_err());
    assert!(bf16(f32::MAX, at()).is_err());
    assert!(bf16(-f32::MAX, at()).is_err());
    assert!(bf16(f32::NAN, at()).is_err());
}

#[test]
fn rejects_invalid_history_extents_dimensions_and_nonfinite_words() {
    let initial = [0_u16; 6];
    let projected = [0_u16; 2];
    let input = HistoryInput {
        initial: &initial,
        projected: &projected,
        rows: 1,
        width: 2,
    };
    for invalid in [
        HistoryInput { rows: 0, ..input },
        HistoryInput { rows: 6, ..input },
        HistoryInput { width: 0, ..input },
        HistoryInput {
            width: usize::MAX,
            ..input
        },
        HistoryInput {
            initial: &[],
            ..input
        },
        HistoryInput {
            projected: &[],
            ..input
        },
        HistoryInput {
            initial: &[0x7f80; 6],
            ..input
        },
        HistoryInput {
            projected: &[0x7fc0; 2],
            ..input
        },
    ] {
        assert!(history_prefixes(&invalid).is_err());
    }
}
