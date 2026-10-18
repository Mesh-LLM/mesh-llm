use super::{HistoryInput, WIDTH, history_prefixes, run, test_fixture::*};

#[test]
fn asymmetric_heads_keys_columns_use_division_mapping_and_key_major_state() {
    let mut fixture = Fixture::new(2, 2, 6);
    for row in 0..2 {
        for key_head in 0..2 {
            fixture.q[(row * 2 + key_head) * WIDTH + 3 + row + key_head] = 1.0;
        }
    }
    for head in 0..6 {
        for key in 0..WIDTH {
            for column in 0..WIDTH {
                fixture.initial[(head * WIDTH + key) * WIDTH + column] =
                    number(head * 4096 + key * 16 + column);
            }
        }
    }

    let actual = run(&fixture.input(), &fixture.initial, &fixture.shape).unwrap();

    for row in 0..2 {
        for head in 0..6 {
            for column in 0..WIDTH {
                let expected = number(head * 4096 + (3 + row + head / 3) * 16 + column);
                let index = (row * 6 + head) * WIDTH + column;
                assert_eq!(actual.readout[index].to_bits(), expected.to_bits());
                assert_eq!(actual.readout_bf16[index], bf(expected));
            }
        }
    }
    assert_eq!(bits(&actual.states[2]), bits(&fixture.initial));
}

#[test]
fn full_qkv_stride_and_column_selection_are_observed_for_one_two_five_rows() {
    for rows in [1, 2, 5] {
        let mut fixture = Fixture::new(rows, 2, 4);
        fixture.qkv.fill(bf(-64.0));
        fixture.beta.fill(bf(1.0));
        fixture.decay.fill(0.0);
        for row in 0..rows {
            for key_head in 0..2 {
                let index = (row * 2 + key_head) * WIDTH + row * 4 + key_head;
                fixture.q[index] = 1.0;
                fixture.k[index] = 1.0;
            }
            for head in 0..4 {
                let start = fixture.value_index(row, head);
                for column in 0..WIDTH {
                    fixture.qkv[start + column] = bf(number(row * 32 + head * 8 + column % 7));
                }
            }
        }

        let mut actual = run(&fixture.input(), &fixture.initial, &fixture.shape).unwrap();

        assert_eq!(actual.states.len(), rows + 1);
        for row in 0..rows {
            for head in 0..4 {
                let key = row * 4 + head / 2;
                for column in 0..WIDTH {
                    let expected = number(row * 32 + head * 8 + column % 7);
                    let index = (row * 4 + head) * WIDTH + column;
                    assert_eq!(actual.readout[index].to_bits(), expected.to_bits());
                    assert_eq!(actual.delta[index].to_bits(), expected.to_bits());
                    assert_eq!(actual.readout_bf16[index], bf(expected));
                    for state_key in 0..WIDTH {
                        let value = if state_key == key { expected } else { 0.0 };
                        assert_eq!(
                            actual.states[row + 1][(head * WIDTH + state_key) * WIDTH + column]
                                .to_bits(),
                            value.to_bits()
                        );
                    }
                }
            }
        }
        actual.states[0][0] = 77.0;
        assert_eq!(fixture.initial[0].to_bits(), 0);
        assert_ne!(actual.states[1][0].to_bits(), 77.0_f32.to_bits());
    }
}

#[test]
fn prediction_uses_undecayed_state_and_delta_residual_fma() {
    let mut fixture = Fixture::new(1, 1, 1);
    fixture.initial[0] = f32::from_bits(0x3f80_0001);
    fixture.k[0] = 1.0;
    fixture.q[0] = 1.0;
    fixture.beta[0] = bf(1.0);
    fixture.decay[0] = f32::from_bits(0x3f7f_fffe);
    let start = fixture.value_index(0, 0);
    fixture.qkv[start] = bf(1.0);

    let actual = run(&fixture.input(), &fixture.initial, &fixture.shape).unwrap();

    assert_eq!(actual.delta[0].to_bits(), 0x2880_0000);
    assert_eq!(actual.readout[0].to_bits(), 1.0_f32.to_bits());
}

#[test]
fn history_uses_projected_rows_for_every_prefix_without_arithmetic() {
    let initial = [0x8000, bf(11.0), bf(20.0), bf(21.0), bf(30.0), bf(31.0)];
    let projected = [
        bf(40.0),
        bf(41.0),
        bf(50.0),
        bf(51.0),
        bf(60.0),
        bf(61.0),
        bf(70.0),
        bf(71.0),
        bf(80.0),
        bf(81.0),
    ];
    let expected = [
        initial,
        [bf(20.0), bf(21.0), bf(30.0), bf(31.0), bf(40.0), bf(41.0)],
        [bf(30.0), bf(31.0), bf(40.0), bf(41.0), bf(50.0), bf(51.0)],
        [bf(40.0), bf(41.0), bf(50.0), bf(51.0), bf(60.0), bf(61.0)],
        [bf(50.0), bf(51.0), bf(60.0), bf(61.0), bf(70.0), bf(71.0)],
        [bf(60.0), bf(61.0), bf(70.0), bf(71.0), bf(80.0), bf(81.0)],
    ];
    for rows in [1, 2, 5] {
        let actual = history_prefixes(&HistoryInput {
            initial: &initial,
            projected: &projected[..rows * 2],
            rows,
            width: 2,
        })
        .unwrap();
        for prefix in 0..=rows {
            assert_eq!(actual[prefix], expected[prefix]);
        }
    }
}
