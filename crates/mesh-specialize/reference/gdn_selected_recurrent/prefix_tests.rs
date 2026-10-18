use super::{WIDTH, run, test_fixture::*};

#[test]
fn every_prefix_follows_hand_computed_nonzero_gated_trajectory() {
    let mut fixture = Fixture::new(5, 1, 1);
    fixture.initial[7 * WIDTH + 13] = 2.0;
    fixture.beta.fill(bf(0.5));
    fixture.decay.fill(0.5);
    for row in 0..5 {
        fixture.k[row * WIDTH + 7] = 1.0;
        fixture.q[row * WIDTH + 7] = number(row + 1);
        let start = fixture.value_index(row, 0);
        fixture.qkv[start + 13] = bf(number(4 + row * 2));
    }

    let actual = run(&fixture.input(), &fixture.initial, &fixture.shape).unwrap();

    let states = [2.0_f32, 2.5, 3.625, 4.90625, 6.2265625, 3869.0 / 512.0];
    let deltas = [1.5_f32, 2.375, 3.09375, 3.7734375, 2275.0 / 512.0];
    for (prefix, expected) in states.iter().enumerate() {
        assert_eq!(
            actual.states[prefix][7 * WIDTH + 13].to_bits(),
            expected.to_bits()
        );
    }
    for row in 0..5 {
        let index = row * WIDTH + 13;
        assert_eq!(actual.delta[index].to_bits(), deltas[row].to_bits());
        let expected = states[row + 1] * number(row + 1);
        assert_eq!(actual.readout[index].to_bits(), expected.to_bits());
        assert_eq!(actual.readout_bf16[index], bf(expected));
    }
}

#[test]
fn rejects_residual_state_and_readout_overflow_at_finite_boundaries() {
    let mut fixture = Fixture::new(1, 1, 1);
    fixture.initial[0] = -f32::MAX;
    fixture.k[0] = 1.0;
    let start = fixture.value_index(0, 0);
    fixture.qkv[start] = 0x7f7f;
    assert!(run(&fixture.input(), &fixture.initial, &fixture.shape).is_err());

    let mut state = vec![0.0; WIDTH * WIDTH];
    state[0] = f32::MAX;
    let key = [1.0_f32; WIDTH];
    assert!(
        super::transition(
            &mut state,
            super::arithmetic::Dot {
                at: at(),
                vector: &key
            },
            (1.0, 1.0, f32::MAX),
            [0.0; 32]
        )
        .is_err()
    );

    fixture.k[0] = 0.0;
    fixture.q[0] = 2.0;
    fixture.initial[0] = f32::MAX;
    assert!(run(&fixture.input(), &fixture.initial, &fixture.shape).is_err());
}
