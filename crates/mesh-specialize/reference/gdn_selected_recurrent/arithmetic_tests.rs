use super::{
    arithmetic::{Dot, bf16, butterfly, dot, selected},
    run,
    test_fixture::*,
    transition,
};

#[test]
fn dependent_fma_retains_cancellation_when_separate_product_loses_it() {
    let mut fixture = Fixture::new(1, 1, 1);
    fixture.initial[0] = -1.0;
    fixture.initial[128] = f32::from_bits(0x3f80_0001);
    fixture.k[0] = 1.0;
    fixture.k[1] = f32::from_bits(0x3f7f_fffe);

    let actual = dot(
        &fixture.initial,
        &Dot {
            at: at(),
            vector: &fixture.k,
        },
        "test",
    )
    .unwrap();

    assert_eq!(actual.map(f32::to_bits), [0xa880_0000; 32]);
    let product = fixture.initial[128] * fixture.k[1];
    assert_eq!((product - 1.0).to_bits(), 0);
}

#[test]
fn scalar_record_and_readout_select_column_lane_not_lane_zero() {
    let lanes = std::array::from_fn(|lane| number(lane) + 0.5);

    let actual: Vec<_> = (0..128)
        .map(|column| selected(lanes, column).to_bits())
        .collect();

    let expected: Vec<_> = (0..128)
        .map(|column| (number(column % 4) + 0.5).to_bits())
        .collect();
    assert_eq!(actual, expected);
    assert_ne!(actual[1], lanes[0].to_bits());
}

#[test]
fn fused_chain_accepts_finite_result_when_internal_product_would_overflow() {
    let mut fixture = Fixture::new(1, 1, 1);
    fixture.initial[0] = -f32::MAX;
    fixture.initial[128] = f32::MAX;
    fixture.k[0] = 1.0;
    fixture.k[1] = 2.0;

    let actual = dot(
        &fixture.initial,
        &Dot {
            at: at(),
            vector: &fixture.k,
        },
        "test",
    )
    .unwrap();

    assert_eq!(actual.map(f32::to_bits), [f32::MAX.to_bits(); 32]);
}

#[test]
fn butterfly_uses_previous_stage_when_large_terms_cancel() {
    let mut lanes = [0.0_f32; 32];
    lanes[0] = 2.0_f32.powi(80);
    lanes[16] = -lanes[0];
    lanes[8] = 1.0;

    let actual = butterfly(lanes, at(), "test").unwrap();

    assert_eq!(actual.map(f32::to_bits), [1.0_f32.to_bits(); 32]);
    let mut in_place = lanes;
    for offset in [16, 8, 4, 2, 1] {
        for lane in 0..32 {
            in_place[lane] += in_place[lane ^ offset];
        }
    }
    assert_ne!(in_place.map(f32::to_bits), actual.map(f32::to_bits));
}

#[test]
fn transition_uses_each_lane_prediction_when_predictions_differ() {
    let mut state = vec![0.0; 128 * 128];
    let key = [1.0_f32; 128];
    let predictions = std::array::from_fn(number);

    let delta = transition(
        &mut state,
        Dot {
            at: at(),
            vector: &key,
        },
        (1.0, 0.5, 32.0),
        predictions,
    )
    .unwrap();

    for lane in 0..32 {
        let expected = (32.0 - number(lane)) * 0.5;
        assert_eq!(delta[lane].to_bits(), expected.to_bits());
        for offset in 0..4 {
            assert_eq!(
                state[(lane * 4 + offset) * 128].to_bits(),
                expected.to_bits()
            );
        }
    }
}

#[test]
fn transition_fuses_decay_but_rounds_delta_key_first() {
    let mut state = vec![0.0; 128 * 128];
    state[0] = f32::from_bits(0x3f80_0001);
    let mut key = [0.0_f32; 128];
    key[0] = 1.0;

    transition(
        &mut state,
        Dot {
            at: at(),
            vector: &key,
        },
        (f32::from_bits(0x3f7f_fffe), 1.0, -1.0),
        [0.0; 32],
    )
    .unwrap();

    assert_eq!(state[0].to_bits(), 0xa880_0000);
    let mut separate = vec![0.0; 128 * 128];
    let mut key = [0.0_f32; 128];
    key[0] = f32::from_bits(0x3f7f_fffe);
    separate[0] = -1.0;
    transition(
        &mut separate,
        Dot {
            at: at(),
            vector: &key,
        },
        (1.0, 1.0, f32::from_bits(0x3f80_0001)),
        [0.0; 32],
    )
    .unwrap();
    assert_eq!(separate[0].to_bits(), 0);
}

#[test]
fn rne_preserves_zero_and_rounds_even_odd_ties_and_carry() {
    for (input, expected) in [
        (0x0000_0000, 0x0000),
        (0x8000_0000, 0x8000),
        (0x3f80_8000, 0x3f80),
        (0x3f81_8000, 0x3f82),
        (0x3fff_8000, 0x4000),
        (0xbf80_8000, 0xbf80),
        (0xbf81_8000, 0xbf82),
        (0x0000_8000, 0x0000),
        (0x0001_8000, 0x0002),
        (0x8000_0001, 0x8000),
    ] {
        let actual = bf16(f32::from_bits(input), at()).unwrap();
        assert_eq!(actual, expected, "input {input:08x}");
    }
}

#[test]
fn recurrence_retains_subnormals_when_gradual_underflow_is_enabled() {
    let mut fixture = Fixture::new(1, 1, 1);
    fixture.k[0] = f32::from_bits(2);
    fixture.q[0] = 1.0;
    fixture.beta[0] = bf(1.0);
    fixture.decay[0] = 0.0;
    let start = fixture.value_index(0, 0);
    fixture.qkv[start] = bf(0.5);

    let actual = run(&fixture.input(), &fixture.initial, &fixture.shape).unwrap();

    assert_eq!(actual.states[1][0].to_bits(), 1);
    assert_eq!(actual.readout[0].to_bits(), 1);
    assert_eq!(actual.readout_bf16[0], 0);
    assert_eq!(actual.delta[0].to_bits(), 0.5_f32.to_bits());
}

#[test]
fn prefix_zero_and_negative_zero_delta_preserve_sign_bits() {
    let mut fixture = Fixture::new(1, 1, 1);
    fixture.initial[19] = -0.0;
    fixture.beta[0] = 0x8000;

    let actual = run(&fixture.input(), &fixture.initial, &fixture.shape).unwrap();

    assert_eq!(actual.states[0][19].to_bits(), 0x8000_0000);
    assert_eq!(actual.delta[0].to_bits(), 0x8000_0000);
    assert_eq!(actual.readout[0].to_bits(), 0);
    assert_eq!(actual.readout_bf16[0], 0);
}
