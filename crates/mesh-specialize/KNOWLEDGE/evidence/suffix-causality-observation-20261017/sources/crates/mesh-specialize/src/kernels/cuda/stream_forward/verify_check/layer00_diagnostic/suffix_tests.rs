use super::super::{
    HISTORY, STATE,
    checks::{Recurrence, guarded},
};
use super::*;

fn bytes(length: usize, value: u8) -> Vec<u8> {
    vec![value; length]
}

fn fixture() -> Fixture {
    Fixture {
        inputs: INPUT_ROWS.map(|stride| [bytes(stride, 1), bytes(stride, 2)].concat()),
        state: bytes(STATE, 3),
        history: [bytes(20480, 4), bytes(20480, 5), bytes(20480, 6)].concat(),
        prepared_history: [bytes(20480, 6), bytes(20480, 7), bytes(20480, 8)].concat(),
    }
}

fn recurrence(rows: usize) -> Recurrence {
    Recurrence {
        state: bytes(STATE, 9),
        bf16: bytes(rows * 12288, 10),
        fp32: bytes(rows * 24576, 11),
    }
}

fn results(fixture: &Fixture) -> Results {
    Results {
        ordinary: recurrence(2),
        first: recurrence(1),
        partition: recurrence(2),
        recorded: recurrence(2),
        prestate: fixture.state.clone(),
        delta: bytes(2 * 24576, 12),
        folds: [
            (bytes(STATE, 9), fixture.prefix_history(1).unwrap()),
            (bytes(STATE, 9), fixture.prefix_history(2).unwrap()),
        ],
    }
}

#[test]
fn suffix_row1_differences_preserve_prefix_invariance() {
    let given = fixture();
    let left = results(&given);
    let mut wrong = fixture();
    let mut right = results(&wrong);
    for (input, stride) in wrong.inputs.iter_mut().zip(INPUT_ROWS) {
        input[stride..].fill(13);
    }
    wrong.prepared_history[40960..].fill(14);
    right.delta[24576..].fill(15);
    right.ordinary.state.fill(16);
    right.recorded.state.fill(16);
    right.partition.state.fill(16);
    right.ordinary.bf16[12288..].fill(17);
    right.recorded.fp32[24576..].fill(18);
    right.folds[1] = (bytes(STATE, 16), bytes(HISTORY, 19));
    let when = compare([(&given, &left), (&wrong, &right)], true).unwrap();
    assert_eq!(when["status"], "PASS");
}

#[test]
fn suffix_prepared_prefix_mismatches_identify_stage() {
    for field in 0..8 {
        let given = fixture();
        let left = results(&given);
        let mut wrong = fixture();
        match field {
            0..=4 => wrong.inputs[field][0] ^= 1,
            5 => wrong.state[0] ^= 1,
            6 => wrong.history[0] ^= 1,
            7 => wrong.prepared_history[20480] ^= 1,
            _ => unreachable!(),
        }
        let right = results(&wrong);
        let when = compare([(&given, &left), (&wrong, &right)], true).unwrap();
        assert_eq!(when["status"], "FAIL");
        assert_eq!(when["stage"], "prepared-prefix");
    }
}

#[test]
fn suffix_downstream_mismatches_identify_each_comparison() {
    for (field, expected) in [
        "recorded_prestate",
        "recorded_delta_row0",
        "O1_state",
        "ordinary_bf16_row0",
        "ordinary_fp32_row0",
        "recorded_bf16_row0",
        "recorded_fp32_row0",
        "O1_readouts",
        "prefix1_state",
        "prefix1_history",
    ]
    .into_iter()
    .enumerate()
    {
        let given = fixture();
        let left = results(&given);
        let mut right = results(&given);
        match field {
            0 => right.prestate[0] ^= 1,
            1 => right.delta[0] ^= 1,
            2 => right.first.state[0] ^= 1,
            3 => right.ordinary.bf16[0] ^= 1,
            4 => right.ordinary.fp32[0] ^= 1,
            5 => right.recorded.bf16[0] ^= 1,
            6 => right.recorded.fp32[0] ^= 1,
            7 => right.first.bf16[0] ^= 1,
            8 => right.folds[0].0[0] ^= 1,
            9 => right.folds[0].1[0] ^= 1,
            _ => unreachable!(),
        }
        let when = compare([(&given, &left), (&given, &right)], true).unwrap();
        assert_eq!(when["stage"], "downstream-prefix");
        assert!(
            when["downstream_prefix_failures"]
                .as_array()
                .unwrap()
                .contains(&json!(expected))
        );
    }
}

#[test]
fn suffix_invalid_endpoint_suppresses_causal_fields() {
    let given = fixture();
    let outputs = results(&given);
    let when = guarded([true; 4], compare([(&given, &outputs); 2], false));
    assert_eq!(when["status"], "INVALID");
    assert!(when.get("stage").is_none());
}

#[test]
fn suffix_endpoint_checks_reject_each_field_of_either_control() {
    for control in 0..2 {
        for field in 0..5 {
            let endpoint = || Endpoint {
                hidden: bytes(8, 1),
                history: bytes(HISTORY, 2),
                recurrent: bytes(STATE, 3),
                past: 106,
                poisoned: false,
            };
            let mut controls = [endpoint(), endpoint()];
            match field {
                0 => controls[control].hidden[0] ^= 1,
                1 => controls[control].history[0] ^= 1,
                2 => controls[control].recurrent[0] ^= 1,
                3 => controls[control].past += 1,
                4 => controls[control].poisoned = true,
                _ => unreachable!(),
            }
            let when = guarded(
                [true; 4],
                endpoints([&controls[0], &controls[1]], &endpoint())
                    .map(|()| json!({"status": "PASS"})),
            );
            assert_eq!(when["status"], "INVALID");
            assert!(when.get("stage").is_none());
        }
    }
}

#[test]
fn suffix_admission_rejects_wrong_geometry_and_unchanged_suffix() {
    assert!(admit([20, 21], &[20, 22]).is_ok());
    for wrong in [
        vec![20, 21],
        vec![19, 22],
        vec![20],
        vec![20, 22, 23, 24, 25],
    ] {
        assert!(admit([20, 21], &wrong).is_err());
    }
}

#[test]
fn suffix_nonfinite_result_invalidates_before_comparisons() {
    let given = fixture();
    let mut outputs = results(&given);
    outputs.delta[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let when = guarded([true; 4], compare([(&given, &outputs); 2], true));
    assert_eq!(when["status"], "INVALID");
    assert!(when.get("prepared_prefix_failures").is_none());
}

#[cfg(not(target_os = "linux"))]
#[test]
fn suffix_attachment_preserves_strict_failure_and_native_admission() {
    use crate::kernels::stream_verify_check::layer00_comparison::attach;
    let given = fixture();
    let outputs = results(&given);
    let strict = json!({"all_passed": false, "native_mtp_admitted": false,
        "cases": [{"accepted": 0, "passed": false, "verify_input": [20, 22]}]});
    let mut report = strict.clone();
    let diagnostic = compare([(&given, &outputs); 2], true).unwrap();
    attach(
        &mut report,
        Ok(json!({"suffix_causality_control": diagnostic})),
    );
    for field in ["all_passed", "native_mtp_admitted", "cases"] {
        assert_eq!(report[field], strict[field]);
    }
}
