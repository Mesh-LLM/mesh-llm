use super::{
    checks::{Recurrence, Results, guarded},
    *,
};

fn fixture() -> Fixture {
    Fixture {
        inputs: INPUT_ROWS.map(|stride| vec![0; 2 * stride]),
        state: vec![0; STATE],
        history: vec![0; HISTORY],
        prepared_history: vec![0; HISTORY],
    }
}

fn recurrence(rows: usize) -> Recurrence {
    Recurrence {
        state: vec![0; STATE],
        bf16: vec![0; rows * 12288],
        fp32: vec![0; rows * 24576],
    }
}

fn results() -> Results {
    Results {
        ordinary: recurrence(2),
        first: recurrence(1),
        partition: recurrence(2),
        recorded: recurrence(2),
        prestate: vec![0; STATE],
        delta: vec![0; 2 * 24576],
        folds: [
            (vec![0; STATE], vec![0; HISTORY]),
            (vec![0; STATE], vec![0; HISTORY]),
        ],
    }
}

#[test]
fn row_offsets_preserve_full_conv_stride_when_partitioning() {
    let when = row_offsets(1, 1).unwrap();
    assert_eq!(when, [8192, 8192, 20480, 96, 192]);
    assert_eq!(row_offsets(0, 2).unwrap(), [0; 5]);
    for (row, rows) in [(2, 1), (1, 2), (0, 0), (0, 3), (usize::MAX, 1)] {
        assert!(row_offsets(row, rows).is_err());
    }
}

#[test]
fn malformed_fixture_and_results_fail_before_comparison() {
    for index in 0..8 {
        let mut given = fixture();
        match index {
            0..=4 => {
                given.inputs[index].pop();
            }
            5 => {
                given.state.pop();
            }
            6 => {
                given.history.pop();
            }
            7 => {
                given.prepared_history.pop();
            }
            _ => unreachable!(),
        }
        assert!(given.check().is_err());
    }
    let given = fixture();
    let mut changed = results();
    changed.partition.state.pop();
    assert!(changed.classify(&given, [&given.state; 2]).is_err());
    let mut changed = results();
    changed.folds[0].1.pop();
    assert!(changed.classify(&given, [&given.state; 2]).is_err());
}

#[test]
fn fold_table_rejects_alignment_extents_aliases_and_missing_fields() {
    let given: Vec<_> = TABLE_EXTENTS
        .iter()
        .enumerate()
        .map(|(index, &extent)| ((u64::try_from(index).unwrap() + 1) * 0x1000000, extent))
        .collect();
    let when = table(&given).unwrap();
    assert_eq!(when.len(), 64);
    for (word, expected) in when.as_chunks::<8>().0.iter().zip(&given) {
        assert_eq!(u64::from_le_bytes(*word), expected.0);
    }
    for index in 0..8 {
        let mut changed = given.clone();
        changed[index].0 += 1;
        assert!(table(&changed).is_err());
        changed = given.clone();
        changed[index].1 -= 1;
        assert!(table(&changed).is_err());
    }
    let mut changed = given.clone();
    changed[4].0 = changed[3].0;
    assert!(table(&changed).is_err());
    changed[4].0 = u64::MAX - 15;
    assert!(table(&changed).is_err());
    assert!(table(&given[..7]).is_err());
}

#[test]
fn prefix_history_uses_projected_rows_when_conv_values_differ() {
    let mut given = fixture();
    for row in 0..3 {
        given.history[row * 20480..(row + 1) * 20480].fill(u8::try_from(row + 1).unwrap());
    }
    given.prepared_history[..20480].fill(3);
    given.prepared_history[20480..40960].fill(4);
    given.prepared_history[40960..].fill(5);
    given.inputs[2].fill(9);
    let when = given.prefix_history(1).unwrap();
    assert_eq!(
        when,
        [vec![2; 20480], vec![3; 20480], vec![4; 20480]].concat()
    );
    assert_eq!(given.prefix_history(2).unwrap(), given.prepared_history);
    assert!(given.prefix_history(0).is_err());
    assert!(given.prefix_history(3).is_err());
}

#[test]
fn finite_validation_rejects_bad_inputs_state_and_history() {
    let given = fixture();
    assert!(given.check().is_ok());
    for index in 0..5 {
        let mut changed = fixture();
        let bits = if matches!(index, 2 | 3) {
            vec![0x80, 0x7f]
        } else {
            f32::NAN.to_le_bytes().to_vec()
        };
        changed.inputs[index][..bits.len()].copy_from_slice(&bits);
        assert!(changed.check().is_err());
    }
    for index in 0..3 {
        let mut changed = fixture();
        match index {
            0 => changed.state[..4].copy_from_slice(&f32::INFINITY.to_le_bytes()),
            1 => changed.history[..2].copy_from_slice(&0x7f80_u16.to_le_bytes()),
            2 => changed.prepared_history[..2].copy_from_slice(&0x7fc0_u16.to_le_bytes()),
            _ => unreachable!(),
        }
        assert!(changed.check().is_err());
    }
    assert!(finite(&[0], 4).is_err());
    assert!(finite(&[0; 4], 3).is_err());
}

#[test]
fn exact_comparison_detects_each_wrong_output_state_record_and_fold() {
    let given = fixture();
    for field in 0..10 {
        let mut changed = results();
        match field {
            0 => changed.partition.state[0] = 1,
            1 => changed.partition.bf16[12288] = 1,
            2 => changed.partition.fp32[24576] = 1,
            3 => changed.first.bf16[0] = 1,
            4 => changed.recorded.state[0] = 1,
            5 => changed.recorded.bf16[0] = 1,
            6 => changed.recorded.fp32[0] = 1,
            7 => changed.prestate[0] = 1,
            8 => changed.folds[0].0[0] = 1,
            9 => changed.folds[1].1[0] = 1,
            _ => unreachable!(),
        }
        let when = changed.classify(&given, [&given.state; 2]).unwrap();
        assert_eq!(when["status"], "FAIL");
        let expected = if field < 4 {
            "ordinary-partition"
        } else if field < 8 {
            "record-only"
        } else {
            "fold-only"
        };
        assert_eq!(when["failures"], json!([expected]));
    }
}

#[test]
fn closure_pass_is_scoped_and_raw_arrays_roundtrip_losslessly() {
    let given = fixture();
    let outputs = results();
    let when = outputs.classify(&given, [&given.state; 2]).unwrap();
    assert_eq!(when["status"], "PASS");
    assert!(when.get("all_passed").is_none());
    assert_eq!(outputs.report()["M2"]["state_fp32"]["bytes"], STATE);
    let retained = given.report();
    assert_eq!(
        hex::decode(retained["S0_fp32"]["little_endian_hex"].as_str().unwrap()).unwrap(),
        given.state
    );
    assert_eq!(retained["S0_fp32"]["sha256"], raw(&given.state)["sha256"]);
}

#[test]
fn guards_endpoint_mismatch_and_nonfinite_results_suppress_causal_comparisons() {
    for index in 0..4 {
        let mut guards = [true; 4];
        guards[index] = false;
        let when = guarded(
            guards,
            Ok(json!({"status": "PASS", "ordinary_partition_equal": true})),
        );
        assert_eq!(when["status"], "INVALID");
        assert!(when.get("ordinary_partition_equal").is_none());
    }
    let given = fixture();
    let mut changed = results();
    let endpoint = vec![1; STATE];
    assert!(changed.classify(&given, [&given.state, &endpoint]).is_err());
    changed.delta[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    let when = guarded([true; 4], changed.classify(&given, [&given.state; 2]));
    assert_eq!(when["status"], "INVALID");
    assert!(when.get("fold_prefix_equal").is_none());
}
