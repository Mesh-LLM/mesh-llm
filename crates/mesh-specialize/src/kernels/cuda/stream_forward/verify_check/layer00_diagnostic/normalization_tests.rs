use super::*;

fn fixture(rows: usize, bits: u16) -> Capture {
    let bytes: Vec<_> = (0..rows * 5120).flat_map(|_| bits.to_le_bytes()).collect();
    Capture::new(rows, [bytes.clone(), bytes]).unwrap()
}

fn endpoint(rows: usize) -> operands::Endpoint {
    operands::Endpoint {
        hidden: vec![0; rows * ROW_BYTES],
        history: vec![0; 61440],
        recurrent: vec![0; 3145728],
        past: 106,
        poisoned: false,
    }
}

#[test]
fn captures_reject_incomplete_or_unowned_extents() {
    for rows in [0, 3, usize::MAX] {
        let when = Capture::new(rows, [Vec::new(), Vec::new()]);
        assert!(when.is_err());
    }
    for index in 0..2 {
        let mut given = [vec![0; ROW_BYTES], vec![0; ROW_BYTES]];
        given[index].pop();
        let when = Capture::new(1, given);
        assert!(when.is_err());
    }
}

#[test]
fn comparisons_pair_actual_input_and_normalized_rows() {
    let a = fixture(1, 0x3f80);
    let a2 = fixture(1, 0x4000);
    let mut b = fixture(2, 0x3f80);
    b.hidden[ROW_BYTES..].fill(0);
    b.normalized[ROW_BYTES..].copy_from_slice(&a2.normalized);
    let r = Capture::new(2, [b.hidden.clone(), b.normalized.clone()]).unwrap();
    let one = endpoint(1);
    let two = endpoint(2);
    let controls = [&one, &one, &two, &two];
    let when = observations(controls, controls, [&a, &a2, &b, &r]).unwrap();
    assert_eq!(when["status"], "valid_observation");
    for pair in ["A_B_row0", "B_R_row0", "B_R_row1", "A2_B_row1"] {
        assert_eq!(when["comparisons"][pair]["normalized"]["equal_bits"], true);
    }
    assert_eq!(
        when["comparisons"]["A2_B_row1"]["carried_input"]["mismatched_words"],
        5120
    );
    assert_eq!(when["comparisons"]["A2_B_row1"]["rows"], json!([0, 1]));
    assert!(a.compare_rows(&b, [1, 0]).is_err());
    assert!(a.compare_rows(&b, [0, 2]).is_err());
}

#[test]
fn every_endpoint_mismatch_suppresses_captures_and_comparisons() {
    let one = endpoint(1);
    let two = endpoint(2);
    let controls = [&one, &one, &two, &two];
    let a = fixture(1, 0x3f80);
    let b = fixture(2, 0x3f80);
    for index in 0..4 {
        for field in 0..5 {
            let mut changed = controls[index].clone();
            match field {
                0 => changed.hidden[0] ^= 1,
                1 => changed.history[0] ^= 1,
                2 => changed.recurrent[0] ^= 1,
                3 => changed.past += 1,
                4 => changed.poisoned = true,
                _ => unreachable!(),
            }
            let mut paused = controls;
            paused[index] = &changed;
            let when = observations(controls, paused, [&a, &a, &b, &b]).unwrap();
            assert_eq!(when["status"], "invalid_observation");
            assert_eq!(when["endpoints"][index]["equal"], false);
            assert!(when.get("captures").is_none());
            assert!(when.get("comparisons").is_none());
        }
    }
}

#[test]
fn malformed_endpoint_or_trajectory_is_an_error_without_comparisons() {
    let one = endpoint(1);
    let two = endpoint(2);
    let a = fixture(1, 0);
    let b = fixture(2, 0);
    for field in 0..3 {
        let mut changed = one.clone();
        match field {
            0 => {
                changed.hidden.pop();
            }
            1 => {
                changed.history.pop();
            }
            2 => {
                changed.recurrent.pop();
            }
            _ => unreachable!(),
        }
        let controls = [&changed, &one, &two, &two];
        let when = layer00_comparison::outcome(observations(controls, controls, [&a, &a, &b, &b]));
        assert_eq!(when["status"], "error");
        assert!(when.get("report").is_none());
    }
    let controls = [&one, &one, &two, &two];
    let when = observations(controls, controls, [&b, &a, &b, &b]);
    assert!(when.is_err());
}

#[test]
fn nonfinite_bits_survive_lossless_capture_and_numeric_summary() {
    let mut a = fixture(1, 0);
    for (index, bits) in [0x7f80_u16, 0xff80, 0x7fc1].into_iter().enumerate() {
        a.normalized[index * 2..(index + 1) * 2].copy_from_slice(&bits.to_le_bytes());
    }
    let b = fixture(2, 0);
    let one = endpoint(1);
    let two = endpoint(2);
    let controls = [&one, &one, &two, &two];
    let when = observations(controls, controls, [&a, &a, &b, &b]).unwrap();
    assert_eq!(
        when["comparisons"]["A_B_row0"]["normalized"]["nonfinite_pairs"],
        3
    );
    let raw = &when["captures"]["A"]["normalized"];
    assert_eq!(
        hex::decode(raw["little_endian_hex"].as_str().unwrap()).unwrap(),
        a.normalized
    );
    assert_eq!(raw["bf16_bits"][2], 0x7fc1);
    assert_eq!(raw["digest"], digest(&a.normalized));
    assert!(serde_json::to_string(&when).is_ok());
}
