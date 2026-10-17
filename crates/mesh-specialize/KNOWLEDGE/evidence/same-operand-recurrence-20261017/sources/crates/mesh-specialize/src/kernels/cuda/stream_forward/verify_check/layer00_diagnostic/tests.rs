use super::*;

fn fixture(rows: usize) -> Operands {
    Operands::new(
        rows,
        [
            vec![0; rows * 8192],
            vec![0; rows * 12288],
            vec![0; rows * 96],
            vec![0; rows * 192],
        ],
    )
    .unwrap()
}

fn control() -> Endpoint {
    Endpoint {
        hidden: vec![0; 2],
        history: vec![0; 2],
        recurrent: vec![0; 4],
        past: 106,
        poisoned: false,
    }
}

#[test]
fn admission_rejects_every_unsupported_class() {
    for rejection in 0..12 {
        let mut given = Admission {
            geometry: [5120, 16, 48, 128],
            rows: [2, 2],
            bf16: true,
            context: true,
            cursor: true,
            live_recurrence: true,
            preparation: true,
            projection: true,
            gated_norm: true,
            weights: true,
            alignment: true,
        };
        assert!(given.check().is_ok());
        match rejection {
            0 => given.geometry[0] = 4096,
            1 => given.rows[0] = 3,
            2 => given.rows[1] = 1,
            3 => given.bf16 = false,
            4 => given.context = false,
            5 => given.cursor = false,
            6 => given.live_recurrence = false,
            7 => given.preparation = false,
            8 => given.projection = false,
            9 => given.gated_norm = false,
            10 => given.weights = false,
            11 => given.alignment = false,
            _ => unreachable!(),
        }
        let when = given.check();
        assert!(when.is_err(), "rejection {rejection}");
    }
}

#[test]
fn v_packing_preserves_distinct_rows_channels_and_exact_bits() {
    let given: Vec<u8> = (0..2_u16)
        .flat_map(|row| {
            (0..10240_u16).flat_map(move |channel| (row * 16384 + channel).to_le_bytes())
        })
        .collect();
    let when: Vec<_> = (0..2)
        .flat_map(|row| given[v_range(row, 2, given.len()).unwrap()].iter().copied())
        .collect();
    for row in 0..2 {
        for channel in 0..6144 {
            let index = (row * 6144 + channel) * 2;
            assert_eq!(
                u16::from_le_bytes([when[index], when[index + 1]]),
                u16::try_from(row * 16384 + 4096 + channel).unwrap()
            );
        }
    }
}

#[test]
fn ranges_reject_bad_extents_and_overflow() {
    let given = 1024;
    assert_eq!(range(given, 100, given + 8, 16).unwrap(), 8..24);
    assert!(range(given, 100, given - 1, 2).is_err());
    assert!(range(given, 100, given + 99, 2).is_err());
    assert!(range(0, usize::MAX, 1, usize::MAX).is_err());
    assert!(v_range(0, usize::MAX, 0).is_err());
    assert!(v_range(0, 1, 16).is_err());
    assert!(v_range(0, 0, 0).is_err());
    assert!(v_range(2, 2, 40960).is_err());
    assert!(
        Operands::new(
            1,
            [vec![0; 8191], vec![0; 20480], vec![0; 96], vec![0; 192]]
        )
        .is_err()
    );
}

#[test]
fn row_pairing_preserves_raw_fp32_and_bf16_coordinates() {
    let given = fixture(1);
    let mut other = fixture(2);
    other.k[8192 + 128 * 4..8192 + 129 * 4].copy_from_slice(&0x3f800001_u32.to_le_bytes());
    other.v[12288 + 129 * 2..12288 + 130 * 2].copy_from_slice(&0x3f81_u16.to_le_bytes());
    let when = given.compare_rows(&other, [0, 1]).unwrap();
    assert_eq!(when["K"]["first_difference"]["right_bits"], 0x3f800001_u32);
    assert_eq!(when["K"]["neighborhood"][2]["coordinates"]["head"], 1);
    assert_eq!(when["V"]["first_difference"]["right_bits"], 0x3f81);
    assert_eq!(
        given.compare_rows(&other, [0, 0]).unwrap()["K"]["equal_bits"],
        true
    );
    assert!(given.compare_rows(&other, [1, 0]).is_err());
}

#[test]
fn every_endpoint_field_suppresses_operand_observations_when_changed() {
    let given = control();
    let a = fixture(1);
    let b = fixture(2);
    for field in 0..5 {
        let mut changed = given.clone();
        match field {
            0 => changed.hidden[0] ^= 1,
            1 => changed.history[0] ^= 1,
            2 => changed.recurrent[0] ^= 1,
            3 => changed.past += 1,
            4 => changed.poisoned = true,
            _ => unreachable!(),
        }
        for index in 0..4 {
            let mut paused = [&given; 4];
            paused[index] = &changed;
            let when = observations([&given; 4], paused, [&a, &a, &b, &b]).unwrap();
            assert_eq!(when["status"], "invalid_observation");
            assert_eq!(when["endpoints"][index]["equal"], false);
            assert!(when.get("A_B_row0").is_none());
            assert!(when.get("A2_B_row1").is_none());
        }
    }
}

#[test]
fn valid_endpoints_publish_both_row_pairs_and_nonfinite_statistics() {
    let given = control();
    let mut a = fixture(1);
    a.decay[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    let b = fixture(2);
    let when = observations([&given; 4], [&given; 4], [&a, &a, &b, &b]).unwrap();
    assert_eq!(when["status"], "valid_observation");
    assert_eq!(when["A_B_row0"]["decay"]["nonfinite_pairs"], 1);
    assert_eq!(when["A2_B_row1"]["decay"]["nonfinite_pairs"], 1);
    assert_eq!(when["B_R_row1"]["K"]["equal_bits"], true);
    assert!(serde_json::to_string(&when).is_ok());
}
