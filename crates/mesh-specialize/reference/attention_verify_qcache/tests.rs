use super::{Launch, Position, mapping};

#[test]
fn query_chunks_preserve_all_bits_when_rows_and_heads_vary() {
    for rows in [2, 3, 4, 5, 8] {
        let q: Vec<u16> = (0..rows * 6144)
            .map(|index| u16::try_from(index % 65536).unwrap())
            .collect();
        for head in 0..4 {
            let cached = mapping::cache(&q, rows, head).unwrap();
            for row in 0..rows {
                for local_head in 0..6 {
                    for channel in 0..256 {
                        assert_eq!(
                            cached[row * 1536 + local_head * 256 + channel],
                            q[row * 6144 + (head * 6 + local_head) * 256 + channel]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn staging_ownership_is_unique_when_192_threads_stride_over_chunks() {
    for rows in [2, 3, 4, 5, 8] {
        for head in 0..4 {
            let expected = mapping::chunks(rows, head).unwrap();
            let mut visits = vec![0; expected.len()];
            for thread in 0..192 {
                for chunk in (thread..rows * 6 * 32).step_by(192) {
                    let row = chunk / 192;
                    let local = chunk % 192;
                    let global = (row * 24 + head * 6 + local / 32) * 256 + local % 32 * 8;
                    let shared = 49152 + chunk * 16;
                    assert_eq!(
                        expected[chunk],
                        mapping::Chunk {
                            global_element: global,
                            shared_byte: shared
                        }
                    );
                    assert!(shared + 16 <= 73728);
                    visits[chunk] += 1;
                }
            }
            assert!(visits.iter().all(|count| *count == 1));
        }
    }
}

#[test]
fn launch_matrix_distinguishes_device_admission_from_host_long_regime() {
    for rows in [2, 3, 4, 5, 8] {
        for past in [4095, 4096, 8191, 8192, 32767] {
            let launch = Launch {
                rows,
                past,
                capacity: 40960,
                slots: 85,
                scale: 0.0625,
            };
            for position in [
                Position::Value(u32::try_from(past).unwrap()),
                Position::DeviceSnapshot(u32::try_from(past).unwrap()),
            ] {
                let admitted = launch.validate(position, [16, 32, 48]).unwrap();
                assert_eq!(admitted.host_long_regime(), past >= 4096);
                assert!(
                    Launch {
                        capacity: past + rows - 1,
                        ..launch
                    }
                    .validate(position, [16; 3])
                    .is_err()
                );
                assert!(
                    Launch {
                        capacity: past + rows,
                        ..launch
                    }
                    .validate(position, [16; 3])
                    .is_ok()
                );
                assert!(
                    Launch {
                        slots: 84,
                        ..launch
                    }
                    .validate(position, [16; 3])
                    .is_err()
                );
            }
            let ranges: Vec<_> = (0..85)
                .map(|split| launch.interval(split).unwrap())
                .collect();
            assert_eq!(ranges[0].start, 0);
            assert_eq!(ranges[84].end, past + rows);
            assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
        }
    }
}

#[test]
fn launch_rejects_malformed_intervals_positions_and_alignment() {
    let launch = Launch {
        rows: 2,
        past: 4096,
        capacity: 40960,
        slots: 85,
        scale: 0.0625,
    };
    for invalid in [
        Launch { rows: 1, ..launch },
        Launch { rows: 9, ..launch },
        Launch { past: 0, ..launch },
        Launch {
            past: usize::MAX,
            ..launch
        },
        Launch {
            capacity: 262145,
            ..launch
        },
        Launch {
            slots: 513,
            ..launch
        },
        Launch {
            scale: f32::NAN,
            ..launch
        },
        Launch {
            scale: -1.0,
            ..launch
        },
    ] {
        assert!(invalid.validate(Position::Value(4096), [16; 3]).is_err());
    }
    assert!(
        launch
            .validate(Position::DeviceSnapshot(4097), [16; 3])
            .is_err()
    );
    for bases in [[17, 16, 16], [16, 17, 16], [16, 16, 17]] {
        assert!(launch.validate(Position::Value(4096), bases).is_err());
    }
    assert!(launch.interval(85).is_err());
}
