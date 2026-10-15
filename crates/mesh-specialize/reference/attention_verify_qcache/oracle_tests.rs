use super::{Launch, compare, partials, run};
use crate::entry_reference::{bf16_to_f32, round_bf16};

fn fixture(rows: usize, past: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>, Launch) {
    let launch = Launch {
        rows,
        past,
        capacity: past + rows + 7,
        slots: 85,
        scale: 0.0625,
    };
    let q = (0..rows * 6144)
        .map(|index| round_bf16(f32::from(i16::try_from(index % 17).unwrap() - 8) / 32.0))
        .collect();
    let mut k = vec![0x7fc0; launch.capacity * 1024];
    let mut v = vec![0x7fc0; launch.capacity * 1024];
    for index in 0..(past + rows) * 1024 {
        k[index] = round_bf16(f32::from(i16::try_from(index % 23).unwrap() - 11) / 64.0);
        v[index] = round_bf16(f32::from(i16::try_from(index % 19).unwrap() - 9) / 8.0);
    }
    (q, k, v, launch)
}

#[test]
fn signed_nonuniform_partials_match_complete_fp64_when_causal_tiles_have_tails() {
    let (q, k, v, launch) = fixture(3, 31);
    let expected = run(&q, (&k, &v), launch).unwrap();
    let mut raw = Vec::new();
    for row in 0..launch.rows {
        for query_head in 0..24 {
            let query = &q[(row * 24 + query_head) * 256..(row * 24 + query_head + 1) * 256];
            let records: Vec<_> = (0..launch.slots)
                .map(|split| {
                    partials::record(
                        partials::Head {
                            query,
                            keys: &k,
                            values: &v,
                            kv_head: query_head / 6,
                            visible: launch.past + row + 1,
                            scale: launch.scale,
                        },
                        launch.interval(split).unwrap(),
                    )
                    .unwrap()
                })
                .collect();
            let maximum = records
                .iter()
                .map(|record| record[0])
                .fold(f64::NEG_INFINITY, f64::max);
            let denominator: f64 = records
                .iter()
                .filter(|record| record[1] > 0.0)
                .map(|record| record[1] * (record[0] - maximum).exp())
                .sum();
            for channel in 0..256 {
                let numerator: f64 = records
                    .iter()
                    .filter(|record| record[1] > 0.0)
                    .map(|record| record[channel + 2] * (record[0] - maximum).exp())
                    .sum();
                raw.push((numerator / denominator) as f32);
            }
        }
    }
    let bits: Vec<_> = raw.iter().copied().map(round_bf16).collect();
    assert_eq!(compare(&raw, &bits, &expected).unwrap()["all_passed"], true);
}

#[test]
fn uniform_scores_have_hand_computed_gqa_means_when_future_capacity_is_poisoned() {
    let (mut q, mut k, mut v, launch) = fixture(5, 32);
    q.fill(0x8000);
    k[..(launch.past + launch.rows) * 1024].fill(0);
    for token in 0..launch.past + launch.rows {
        for head in 0..4 {
            v[(token * 4 + head) * 256..(token * 4 + head + 1) * 256].fill(round_bf16(
                f32::from(i16::try_from(token * 2 + head * 16).unwrap()) - 64.0,
            ));
        }
    }
    let actual = run(&q, (&k, &v), launch).unwrap();
    for row in 0..launch.rows {
        for head in 0..24 {
            let expected =
                f32::from(i16::try_from(launch.past + row + head / 6 * 16).unwrap()) - 64.0;
            assert!(
                actual.unrounded[(row * 24 + head) * 256..(row * 24 + head + 1) * 256]
                    .iter()
                    .all(|value| (*value - expected).abs() < 1.0e-6)
            );
        }
    }
}

#[test]
fn empty_or_causally_masked_partials_are_neutral_without_reading_poison() {
    let query = vec![0x7fc0; 256];
    let poison = vec![0x7fc0; 64 * 1024];
    for interval in [0..0, 32..64] {
        let actual = partials::record(
            partials::Head {
                query: &query,
                keys: &poison,
                values: &poison,
                kv_head: 3,
                visible: 31,
                scale: 0.0625,
            },
            interval,
        )
        .unwrap();
        assert_eq!(actual[0], f64::NEG_INFINITY);
        assert!(actual[1..].iter().all(|value| value.to_bits() == 0));
    }
}

#[test]
fn partial_oracle_rejects_reversed_and_out_of_capacity_intervals() {
    let (q, k, v, launch) = fixture(2, 31);
    for (begin, end) in [(34, 33), (0, launch.capacity + 1)] {
        assert!(
            partials::record(
                partials::Head {
                    query: &q[..256],
                    keys: &k,
                    values: &v,
                    kv_head: 0,
                    visible: 32,
                    scale: 0.0625
                },
                begin..end
            )
            .is_err()
        );
    }
}

#[test]
fn output_gate_rejects_raw_drift_and_wrong_bf16_rounding() {
    let (q, k, v, launch) = fixture(2, 1);
    let expected = run(&q, (&k, &v), launch).unwrap();
    let mut raw = expected.unrounded.clone();
    raw[0] += 1.0;
    assert_eq!(
        compare(&raw, &expected.output, &expected).unwrap()["all_passed"],
        false
    );
    let mut bits = expected.output.clone();
    bits[0] ^= 1;
    assert!(bf16_to_f32(bits[0]).is_finite());
    assert_eq!(
        compare(&expected.unrounded, &bits, &expected).unwrap()["all_passed"],
        false
    );
}

#[test]
fn replayed_query_chunks_match_complete_oracle_when_past_advances() {
    let (q, k, v, launch) = fixture(4, 31);
    let whole = run(&q, (&k, &v), launch).unwrap();
    let mut replay = Vec::new();
    for offset in [0, 2] {
        let chunk = Launch {
            rows: 2,
            past: launch.past + offset,
            ..launch
        };
        let output = run(&q[offset * 6144..(offset + 2) * 6144], (&k, &v), chunk).unwrap();
        replay.extend(output.unrounded);
    }
    assert_eq!(whole.unrounded, replay);
}

#[test]
fn complete_oracle_rejects_short_extents_and_visible_poison() {
    let (q, mut k, v, launch) = fixture(2, 31);
    assert!(run(&q[..q.len() - 1], (&k, &v), launch).is_err());
    assert!(run(&q, (&k[..k.len() - 1], &v), launch).is_err());
    assert!(run(&q, (&k, &v[..v.len() - 1]), launch).is_err());
    k[0] = 0x7fc0;
    assert!(run(&q, (&k, &v), launch).is_err());
}
