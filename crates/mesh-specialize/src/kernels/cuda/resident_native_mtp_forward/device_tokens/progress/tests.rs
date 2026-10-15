use super::ProducedPrefix;

fn bytes(count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|row| {
            let row = u32::try_from(row).unwrap();
            [
                row,
                0,
                u32::MAX,
                0x3f80,
                row + 7,
                0,
                0xdead_beef,
                0xdead_beef,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
        })
        .collect()
}

fn map(row: usize) -> Option<u32> {
    u32::try_from(row).ok().map(|row| row + 7)
}

fn produce(prefix: &mut ProducedPrefix, count: usize) {
    let seed = prefix.seed(false).unwrap();
    assert_eq!((seed.input, seed.output), (None, 0));
    prefix.complete(seed);
    for output in 1..count {
        let plan = prefix.recursive(false).unwrap();
        assert_eq!((plan.input, plan.output), (Some(output - 1), output));
        prefix.complete(plan);
    }
}

#[test]
fn consumes_exact_produced_prefix_for_each_capacity_and_count() {
    for capacity in 1..=4 {
        for count in 1..=capacity {
            let mut prefix = ProducedPrefix::new(capacity).unwrap();
            produce(&mut prefix, count);

            let proposals = prefix.decode(&bytes(count), count, map).unwrap();

            assert_eq!(proposals, [7, 8, 9, 10][..count]);
            assert!(!prefix.has_unread_seed());
            assert!(prefix.validate_read(count).is_err());
            assert!(prefix.seed(false).is_ok());
        }
    }
}

#[test]
fn shortened_reuse_rejects_stale_suffix_even_when_old_records_are_valid() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    let old = bytes(4);
    for count in [4, 1, 3] {
        produce(&mut prefix, count);

        let result = prefix.decode(&old[..count * 32], count, map);

        assert_eq!(result.unwrap(), [7, 8, 9, 10][..count]);
        assert!(prefix.decode(&old, 4, map).is_err());
    }
    produce(&mut prefix, 1);

    let stale_suffix = prefix.decode(&old, 4, map);

    assert!(stale_suffix.is_err());
    assert!(prefix.has_unread_seed());
    assert!(prefix.decode(&old[..32], 1, map).is_ok());
}

#[test]
fn recursion_and_read_reject_an_unproduced_seed() {
    let prefix = ProducedPrefix::new(4).unwrap();

    let recursive = prefix.recursive(false);
    let read = prefix.validate_read(1);

    assert!(recursive.is_err());
    assert!(read.is_err());
    assert!(!prefix.has_unread_seed());
}

#[test]
fn seed_plan_does_not_publish_before_forward_completes() {
    let prefix = ProducedPrefix::new(4).unwrap();

    let _planned = prefix.seed(false).unwrap();

    assert!(!prefix.has_unread_seed());
    assert!(prefix.validate_read(1).is_err());
}

#[test]
fn rejects_seed_overwrite_and_append_past_capacity() {
    for capacity in 1..=4 {
        let mut prefix = ProducedPrefix::new(capacity).unwrap();
        produce(&mut prefix, capacity);

        let seed = prefix.seed(false);
        let recursive = prefix.recursive(false);

        assert!(seed.is_err());
        assert!(recursive.is_err());
        assert!(prefix.validate_read(capacity).is_ok());
    }
}

#[test]
fn rejects_nested_plans_without_changing_progress() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    assert!(prefix.seed(true).is_err());
    produce(&mut prefix, 1);

    let recursive = prefix.recursive(true);

    assert!(recursive.is_err());
    assert!(prefix.has_unread_seed());
    assert!(prefix.validate_read(1).is_ok());
}

#[test]
fn rejects_invalid_capacity_and_round_counts() {
    for capacity in [0, 5, usize::MAX] {
        assert!(ProducedPrefix::new(capacity).is_err());
    }
    let mut prefix = ProducedPrefix::new(4).unwrap();
    produce(&mut prefix, 1);

    let results = [0, 5, usize::MAX].map(|count| prefix.validate_round(count));

    assert!(results.into_iter().all(|result| result.is_err()));
    for count in 1..=4 {
        assert!(prefix.validate_round(count).is_ok());
    }
}

#[test]
fn partial_generation_cannot_start_another_round_or_read_a_shorter_prefix() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    produce(&mut prefix, 2);

    let round = prefix.validate_round(4);
    let read = prefix.validate_read(1);

    assert!(round.is_err());
    assert!(read.is_err());
    assert!(!prefix.has_unread_seed());
    assert!(prefix.validate_read(2).is_ok());
}

#[test]
fn invalid_seed_does_not_authorize_reuse() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    produce(&mut prefix, 1);
    let mut record = bytes(1);
    record[4..8].copy_from_slice(&1_u32.to_le_bytes());
    record[8..12].copy_from_slice(&3_u32.to_le_bytes());

    let error = prefix.decode(&record, 1, map).unwrap_err();

    assert_eq!(error.root_cause().to_string(), "nonfinite logit at 3");
    assert!(prefix.has_unread_seed());
    assert!(prefix.seed(false).is_err());
}

#[test]
fn successful_terminal_read_leaves_no_unread_seed() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    produce(&mut prefix, 1);

    prefix.decode(&bytes(1), 1, map).unwrap();

    assert!(!prefix.has_unread_seed());
    assert!(prefix.recursive(false).is_err());
    assert!(prefix.validate_round(1).is_err());
}

#[test]
fn truncated_readback_does_not_authorize_another_generation() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    produce(&mut prefix, 3);

    let result = prefix.decode(&bytes(2), 3, map);

    assert!(result.is_err());
    assert!(prefix.validate_read(3).is_ok());
    assert!(prefix.seed(false).is_err());
}
