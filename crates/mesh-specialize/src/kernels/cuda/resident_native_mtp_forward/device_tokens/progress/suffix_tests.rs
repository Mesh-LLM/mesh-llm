use super::ProducedPrefix;

fn record(id: u32) -> Vec<u8> {
    [5, 0, u32::MAX, 0x3f80, id, 0, 0, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

fn produce(prefix: &mut ProducedPrefix, count: usize) {
    let start = prefix.start_suffix(false).unwrap();
    assert_eq!((start.input, start.output), (None, 0));
    prefix.complete(start);
    for output in 1..count {
        let plan = prefix.recursive(false).unwrap();
        assert_eq!((plan.input, plan.output), (Some(output - 1), output));
        prefix.complete(plan);
    }
}

#[test]
fn suffix_starts_empty_without_a_device_seed() {
    let prefix = ProducedPrefix::new(4).unwrap();

    let start = prefix.start_suffix(false).unwrap();

    assert_eq!((start.input, start.output), (None, 0));
    assert!(prefix.validate_read(1).is_err());
    assert!(prefix.validate_round(4).is_err());
}

#[test]
fn suffix_round_reads_exactly_count_minus_one_records_once() {
    for capacity in 1..=4 {
        for count in 2..=capacity {
            let mut prefix = ProducedPrefix::new(capacity).unwrap();
            prefix.validate_suffix_round(count).unwrap();
            produce(&mut prefix, count - 1);

            let suffix = prefix.decode(&record(99).repeat(count - 1), count - 1, |_| Some(99));

            assert_eq!(suffix.unwrap(), vec![99; count - 1]);
            assert!(prefix.validate_read(count - 1).is_err());
            assert!(prefix.validate_suffix_round(count).is_ok());
        }
    }
}

#[test]
fn count_one_suffix_round_needs_neither_a_plan_nor_a_read() {
    let prefix = ProducedPrefix::new(1).unwrap();

    let ready = prefix.validate_suffix_round(1);

    assert!(ready.is_ok());
    assert!(!prefix.has_unread_seed());
    assert!(prefix.validate_read(1).is_err());
}

#[test]
fn produced_suffix_is_never_an_unread_terminal_teacher_seed() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    produce(&mut prefix, 1);

    let unread_seed = prefix.has_unread_seed();

    assert!(!unread_seed);
    assert!(prefix.validate_round(1).is_err());
    assert!(prefix.validate_suffix_round(2).is_err());
    assert!(prefix.start_suffix(false).is_err());
}

#[test]
fn shorter_suffix_reuse_cannot_read_stale_old_slots() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    produce(&mut prefix, 3);
    prefix
        .decode(&record(99).repeat(3), 3, |_| Some(99))
        .unwrap();
    produce(&mut prefix, 1);

    let stale = prefix.decode(&record(99).repeat(3), 3, |_| Some(99));

    assert!(stale.is_err());
    assert_eq!(prefix.decode(&record(99), 1, |_| Some(99)).unwrap(), [99]);
}

#[test]
fn rejected_suffix_cannot_be_replaced_by_another_generation() {
    let mut prefix = ProducedPrefix::new(4).unwrap();
    produce(&mut prefix, 1);

    let result = prefix.decode(&record(99), 1, |_| Some(42));

    assert!(result.is_err());
    assert!(prefix.start_suffix(false).is_err());
    assert!(prefix.seed(false).is_err());
}

#[test]
fn suffix_start_rejects_nested_routes() {
    let prefix = ProducedPrefix::new(4).unwrap();

    let plan = prefix.start_suffix(true);

    assert!(plan.is_err());
}

#[test]
fn recursive_span_publishes_all_slots_only_on_commit() {
    for count in 1..=2 {
        let mut prefix = ProducedPrefix::new(3).unwrap();
        produce(&mut prefix, 1);
        let plan = prefix.recursive_span(false, count).unwrap();
        assert!(prefix.validate_read(1).is_ok());
        assert!(prefix.validate_read(count + 1).is_err());

        prefix.complete(plan);

        assert_eq!((plan.input, plan.output), (Some(0), count));
        assert!(prefix.validate_read(count + 1).is_ok());
        assert!(prefix.validate_read(1).is_err());
    }
}

#[test]
fn recursive_span_rejects_missing_seed_capacity_and_nested_routes() {
    let mut prefix = ProducedPrefix::new(2).unwrap();
    assert!(prefix.recursive_span(false, 1).is_err());
    produce(&mut prefix, 1);

    for (routed, count) in [(false, 0), (false, 2), (false, 3), (true, 1)] {
        assert!(prefix.recursive_span(routed, count).is_err());
    }

    assert!(prefix.validate_read(1).is_ok());
    assert!(prefix.recursive_span(false, 1).is_ok());
}

#[test]
fn failed_recursive_span_poisoning_prevents_partial_read_and_reuse() {
    let mut prefix = ProducedPrefix::new(3).unwrap();
    produce(&mut prefix, 1);
    let _reservation = prefix.recursive_span(false, 2).unwrap();

    prefix.fail_route();

    assert!(prefix.validate_read(1).is_err());
    assert!(prefix.validate_read(3).is_err());
    assert!(prefix.recursive_span(false, 2).is_err());
    assert!(prefix.start_suffix(false).is_err());
}

#[test]
fn failed_route_prevents_read_reuse_and_append_for_both_origins() {
    for seed in [true, false] {
        let mut prefix = ProducedPrefix::new(4).unwrap();
        let plan = if seed {
            prefix.seed(false)
        } else {
            prefix.start_suffix(false)
        }
        .unwrap();
        prefix.complete(plan);

        prefix.fail_route();

        assert!(prefix.validate_read(1).is_err());
        assert!(prefix.seed(false).is_err());
        assert!(prefix.start_suffix(false).is_err());
        assert!(prefix.recursive(false).is_err());
        assert!(prefix.validate_round(1).is_err());
        assert!(prefix.validate_suffix_round(1).is_err());
    }
}
