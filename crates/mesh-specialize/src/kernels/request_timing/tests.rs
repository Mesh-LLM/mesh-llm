use super::*;

fn timing() -> RequestTiming {
    RequestTiming::new(TimingContract::RawIdsCallReturnV2, 100)
}

fn group(ordinal: usize, count: usize, terminal: bool) -> CompletedGroup {
    CompletedGroup {
        ordinal,
        cumulative_retained_outputs: count,
        terminal,
        completion_policy: CompletionPolicy::HostObserved,
    }
}

#[test]
fn selector_is_strict_and_defaults_to_legacy() {
    assert_eq!(BenchmarkTiming::parse(None), Ok(BenchmarkTiming::Legacy));
    assert_eq!("legacy".parse(), Ok(BenchmarkTiming::Legacy));
    assert_eq!("raw-ids-v2".parse(), Ok(BenchmarkTiming::RawIdsV2));
    for invalid in ["", "raw-ids-call-return-v2", "RAW-IDS-V2", " legacy", "v2"] {
        assert_eq!(
            BenchmarkTiming::parse(Some(invalid)),
            Err(TimingError::UnknownSelector)
        );
    }
}

#[test]
fn completed_warmup_and_measured_request_share_one_clock_domain() {
    // Subscribe through the same clock before either request; no timing delays.
    let mut warmup = RequestTiming::new(TimingContract::RawIdsCallReturnV2, monotonic_now_ns());
    warmup
        .record_ready_group(group(0, 2, true), monotonic_now_ns())
        .unwrap();
    warmup.record_result_return(monotonic_now_ns()).unwrap();
    let warmup = warmup.finish().unwrap();
    let mut measured = RequestTiming::new(TimingContract::RawIdsCallReturnV2, monotonic_now_ns());
    measured
        .record_ready_group(group(0, 2, true), monotonic_now_ns())
        .unwrap();
    measured.record_result_return(monotonic_now_ns()).unwrap();
    let measured = measured.finish().unwrap();
    assert!(warmup.result_return_ns <= measured.request_enter_ns);
    assert!(measured.request_enter_ns <= measured.result_return_ns);
}

#[test]
fn return_clock_includes_preparation_capture_and_draft_work_not_later_release() {
    let mut timing = timing();
    // Entry 100; prepare/capture/draft work precedes first publication at 900.
    timing.record_ready_group(group(0, 1, false), 900).unwrap();
    // Further capture before the second group remains inside request wall.
    timing.record_ready_group(group(1, 5, true), 1500).unwrap();
    timing.record_result_return(1700).unwrap();
    timing.record_readers_complete(2200).unwrap();
    timing.record_owners_released(3000).unwrap();

    let report = timing.finish().unwrap();
    assert_eq!(report.request_wall_ns, 1600);
    assert_eq!(report.accepted_output_wall_ns, Some(600));
    assert_eq!(report.result_return_ns, 1700);
    assert_eq!(report.readers_complete_ns, Some(2200));
    assert_eq!(report.owners_released_ns, Some(3000));
}

#[test]
fn delayed_final_drain_before_return_remains_in_primary_interval() {
    let mut timing = timing();
    timing.record_ready_group(group(0, 2, true), 200).unwrap();
    timing.record_readers_complete(800).unwrap();
    timing.record_owners_released(900).unwrap();
    timing.record_result_return(1000).unwrap();
    let report = timing.finish().unwrap();
    assert_eq!(report.request_wall_ns, 900);
    assert_eq!(report.last_accepted_output_ns, Some(200));
}

#[test]
fn return_does_not_require_physical_completion_or_release() {
    let mut timing = timing();
    timing.record_ready_group(group(0, 1, true), 110).unwrap();
    timing.record_result_return(120).unwrap();
    let report = timing.finish().unwrap();
    assert_eq!(report.readers_complete_ns, None);
    assert_eq!(report.owners_released_ns, None);
    assert_eq!(report.accepted_output_wall_ns, Some(0));
    let json = serde_json::to_value(report).unwrap();
    assert_eq!(json["contract"], "raw-ids-call-return-v2");
    assert_eq!(json["request_wall_ns"], 20);
    assert_eq!(json["groups"][0]["completion_policy"], "host-observed");
    assert!(json["readers_complete_ns"].is_null());
}

#[test]
fn off_mtp1_mtp4_grouping_and_tails_preserve_actual_counts() {
    for depth in [0, 1, 4] {
        for budget in 2..=6 {
            let mut timing = timing();
            let mut count = 1;
            let mut ordinal = 0;
            timing
                .record_ready_group(group(ordinal, count, false), 110)
                .unwrap();
            while count < budget {
                count = (count + depth + 1).min(budget);
                ordinal += 1;
                timing
                    .record_ready_group(group(ordinal, count, count == budget), 120)
                    .unwrap();
            }
            timing.record_result_return(130).unwrap();
            let report = timing.finish().unwrap();
            assert_eq!(report.retained_outputs, budget);
            assert_eq!(report.groups.len(), ordinal + 1);
            assert_eq!(report.accepted_output_wall_ns, Some(10));
        }
    }
}

#[test]
fn eos_first_or_inside_group_closes_publication() {
    for retained_before_eos in [1, 3] {
        let mut timing = timing();
        timing
            .record_ready_group(group(0, retained_before_eos, true), 110)
            .unwrap();
        assert_eq!(
            timing.record_ready_group(group(1, 9, false), 111),
            Err(TimingError::PublicationClosed)
        );
        timing.record_result_return(120).unwrap();
        assert_eq!(
            timing.finish().unwrap().retained_outputs,
            retained_before_eos
        );
    }
}

#[test]
fn repeated_token_values_are_not_duplicate_publications() {
    let returned_ids = [7, 7, 7, 7];
    let mut timing = timing();
    for (index, _) in returned_ids.iter().enumerate() {
        timing
            .record_ready_group(group(index, index + 1, index == 3), 110)
            .unwrap();
    }
    timing.record_result_return(110).unwrap();
    let report = timing.finish().unwrap();
    assert_eq!(report.retained_outputs, returned_ids.len());
    assert_eq!(report.accepted_output_wall_ns, Some(0));
}

#[test]
fn no_output_has_no_accepted_clock_and_empty_terminal_does_not_extend_it() {
    for count in [0, 1] {
        let mut timing = timing();
        let ordinal = if count == 1 {
            timing.record_ready_group(group(0, 1, false), 110).unwrap();
            1
        } else {
            0
        };
        timing
            .record_ready_group(group(ordinal, count, true), 120)
            .unwrap();
        timing.record_result_return(130).unwrap();
        let report = timing.finish().unwrap();
        assert_eq!(report.first_accepted_output_ns, (count == 1).then_some(110));
        assert_eq!(report.last_accepted_output_ns, (count == 1).then_some(110));
    }
}

#[test]
fn invalid_group_order_and_count_do_not_mutate_state() {
    let mut timing = timing();
    assert_eq!(
        timing.record_ready_group(group(1, 1, false), 110),
        Err(TimingError::WrongOrdinal {
            expected: 0,
            actual: 1
        })
    );
    assert_eq!(
        timing.record_ready_group(group(0, 0, false), 110),
        Err(TimingError::EmptyNonterminalGroup)
    );
    timing.record_ready_group(group(0, 2, false), 110).unwrap();
    assert_eq!(
        timing.record_ready_group(group(0, 3, false), 120),
        Err(TimingError::WrongOrdinal {
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(
        timing.record_ready_group(group(1, 1, true), 120),
        Err(TimingError::RetainedCountDecreased)
    );
    timing.record_ready_group(group(1, 2, true), 110).unwrap();
    timing.record_result_return(110).unwrap();
    assert_eq!(timing.finish().unwrap().groups.len(), 2);
}

#[test]
fn every_event_rejects_backwards_clock_and_equal_nanoseconds_are_legal() {
    let backwards = Err(TimingError::NonmonotonicTimestamp {
        previous_ns: 100,
        at_ns: 99,
    });
    let mut timing = timing();
    assert_eq!(timing.record_ready_group(group(0, 1, true), 99), backwards);
    assert_eq!(timing.record_result_return(99), backwards);
    assert_eq!(timing.record_readers_complete(99), backwards);
    assert_eq!(timing.record_owners_released(99), backwards);
    timing.record_ready_group(group(0, 1, true), 100).unwrap();
    timing.record_result_return(100).unwrap();
    timing.record_readers_complete(100).unwrap();
    timing.record_owners_released(100).unwrap();
    assert_eq!(timing.finish().unwrap().request_wall_ns, 0);
}

#[test]
fn missing_and_duplicate_boundaries_fail_closed() {
    assert_eq!(timing().finish(), Err(TimingError::MissingResultReturn));
    let mut timing = timing();
    assert_eq!(
        timing.record_result_return(110),
        Err(TimingError::MissingTerminal)
    );
    assert_eq!(
        timing.record_owners_released(110),
        Err(TimingError::MissingReadersComplete)
    );
    timing.record_ready_group(group(0, 1, true), 110).unwrap();
    timing.record_result_return(120).unwrap();
    assert_eq!(
        timing.record_result_return(121),
        Err(TimingError::DuplicateResultReturn)
    );
    timing.record_readers_complete(130).unwrap();
    assert_eq!(
        timing.record_readers_complete(131),
        Err(TimingError::DuplicateReadersComplete)
    );
    timing.record_owners_released(140).unwrap();
    assert_eq!(
        timing.record_owners_released(141),
        Err(TimingError::DuplicateOwnersReleased)
    );
}

#[test]
fn failure_cleanup_cannot_publish_or_become_successful_return() {
    let mut timing = timing();
    timing.record_ready_group(group(0, 1, false), 110).unwrap();
    timing.record_readers_complete(120).unwrap();
    assert_eq!(
        timing.record_ready_group(group(1, 2, true), 130),
        Err(TimingError::PublicationClosed)
    );
    timing.record_owners_released(140).unwrap();
    assert_eq!(
        timing.record_ready_group(group(1, 2, true), 150),
        Err(TimingError::PublicationClosed)
    );
    assert_eq!(
        timing.record_result_return(160),
        Err(TimingError::MissingTerminal)
    );
    assert_eq!(timing.finish(), Err(TimingError::MissingResultReturn));
}

#[test]
fn completion_witness_is_serialized_without_inventing_request_completion() {
    let mut timing = timing();
    let mut receipt = group(0, 2, true);
    receipt.completion_policy = CompletionPolicy::ReadersSynchronized;
    timing.record_ready_group(receipt, 110).unwrap();
    timing.record_result_return(120).unwrap();
    let report = serde_json::to_value(timing.finish().unwrap()).unwrap();
    assert_eq!(
        report["groups"][0]["completion_policy"],
        "readers-synchronized"
    );
    assert!(report["readers_complete_ns"].is_null());
}

#[test]
fn nanosecond_extremes_do_not_overflow_interval_arithmetic() {
    let mut timing = RequestTiming::new(TimingContract::RawIdsCallReturnV2, 0);
    timing
        .record_ready_group(group(0, 0, true), u64::MAX)
        .unwrap();
    timing.record_result_return(u64::MAX).unwrap();
    assert_eq!(timing.finish().unwrap().request_wall_ns, u64::MAX);
}
