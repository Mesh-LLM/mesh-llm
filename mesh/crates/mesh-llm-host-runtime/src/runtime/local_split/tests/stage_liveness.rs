use super::*;

#[test]
fn a_stage_is_lost_after_two_failed_round_trips_in_a_row() {
    let mut liveness = StageLiveness::default();
    assert_eq!(liveness.record(1u8, false), None);
    assert!(!liveness.is_lost(&1));
    assert_eq!(liveness.record(1, false), Some(2));
    assert!(liveness.is_lost(&1));
    assert_eq!(liveness.lost(), &[1]);
}

#[test]
fn an_answer_resets_the_failure_count() {
    let mut liveness = StageLiveness::default();
    assert_eq!(liveness.record(1u8, false), None);
    assert_eq!(liveness.record(1, true), None);
    assert_eq!(liveness.record(1, false), None);
    assert!(liveness.lost().is_empty());
}

#[test]
fn a_lost_stage_is_reported_once_and_stays_lost() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    assert_eq!(liveness.record(1, false), Some(2));
    assert_eq!(liveness.record(1, false), None);
    assert_eq!(liveness.record(1, true), None);
    assert_eq!(liveness.lost(), &[1]);
}

#[test]
fn stages_are_counted_apart_and_clear_forgets_them() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(2, false);
    liveness.record(2, false);
    assert_eq!(liveness.lost(), &[2]);
    liveness.clear();
    assert!(liveness.lost().is_empty());
    assert_eq!(liveness.record(1, false), None);
}

#[test]
fn a_missed_round_trip_makes_a_suspect_until_answered_or_lost() {
    let mut liveness = StageLiveness::default();
    assert!(!liveness.has_suspects());
    liveness.record(1u8, false);
    assert!(liveness.has_suspects());
    liveness.record(1, true);
    assert!(!liveness.has_suspects());
    liveness.record(1, false);
    liveness.record(1, false);
    assert_eq!(liveness.lost(), &[1]);
    assert!(!liveness.has_suspects());
}
