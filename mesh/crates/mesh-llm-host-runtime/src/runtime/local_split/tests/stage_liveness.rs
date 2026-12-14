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

#[test]
fn a_lost_node_that_stays_connected_is_not_returning() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(1, false);
    assert!(liveness.returning(&[0, 1]).is_empty());
    assert!(liveness.returning(&[0, 1]).is_empty());
    assert_eq!(liveness.lost(), &[1]);
}

#[test]
fn a_lost_node_that_left_and_came_back_is_returning_until_restored() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(1, false);
    assert!(liveness.returning(&[0]).is_empty());
    // Back under the same ID; it stays lost until it answers.
    assert_eq!(liveness.returning(&[0, 1]), vec![1]);
    assert_eq!(liveness.lost(), &[1]);
    // It did not answer: still returning on the next replan.
    assert_eq!(liveness.returning(&[0, 1]), vec![1]);
    liveness.restore(&1);
    assert!(liveness.lost().is_empty());
    assert!(liveness.returning(&[0, 1]).is_empty());
    // Restored with a fresh count: a single miss does not lose it again.
    assert_eq!(liveness.record(1, false), None);
    assert_eq!(liveness.record(1, false), Some(2));
    // And it has to leave again before it can return again.
    assert!(liveness.returning(&[0, 1]).is_empty());
}

#[test]
fn clear_forgets_departed_nodes() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(1, false);
    liveness.returning(&[0]);
    liveness.clear();
    liveness.record(1, false);
    liveness.record(1, false);
    assert!(liveness.returning(&[0, 1]).is_empty());
}

/// A replan's inventory request to a peer that just died waits out its full
/// timeout. The probe has to keep going meanwhile and drop the collection as
/// soon as the stage is declared lost, instead of waiting for it.
#[tokio::test(start_paused = true)]
async fn a_stage_lost_during_a_replan_collection_drops_the_collection() {
    let started = tokio::time::Instant::now();
    let mut rounds = 0u32;
    let collected = collect_unless_stage_lost(
        std::future::pending::<()>(),
        Duration::from_secs(5),
        &mut rounds,
        |rounds| {
            Box::pin(async move {
                *rounds += 1;
                if *rounds == 1 {
                    ProbeRound::Next(Duration::from_millis(500))
                } else {
                    ProbeRound::Lost
                }
            })
        },
    )
    .await;
    assert_eq!(collected, None);
    assert_eq!(rounds, 2);
    assert_eq!(started.elapsed(), Duration::from_millis(5_500));
}

#[tokio::test(start_paused = true)]
async fn a_replan_collection_that_ends_first_is_kept() {
    let mut rounds = 0u32;
    let collected = collect_unless_stage_lost(
        async {
            tokio::time::sleep(Duration::from_secs(12)).await;
            "snapshot"
        },
        Duration::from_secs(5),
        &mut rounds,
        |rounds| {
            Box::pin(async move {
                *rounds += 1;
                ProbeRound::Next(Duration::from_secs(5))
            })
        },
    )
    .await;
    assert_eq!(collected, Some("snapshot"));
    assert_eq!(rounds, 2);
}
