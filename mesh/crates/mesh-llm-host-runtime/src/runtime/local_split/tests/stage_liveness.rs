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

/// What `debounce_observing_membership` sees: a lost node and the mesh
/// membership the observer reads.
struct MembershipFixture {
    liveness: StageLiveness<u8>,
    connected: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
}

fn observe_fixture(
    fixture: &mut MembershipFixture,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>> {
    Box::pin(async move {
        let connected = fixture.connected.lock().unwrap().clone();
        fixture.liveness.observe(&connected);
    })
}

/// A lost worker that drops and reconnects under the same ID inside the
/// stability window is back before the replan's snapshot. The departure seen
/// during the window must still make it a returning node.
#[tokio::test(start_paused = true)]
async fn a_fast_same_id_reconnect_inside_the_window_is_still_returning() {
    let connected = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8, 1]));
    let mut fixture = MembershipFixture {
        liveness: StageLiveness::default(),
        connected: connected.clone(),
    };
    fixture.liveness.record(1, false);
    fixture.liveness.record(1, false);
    let (peer_tx, mut peer_rx) = tokio::sync::watch::channel(2usize);

    // The change that starts the window: the worker just left.
    connected.lock().unwrap().retain(|node| *node != 1);
    peer_tx.send(1).unwrap();
    peer_rx.borrow_and_update();
    let flapper = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        connected.lock().unwrap().push(1);
        peer_tx.send(2).unwrap();
        peer_tx
    });
    debounce_observing_membership(
        &mut peer_rx,
        Duration::from_secs(1),
        &mut fixture,
        observe_fixture,
    )
    .await;
    let _peer_tx = flapper.await.unwrap();

    assert_eq!(fixture.liveness.returning(&[0, 1]), vec![1]);
}

/// The same reconnect missed by the window: only the final snapshot is
/// taken, so the node looks continuously present and stays excluded.
#[test]
fn a_reconnect_seen_only_in_the_final_snapshot_is_not_returning() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(1, false);
    assert!(liveness.returning(&[0, 1]).is_empty());
}

/// Changes inside the window extend nothing: it ends at its deadline.
#[tokio::test(start_paused = true)]
async fn the_window_ends_at_its_deadline_despite_further_changes() {
    let mut fixture = MembershipFixture {
        liveness: StageLiveness::default(),
        connected: std::sync::Arc::new(std::sync::Mutex::new(vec![0u8])),
    };
    let (peer_tx, mut peer_rx) = tokio::sync::watch::channel(0usize);
    let chatter = tokio::spawn(async move {
        for count in 1..100 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            if peer_tx.send(count).is_err() {
                break;
            }
        }
    });
    let started = tokio::time::Instant::now();
    debounce_observing_membership(
        &mut peer_rx,
        Duration::from_secs(1),
        &mut fixture,
        observe_fixture,
    )
    .await;
    assert_eq!(started.elapsed(), Duration::from_secs(1));
    drop(peer_rx);
    chatter.await.unwrap();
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
