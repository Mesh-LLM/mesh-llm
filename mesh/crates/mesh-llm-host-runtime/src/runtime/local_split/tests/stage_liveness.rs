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

/// Three stages, A (0), B (1) and C (2). B stays connected but stalls past
/// both probe deadlines, status and gossip alike, so it is lost while A and
/// C keep the split running. B never leaves, so `returning` never brings it
/// back; the bounded retries on the liveness tick do, at the first retry
/// after the stall ends.
#[tokio::test(start_paused = true)]
async fn a_stalled_worker_that_stays_connected_rejoins_after_the_stall() {
    let started = tokio::time::Instant::now();
    let stalled_for = Duration::from_secs(100);
    let connected = [0u8, 1, 2];
    let mut liveness = StageLiveness::default();
    liveness.record(1, false);
    assert_eq!(liveness.record(1, false), Some(2));

    let mut rejoined_at = None;
    while started.elapsed() < Duration::from_secs(600) {
        tokio::time::advance(Duration::from_secs(5)).await;
        let now = tokio::time::Instant::now();
        assert!(liveness.returning(&connected).is_empty());
        for (node, attempt) in liveness.due_retries(&connected, now) {
            if started.elapsed() >= stalled_for && liveness.accept_retry(&node, attempt) {
                rejoined_at.get_or_insert(started.elapsed());
            }
        }
    }
    // Retries at 30 s and 90 s fall inside the stall; the one at 210 s answers.
    assert_eq!(rejoined_at, Some(Duration::from_secs(210)));
    assert!(liveness.lost().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_lost_node_that_stays_connected_is_retried_a_bounded_number_of_times() {
    let started = tokio::time::Instant::now();
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(1, false);
    let mut retried_at = Vec::new();
    for _ in 0..900 {
        tokio::time::advance(Duration::from_secs(1)).await;
        if !liveness
            .due_retries(&[0, 1], tokio::time::Instant::now())
            .is_empty()
        {
            retried_at.push(started.elapsed().as_secs());
        }
    }
    assert_eq!(retried_at, [30, 90, 210, 450]);
    assert_eq!(liveness.lost(), &[1]);
}

#[tokio::test(start_paused = true)]
async fn only_lost_nodes_still_connected_are_retried() {
    let mut liveness = StageLiveness::default();
    for node in [1u8, 2] {
        liveness.record(node, false);
        liveness.record(node, false);
    }
    tokio::time::advance(Duration::from_secs(30)).await;
    // 2 left the mesh: it comes back through `returning`, not a retry.
    assert_eq!(
        liveness.due_retries(&[0, 1], tokio::time::Instant::now()),
        vec![(1, 1)]
    );
    liveness.restore(&1);
    tokio::time::advance(Duration::from_secs(600)).await;
    assert!(
        liveness
            .due_retries(&[0, 1, 2], tokio::time::Instant::now())
            .is_empty()
    );
    assert_eq!(liveness.returning(&[0, 1, 2]), vec![2]);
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

/// A worker that rejoins under the same ID is outside the active topology.
/// The node it is asked through refuses an outsider's status query, so the
/// probe that lets it back in must be one any mesh peer may answer.
#[tokio::test]
async fn the_returning_stage_probe_is_admitted_for_a_rejoined_peer() -> anyhow::Result<()> {
    let node = crate::mesh::Node::new_for_tests(NodeRole::Worker).await?;
    let rejoined = iroh::SecretKey::from_bytes(&[0x71; 32]).public();

    let status = skippy::StageControlRequest::Status(skippy::StageStatusFilter {
        topology_id: None,
        run_id: None,
        stage_id: None,
    });
    assert!(
        node.authorize_remote_stage_control_request(rejoined, &status)
            .await
            .is_err(),
        "an untargeted status query from an outsider is refused"
    );

    let probe = returning_stage_probe("model-a", "default", &package(10), false);
    node.authorize_remote_stage_control_request(rejoined, &probe)
        .await
        .map_err(|error| anyhow::anyhow!("the returning probe must be admitted: {error}"))?;
    Ok(())
}

/// Only nodes that cannot answer get their fallback Stop in the background.
/// A node that reported a failed stage is still connected and is waited for.
#[test]
fn only_disconnected_or_lost_nodes_get_a_background_fallback_stop() {
    // 1 disconnected, 2 connected but its stage reported failed, 3 connected
    // but declared lost by the liveness probe.
    let unavailable = [1u8, 2, 3];
    let connected = [0, 2, 3];
    let lost = [3];
    assert_eq!(
        unreachable_stage_nodes(&unavailable, &connected, &lost),
        vec![1, 3]
    );
}

/// A cutover that drops a suspect stage forgets its miss: the dropped node
/// is never probed again, so its count would keep every remaining stage on
/// the 500 ms re-probe for good.
#[tokio::test(start_paused = true)]
async fn a_cutover_that_drops_a_suspect_returns_the_probe_to_its_interval() {
    let started = tokio::time::Instant::now();
    // (liveness, rounds, round times): stage nodes 1 (A), 2 (B), 3 (C).
    let mut state = (StageLiveness::<u8>::default(), 0u32, Vec::new());
    let collected = collect_unless_stage_lost(
        async {
            tokio::time::sleep(Duration::from_secs(12)).await;
            "snapshot"
        },
        Duration::from_secs(5),
        &mut state,
        |(liveness, rounds, times)| {
            Box::pin(async move {
                *rounds += 1;
                times.push(tokio::time::Instant::now());
                match *rounds {
                    // B misses once: a suspect, re-probed soon.
                    1 => {
                        liveness.record(1, true);
                        liveness.record(2, false);
                        liveness.record(3, true);
                    }
                    // A cutover replaced B before this round; A and C answer.
                    _ => {
                        liveness.retain_suspects(&[1, 3]);
                        liveness.record(1, true);
                        liveness.record(3, true);
                    }
                }
                ProbeRound::Next(liveness.next_probe_delay())
            })
        },
    )
    .await;
    assert_eq!(collected, Some("snapshot"));
    let (liveness, _, times) = state;
    assert!(!liveness.has_suspects());
    let offsets: Vec<_> = times.iter().map(|time| *time - started).collect();
    assert_eq!(
        offsets,
        [
            Duration::from_secs(5),
            Duration::from_millis(5_500),
            Duration::from_millis(10_500),
        ],
        "after the cutover the next probe waits the regular 5 s"
    );
}

#[test]
fn retain_suspects_keeps_only_the_stages_still_planned() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(2, false);
    liveness.retain_suspects(&[2, 3]);
    assert!(liveness.has_suspects());
    assert_eq!(liveness.next_probe_delay(), Duration::from_millis(500));
    // The kept count still counts: one more miss makes 2 lost.
    assert_eq!(liveness.record(2, false), Some(2));
    assert!(!liveness.has_suspects());
    assert_eq!(liveness.next_probe_delay(), Duration::from_secs(5));
}

/// A retry of a lost worker that never answers must not hold the probe of
/// the active stages: a stage that just missed a round trip is probed again
/// 500 ms later, while the retry is still pending.
#[tokio::test(start_paused = true)]
async fn a_stalled_retry_does_not_delay_the_reprobe_of_a_new_suspect() {
    let mut liveness = StageLiveness::default();
    // Node 1 is lost but still connected; node 2 is an active stage.
    liveness.record(1u8, false);
    liveness.record(1, false);
    tokio::time::advance(Duration::from_secs(30)).await;
    let due = liveness.due_retries(&[0, 1, 2], tokio::time::Instant::now());
    assert_eq!(due, vec![(1, 1)]);

    let (results, mut answers) = tokio::sync::mpsc::unbounded_channel();
    let started = tokio::time::Instant::now();
    spawn_lost_stage_retries(due, |_| std::future::pending::<bool>(), &results);
    assert_eq!(started.elapsed(), Duration::ZERO);

    // The same tick finds node 2 silent once.
    assert_eq!(liveness.record(2, false), None);
    let reprobe = tokio::time::sleep(liveness.next_probe_delay());
    tokio::select! {
        _ = reprobe => {}
        _ = answers.recv() => panic!("a stalled retry never reports"),
    }
    assert_eq!(started.elapsed(), Duration::from_millis(500));
    assert!(liveness.is_lost(&1));
}

#[tokio::test(start_paused = true)]
async fn a_retry_answer_restores_only_a_loss_that_is_still_current() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(1, false);
    tokio::time::advance(Duration::from_secs(30)).await;
    let first = liveness.due_retries(&[0, 1], tokio::time::Instant::now());
    let (results, mut answers) = tokio::sync::mpsc::unbounded_channel();
    spawn_lost_stage_retries(first, |_| async { true }, &results);
    let stale = answers.recv().await.expect("retry result");

    // The answer waits in the queue while the node is restored, lost again,
    // and its first retry of the new loss starts.
    liveness.restore(&1);
    liveness.record(1, false);
    liveness.record(1, false);
    tokio::time::advance(Duration::from_secs(30)).await;
    let second = liveness.due_retries(&[0, 1], tokio::time::Instant::now());
    assert_eq!(second.len(), 1);
    assert_ne!(second[0].1, stale.1, "each probe gets its own ID");

    let (node, probe_id, answered) = stale;
    assert!(answered);
    assert!(!liveness.accept_retry(&node, probe_id));
    assert!(liveness.is_lost(&1), "a stale answer leaves the new loss");

    let (node, probe_id) = second[0];
    assert!(liveness.accept_retry(&node, probe_id));
    assert!(!liveness.is_lost(&1));
}

#[test]
fn a_cleared_liveness_never_reuses_a_probe_id() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(1, false);
    let later = tokio::time::Instant::now() + Duration::from_secs(30);
    let (_, before) = liveness.due_retries(&[0, 1], later)[0];
    liveness.clear();
    liveness.record(1, false);
    liveness.record(1, false);
    let (_, after) = liveness.due_retries(&[0, 1], later + Duration::from_secs(30))[0];
    assert!(!liveness.accept_retry(&1, before));
    assert!(liveness.accept_retry(&1, after));
}

/// A replan collection that starts right after a missed probe keeps the
/// suspect's quick re-probe: the first round inside the collection comes at
/// the deadline the loop scheduled, not a full interval later.
#[tokio::test(start_paused = true)]
async fn a_collection_started_after_a_miss_keeps_the_quick_reprobe() {
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    let start = tokio::time::Instant::now();
    assert_eq!(
        liveness.schedule_next_round(start),
        STAGE_LIVENESS_SUSPECT_REPROBE
    );
    tokio::time::advance(Duration::from_millis(100)).await;

    let first = liveness.delay_until_next_round(tokio::time::Instant::now());
    let mut probed_at = None;
    let collected = collect_unless_stage_lost(
        std::future::pending::<()>(),
        first,
        &mut probed_at,
        |probed_at| {
            Box::pin(async move {
                *probed_at = Some(tokio::time::Instant::now());
                ProbeRound::Lost
            })
        },
    )
    .await;
    assert_eq!(collected, None);
    assert_eq!(
        probed_at.map(|at| at - start),
        Some(STAGE_LIVENESS_SUSPECT_REPROBE)
    );
}

/// A deadline that passed while something else ran is due at once, and with
/// nothing scheduled (or after `clear`) the usual delay applies.
#[tokio::test(start_paused = true)]
async fn an_overdue_round_is_due_at_once() {
    let mut liveness = StageLiveness::default();
    let start = tokio::time::Instant::now();
    assert_eq!(
        liveness.delay_until_next_round(start),
        STAGE_LIVENESS_PROBE_INTERVAL
    );
    liveness.record(1u8, false);
    liveness.schedule_next_round(start);
    tokio::time::advance(Duration::from_secs(3)).await;
    assert_eq!(
        liveness.delay_until_next_round(tokio::time::Instant::now()),
        Duration::ZERO
    );
    liveness.clear();
    assert_eq!(
        liveness.delay_until_next_round(tokio::time::Instant::now()),
        STAGE_LIVENESS_PROBE_INTERVAL
    );
}

/// The pre-recovery refresh skips a stage already known lost (it would only
/// add one more timeout) and still asks every other stage, so their runtime
/// failures are still seen.
#[test]
fn the_status_refresh_skips_only_lost_stages() {
    let active = SplitTopologyGeneration::new(
        "topology-a".into(),
        "run-a".into(),
        1,
        vec![participant(1), participant(2), participant(3)],
        vec![stage(1, 0, 0, 10), stage(2, 1, 10, 20), stage(3, 2, 20, 30)],
    );
    let statuses: Vec<_> = active
        .stages
        .iter()
        .map(|stage| runtime_status_for_stage(&active, stage, skippy::StageRuntimeState::Ready))
        .collect();
    let asked: Vec<_> = crate::mesh::statuses_to_refresh(statuses.clone(), &[make_id(2)])
        .map(|status| status.node_id)
        .collect();
    assert_eq!(asked, vec![Some(make_id(1)), Some(make_id(3))]);
    assert_eq!(
        crate::mesh::statuses_to_refresh(statuses, &[]).count(),
        3,
        "nothing lost, every stage is asked"
    );
}

/// A retired generation's Stop that never answers does not hold the caller:
/// starting it returns at once, and the coordinator only waits for it when
/// it ends.
#[tokio::test(start_paused = true)]
async fn a_hung_retired_stop_runs_beside_the_coordinator() {
    let mut cleanups = RetiredCleanups::default();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
    let started = tokio::time::Instant::now();
    cleanups.start(async move {
        let _ = release_rx.await;
    });
    assert_eq!(started.elapsed(), Duration::ZERO, "start returns at once");
    tokio::time::sleep(Duration::from_secs(30)).await;
    cleanups.reap();
    assert_eq!(
        cleanups.pending(),
        1,
        "the stop is still owned while it runs"
    );

    let finish = tokio::spawn(async move {
        cleanups.finish().await;
        cleanups
    });
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!finish.is_finished(), "ending waits for the stop");
    release_tx.send(()).unwrap();
    let mut cleanups = finish.await.unwrap();
    cleanups.reap();
    assert_eq!(cleanups.pending(), 0);
}

/// A stage on a node declared lost still gets its Stop: the call returns at
/// once, the Stop goes out on its own task, and a Stop that fails is tried
/// again up to `LOST_STAGE_STOP_ATTEMPTS` times, so a node that comes back
/// after the first try timed out still drops the stage.
#[tokio::test(start_paused = true)]
async fn a_lost_stage_still_gets_its_stop_without_holding_the_teardown() {
    let local = make_id(1);
    let lost = make_id(2);
    let sent = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let send = {
        let sent = sent.clone();
        move || {
            let attempt = sent.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            async move {
                // Each try waits out the control timeout; the third is acked.
                tokio::time::sleep(Duration::from_secs(30)).await;
                if attempt < 3 {
                    anyhow::bail!("stage control timed out")
                }
                Ok(())
            }
        }
    };
    let started = tokio::time::Instant::now();
    let result = dispatch_stage_stop(stage_stop_dispatch(lost, local, &[lost]), send).await;
    assert!(
        result.is_none(),
        "the teardown does not wait for a lost stage"
    );
    assert_eq!(started.elapsed(), Duration::ZERO);

    tokio::time::sleep(Duration::from_millis(1)).await;
    assert_eq!(
        sent.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the Stop is sent"
    );
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert_eq!(
        sent.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "a failed Stop is tried again"
    );
    tokio::time::sleep(Duration::from_secs(600)).await;
    assert_eq!(
        sent.load(std::sync::atomic::Ordering::SeqCst),
        3,
        "an acked Stop is not sent again"
    );
}

/// A lost node that never answers gets `LOST_STAGE_STOP_ATTEMPTS` tries, no
/// more.
#[tokio::test(start_paused = true)]
async fn a_lost_stage_stop_gives_up_after_its_attempts() {
    let sent = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let send = {
        let sent = sent.clone();
        move || {
            sent.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async { anyhow::bail!("not connected") }
        }
    };
    assert!(
        dispatch_stage_stop(StageStopDispatch::Background, send)
            .await
            .is_none()
    );
    tokio::time::sleep(Duration::from_secs(3_600)).await;
    assert_eq!(
        sent.load(std::sync::atomic::Ordering::SeqCst),
        LOST_STAGE_STOP_ATTEMPTS
    );
}

/// An answering stage and a local one are waited for, once, and their
/// result is returned.
#[tokio::test(start_paused = true)]
async fn an_answering_stage_stop_is_waited_for() {
    let local = make_id(1);
    let lost = make_id(2);
    let answering = make_id(3);
    for (stage_node, dispatch) in [
        (answering, StageStopDispatch::Remote),
        (local, StageStopDispatch::Local),
    ] {
        assert_eq!(
            stage_stop_dispatch(stage_node, local, &[lost, local]),
            dispatch
        );
        let sent = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let send = {
            let sent = sent.clone();
            move || {
                sent.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                async {
                    tokio::time::sleep(Duration::from_secs(3)).await;
                    anyhow::bail!("refused")
                }
            }
        };
        let started = tokio::time::Instant::now();
        let result = dispatch_stage_stop(dispatch, send).await;
        assert!(matches!(result, Some(Err(_))));
        assert_eq!(started.elapsed(), Duration::from_secs(3));
        tokio::time::sleep(Duration::from_secs(600)).await;
        assert_eq!(sent.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}

/// A worker loading a second model holds its stage-control loop for about
/// 4.5 s, past the 2 s status timeout, on every probe while the load runs.
/// Its node still answers gossip, so it is never counted as a miss, let
/// alone lost.
#[tokio::test(start_paused = true)]
async fn a_worker_busy_loading_another_model_is_not_lost() {
    let mut liveness = StageLiveness::default();
    for _ in 0..4 {
        let round_trip = stage_round_trip(
            async {
                tokio::time::sleep(STAGE_LIVENESS_PROBE_TIMEOUT).await;
                false
            },
            || async {
                tokio::time::sleep(Duration::from_millis(80)).await;
                true
            },
        )
        .await;
        assert_eq!(round_trip, StageRoundTrip::NodeAlive);
        assert_eq!(liveness.record(1u8, round_trip.counts_as_answered()), None);
        tokio::time::sleep(liveness.next_probe_delay()).await;
    }
    assert!(liveness.lost().is_empty());
    assert!(!liveness.has_suspects());
}

/// A dead node fails both round trips: missed once the gossip gives up,
/// and lost after two such rounds.
#[tokio::test(start_paused = true)]
async fn a_dead_node_that_fails_status_and_gossip_is_lost() {
    let mut liveness = StageLiveness::default();
    let started = tokio::time::Instant::now();
    let mut lost_after = None;
    for _ in 0..2 {
        let round_trip = stage_round_trip(
            async {
                tokio::time::sleep(STAGE_LIVENESS_PROBE_TIMEOUT).await;
                false
            },
            || async {
                tokio::time::sleep(Duration::from_secs(10)).await;
                false
            },
        )
        .await;
        assert_eq!(round_trip, StageRoundTrip::Missed);
        if liveness
            .record(1u8, round_trip.counts_as_answered())
            .is_some()
        {
            lost_after = Some(started.elapsed());
        }
        tokio::time::sleep(liveness.next_probe_delay()).await;
    }
    // Each round: the gossip starts 500 ms in and gives up 10 s later; the
    // second round follows the first by the 500 ms suspect re-probe.
    assert_eq!(lost_after, Some(Duration::from_millis(21_500)));
}

/// A connection that just closed is being redialled, which can take longer than
/// the status request. The check waits for that handshake instead of counting a
/// miss at once. A dial that ends without an answer is still a miss.
#[tokio::test]
async fn the_gossip_check_waits_for_a_redial_under_way() -> anyhow::Result<()> {
    use crate::mesh::heartbeat::GossipHealth;
    use mesh_llm_membership::connection_reservation::{
        PendingConnectionOutcome, PendingConnectionReservation,
    };

    let node = crate::mesh::Node::new_for_tests(NodeRole::Worker).await?;
    let peer = iroh::SecretKey::from_bytes(&[0x73; 32]).public();
    for (outcome, expected) in [
        (
            Some(PendingConnectionOutcome::Admitted),
            GossipHealth::Alive,
        ),
        (
            Some(PendingConnectionOutcome::Failed("refused".to_string())),
            GossipHealth::Failed,
        ),
        // Dropped midway, as when a status request that was dialing times out.
        (None, GossipHealth::Failed),
    ] {
        let PendingConnectionReservation::Owner(owner) =
            node.reserve_pending_connection(peer).await
        else {
            anyhow::bail!("the previous handshake is still pending");
        };
        let check = tokio::spawn({
            let node = node.clone();
            async move { node.gossip_proof_of_life(peer).await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!check.is_finished(), "the check waits for the redial");
        match outcome {
            Some(outcome) => node.finish_pending_connection(owner, outcome).await,
            None => drop(owner),
        }
        assert_eq!(check.await?, expected);
    }
    Ok(())
}

/// A node with no connection and no redial under way fails the gossip check at
/// once.
#[tokio::test]
async fn the_gossip_check_fails_for_a_node_without_a_connection() -> anyhow::Result<()> {
    let node = crate::mesh::Node::new_for_tests(NodeRole::Worker).await?;
    let stranger = iroh::SecretKey::from_bytes(&[0x72; 32]).public();
    assert_eq!(
        node.gossip_proof_of_life(stranger).await,
        crate::mesh::heartbeat::GossipHealth::Failed
    );
    Ok(())
}

/// A stage that answers at once costs no gossip.
#[tokio::test(start_paused = true)]
async fn a_prompt_answer_sends_no_gossip() {
    let gossiped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let round_trip = stage_round_trip(
        async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            true
        },
        {
            let gossiped = gossiped.clone();
            move || async move {
                gossiped.store(true, std::sync::atomic::Ordering::SeqCst);
                true
            }
        },
    )
    .await;
    assert_eq!(round_trip, StageRoundTrip::Answered);
    tokio::time::sleep(Duration::from_secs(30)).await;
    assert!(!gossiped.load(std::sync::atomic::Ordering::SeqCst));
}

/// A gossip already under way when the status answers is not cut off: it
/// runs to its end, so the peer never sees a broken gossip stream.
#[tokio::test(start_paused = true)]
async fn a_started_gossip_finishes_after_a_late_status_answer() {
    let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let started = tokio::time::Instant::now();
    let round_trip = stage_round_trip(
        async {
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            true
        },
        {
            let finished = finished.clone();
            move || async move {
                tokio::time::sleep(Duration::from_secs(3)).await;
                finished.store(true, std::sync::atomic::Ordering::SeqCst);
                true
            }
        },
    )
    .await;
    assert_eq!(round_trip, StageRoundTrip::Answered);
    assert_eq!(started.elapsed(), Duration::from_millis(1_500));
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert!(finished.load(std::sync::atomic::Ordering::SeqCst));
}

/// A coordinator aborted while a retired Stop is blocked (a runtime unload)
/// does not cancel that cleanup: once the Stop is released, the rest of the
/// teardown still runs.
#[tokio::test]
async fn an_aborted_coordinator_does_not_cancel_a_retired_cleanup() {
    let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let coordinator = tokio::spawn(async move {
        let mut cleanups = RetiredCleanups::default();
        cleanups.start(async move {
            // The first Stop stalls...
            let _ = release_rx.await;
            // ...then the bridge close and the later Stops run.
            let _ = done_tx.send(());
        });
        let _ = started_tx.send(());
        std::future::pending::<()>().await;
        cleanups.finish().await;
    });
    started_rx.await.unwrap();
    coordinator.abort();
    assert!(coordinator.await.unwrap_err().is_cancelled());

    release_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(5), done_rx)
        .await
        .expect("the retired cleanup finishes after the abort")
        .expect("the retired cleanup was not cancelled");
}

/// A locked topology withdraws 75 s after a stage loss. A lost worker that
/// stayed connected misses its 30 s retry and recovers at 40 s; its next
/// retry by backoff would come at 90 s, after the withdrawal. The retry
/// pulled before the grace ends brings it back in time.
#[tokio::test(start_paused = true)]
async fn a_locked_split_retries_a_lost_worker_before_its_withdrawal() {
    let lost_at = tokio::time::Instant::now();
    let connected = [0u8, 1];
    let mut liveness = StageLiveness::default();
    liveness.record(1, false);
    liveness.record(1, false);
    // What the coordinator asks while it holds the topology through the grace.
    liveness.retry_by(lost_at + Duration::from_secs(75) - STAGE_LIVENESS_RETRY_BEFORE_WITHDRAWAL);

    let mut restored_at = None;
    while lost_at.elapsed() < Duration::from_secs(75) {
        tokio::time::advance(Duration::from_secs(5)).await;
        for (node, probe_id) in liveness.due_retries(&connected, tokio::time::Instant::now()) {
            let answers = lost_at.elapsed() >= Duration::from_secs(40);
            if answers && liveness.accept_retry(&node, probe_id) {
                restored_at.get_or_insert(lost_at.elapsed());
            }
        }
    }
    assert_eq!(restored_at, Some(Duration::from_secs(65)));
}

/// The pulled retry still counts against the cap, and once its deadline
/// has passed the backoff applies again.
#[tokio::test(start_paused = true)]
async fn a_pulled_retry_keeps_the_backoff_after_its_deadline() {
    let lost_at = tokio::time::Instant::now();
    let mut liveness = StageLiveness::default();
    liveness.record(1u8, false);
    liveness.record(1, false);
    liveness.retry_by(lost_at + Duration::from_secs(65));
    let mut retried_at = Vec::new();
    for _ in 0..900 {
        tokio::time::advance(Duration::from_secs(1)).await;
        if !liveness
            .due_retries(&[0, 1], tokio::time::Instant::now())
            .is_empty()
        {
            retried_at.push(lost_at.elapsed().as_secs());
        }
    }
    assert_eq!(retried_at, [30, 65, 185, 425]);
}
