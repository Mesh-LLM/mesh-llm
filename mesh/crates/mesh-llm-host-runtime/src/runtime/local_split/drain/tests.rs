use super::*;
use crate::runtime::instance_lifecycle::{InstanceLifecycleRecord, InstanceLifecycleState};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

type Lifecycle = Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>;

fn serving_lifecycle() -> Lifecycle {
    Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        32,
    )))
}

const IMMEDIATE: Option<Duration> = Some(Duration::ZERO);
const LATE: Duration = Duration::from_secs(20);

/// Stands in for the runtime loop serving the local fallback. A `Drain` is
/// answered after `delay` by [`answer_drain`], the startup loop's own handler;
/// `None` drops the acknowledgement.
fn fake_runtime_loop(
    mut events: tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>,
    lifecycle: Lifecycle,
    delay: Option<Duration>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(event) = events.recv().await {
            let SplitCoordinatorEvent::Drain(event) = event else {
                panic!("only a drain is expected");
            };
            let Some(delay) = delay else {
                continue;
            };
            tokio::time::sleep(delay).await;
            answer_drain(&lifecycle, event);
        }
    })
}

/// [`drain_for_return`] with the coordinator's own drain limit.
async fn drain_then(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    recheck: impl std::future::Future<Output = bool>,
) -> bool {
    drain_for_return(
        event_tx,
        "m",
        "membership_changed",
        RETURN_TO_SPLIT_DRAIN_TIMEOUT,
        recheck,
    )
    .await
}

/// A return to the split stops admissions and waits for the request still
/// running on the local fallback before the relaunch goes ahead.
#[tokio::test(start_paused = true)]
async fn a_return_to_split_waits_for_in_flight_local_requests() {
    let lifecycle = serving_lifecycle();
    lifecycle.lock().await.admit_request();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);

    let drain = tokio::spawn(async move {
        drain_and_wait(
            &event_tx,
            "m",
            "membership_changed",
            Duration::from_secs(30),
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!drain.is_finished(), "the relaunch waits for the request");
    assert!(!lifecycle.lock().await.is_accepting_work());

    lifecycle.lock().await.complete_request();
    let outcome = tokio::time::timeout(Duration::from_secs(5), drain)
        .await
        .expect("drain ends once the request completes")
        .unwrap();
    assert!(outcome.is_some());
}

#[tokio::test(start_paused = true)]
async fn a_missing_acknowledgement_cannot_authorize_a_return() {
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, serving_lifecycle(), None);
    assert!(!drain_then(&event_tx, async { true }).await);
}

#[tokio::test(start_paused = true)]
async fn a_return_cannot_take_over_an_explicit_unload() {
    let lifecycle = serving_lifecycle();
    lifecycle.lock().await.mark_draining_force().unwrap();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(1);
    let _runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);
    assert!(!drain_then(&event_tx, async { true }).await);
    assert_eq!(
        lifecycle.lock().await.state(),
        InstanceLifecycleState::Draining
    );
}

/// Peers change while a request finishes on the drained local model, so the
/// recheck fails: the local model takes requests again, with the same in-flight
/// tracker, and no relaunch goes out.
#[tokio::test(start_paused = true)]
async fn a_return_no_longer_viable_after_the_drain_resumes_the_local_model() {
    let lifecycle = serving_lifecycle();
    lifecycle.lock().await.admit_request();
    let tracker = lifecycle.lock().await.in_flight_tracker();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);

    let rechecked = Arc::new(AtomicBool::new(false));
    let ret = {
        let rechecked = rechecked.clone();
        tokio::spawn(async move {
            drain_then(&event_tx, async {
                rechecked.store(true, Ordering::SeqCst);
                false
            })
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!lifecycle.lock().await.is_accepting_work(), "draining");
    assert!(!rechecked.load(Ordering::SeqCst), "rechecked only after");
    lifecycle.lock().await.complete_request();
    assert!(!ret.await.unwrap());
    assert!(rechecked.load(Ordering::SeqCst));

    let record = lifecycle.lock().await;
    assert!(record.is_accepting_work(), "it takes the next request");
    assert!(Arc::ptr_eq(&tracker, &record.in_flight_tracker()));
}

/// The recheck asks peers while the drained local model turns requests away. A
/// peer that does not answer ends the return, and the local model serves again.
#[tokio::test(start_paused = true)]
async fn a_recheck_that_does_not_end_reopens_the_local_model() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);
    let go_ahead = tokio::time::timeout(
        Duration::from_secs(120),
        drain_then(&event_tx, std::future::pending()),
    )
    .await
    .expect("the drained model must not wait for the recheck");
    assert!(!go_ahead);
    assert!(lifecycle.lock().await.is_accepting_work());
}

/// A return still viable after the drain goes ahead, the local model staying
/// closed to new requests until the relaunch.
#[tokio::test(start_paused = true)]
async fn a_return_still_viable_after_the_drain_goes_ahead() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);
    assert!(drain_then(&event_tx, async { true }).await);
    assert!(!lifecycle.lock().await.is_accepting_work());
}

/// The loop is busy and acknowledges the drain only after the return gave up
/// waiting. No relaunch goes out, and the late acknowledgement finds nobody
/// waiting: the local model keeps serving with the same in-flight tracker.
#[tokio::test(start_paused = true)]
async fn a_late_drain_ack_keeps_the_local_model() {
    let lifecycle = serving_lifecycle();
    let tracker = lifecycle.lock().await.in_flight_tracker();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let late = Some(RETURN_TO_SPLIT_DRAIN_TIMEOUT + LATE);
    let runtime = fake_runtime_loop(event_rx, lifecycle.clone(), late);
    assert!(!drain_then(&event_tx, async { true }).await);

    drop(event_tx);
    runtime.await.unwrap();
    let record = lifecycle.lock().await;
    assert_eq!(record.state(), InstanceLifecycleState::Serving);
    assert!(Arc::ptr_eq(&tracker, &record.in_flight_tracker()));
}

/// A planned cutover (auto-balance) whose drain is acknowledged after its
/// deadline does not cut over, and the late acknowledgement leaves the
/// serving generation open with the same in-flight tracker.
#[tokio::test(start_paused = true)]
async fn a_cutover_drain_acknowledged_too_late_keeps_the_generation_serving() {
    let lifecycle = serving_lifecycle();
    let tracker = lifecycle.lock().await.in_flight_tracker();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let late = Some(AUTO_BALANCE_DRAIN_TIMEOUT + LATE);
    let runtime = fake_runtime_loop(event_rx, lifecycle.clone(), late);

    assert!(
        drain_for_cutover(&event_tx, "m", "auto_balance")
            .await
            .is_none(),
        "no cutover without an acknowledgement"
    );
    drop(event_tx);
    runtime.await.unwrap();
    let record = lifecycle.lock().await;
    assert_eq!(record.state(), InstanceLifecycleState::Serving);
    assert!(Arc::ptr_eq(&tracker, &record.in_flight_tracker()));
}

/// A request that outlives a short drain is still counted after the return
/// falls through: the reopened model keeps the same in-flight tracker, so a
/// second drain waits for that request instead of shutting the model down
/// under it. Real time: the drain deadline is a wall-clock instant.
#[tokio::test]
async fn a_request_that_outlived_the_drain_still_holds_the_next_one() {
    let lifecycle = serving_lifecycle();
    // The request's guard holds the tracker, as the serving path does.
    let guard = lifecycle.lock().await.in_flight_tracker();
    guard.increment();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);

    let go_ahead = drain_for_return(
        &event_tx,
        "m",
        "membership_changed",
        Duration::from_millis(200),
        async { false },
    )
    .await;
    assert!(!go_ahead);
    assert!(lifecycle.lock().await.is_accepting_work());
    assert_eq!(lifecycle.lock().await.in_flight_count(), 1, "still counted");
    assert!(Arc::ptr_eq(
        &guard,
        &lifecycle.lock().await.in_flight_tracker()
    ));

    let second = tokio::spawn(async move {
        drain_and_wait(
            &event_tx,
            "m",
            "membership_changed",
            Duration::from_secs(30),
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !second.is_finished(),
        "the second drain waits for the request"
    );
    guard.decrement();
    let outcome = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .expect("the second drain ends once the request completes")
        .unwrap();
    assert!(outcome.is_some());
}

#[tokio::test]
async fn an_unload_during_the_return_recheck_keeps_control_of_admission() {
    for viable in [false, true] {
        let lifecycle = serving_lifecycle();
        let (event_tx, event_rx) = tokio::sync::mpsc::channel(1);
        let runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);
        let go_ahead = drain_then(&event_tx, async {
            lifecycle.lock().await.mark_draining_force().unwrap();
            viable
        })
        .await;
        assert!(!go_ahead);
        assert_eq!(
            lifecycle.lock().await.state(),
            InstanceLifecycleState::Draining
        );
        drop(event_tx);
        runtime.await.unwrap();
    }
}
