use super::super::test_support::make_id;
use super::*;
use crate::runtime::instance_lifecycle::{InstanceLifecycleRecord, InstanceLifecycleState};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

type Lifecycle = Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>;

fn serving_lifecycle() -> Lifecycle {
    Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        32,
    )))
}

/// How the fake runtime loop answers a `Drain`.
#[derive(Clone, Copy)]
enum LoopAnswer {
    /// Through the real handler, after `delay`.
    After(Duration),
    /// The loop cannot drain.
    Refuse,
}

/// Stands in for the runtime loop serving the local fallback. A `Drain` is
/// answered by [`answer_drain`], the startup loop's own handler, and a
/// `ReturnToSplit` is accepted. Returns the events it saw, in order.
fn fake_runtime_loop(
    mut events: tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>,
    lifecycle: Lifecycle,
    answer: LoopAnswer,
) -> tokio::task::JoinHandle<Vec<&'static str>> {
    tokio::spawn(async move {
        let mut seen = Vec::new();
        while let Some(event) = events.recv().await {
            match event {
                SplitCoordinatorEvent::Drain(event) => {
                    seen.push("drain");
                    match answer {
                        LoopAnswer::After(delay) => {
                            tokio::time::sleep(delay).await;
                            answer_drain(&lifecycle, event).await;
                        }
                        LoopAnswer::Refuse => {
                            let _ = event.ack.send(None);
                        }
                    }
                }
                SplitCoordinatorEvent::ReturnToSplit(event) => {
                    seen.push("return");
                    let _ = event.ack.send(SplitCoordinatorAck::Accepted);
                }
                _ => seen.push("other"),
            }
        }
        seen
    })
}

/// A recheck that answers `result` and counts its calls.
fn counted_recheck(
    result: Option<Vec<iroh::EndpointId>>,
) -> (
    Arc<AtomicUsize>,
    impl FnOnce() -> std::future::Ready<Option<Vec<iroh::EndpointId>>>,
) {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    (calls, move || {
        counter.fetch_add(1, Ordering::SeqCst);
        std::future::ready(result)
    })
}

const IMMEDIATE: LoopAnswer = LoopAnswer::After(Duration::ZERO);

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
    assert!(matches!(outcome, DrainOutcome::Drained { .. }));
}

/// A loop that cannot drain answers at once; the return goes ahead with the
/// nodes already checked, as before draining existed.
#[tokio::test(start_paused = true)]
async fn a_refused_drain_does_not_hold_the_return() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let runtime = fake_runtime_loop(event_rx, lifecycle, LoopAnswer::Refuse);
    let (calls, recheck) = counted_recheck(None);
    let nodes = vec![make_id(2)];
    let (returned, requested) = return_after_drain(
        &event_tx,
        "m",
        "membership_changed",
        Duration::from_secs(30),
        nodes.clone(),
        recheck,
    )
    .await
    .expect("a refused drain does not stop the return");
    assert_eq!(returned, nodes);
    assert!(matches!(requested, Ok(true)));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    drop(event_tx);
    assert_eq!(runtime.await.unwrap(), vec!["drain", "return"]);
}

/// Peers change while a request finishes on the drained local model, so the
/// recheck fails: the local model takes requests again and no relaunch is
/// asked for. Without the recheck the return would go out.
#[tokio::test(start_paused = true)]
async fn a_return_no_longer_viable_after_the_drain_resumes_the_local_model() {
    let lifecycle = serving_lifecycle();
    lifecycle.lock().await.admit_request();
    let tracker = lifecycle.lock().await.in_flight_tracker();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);

    let (calls, recheck) = counted_recheck(None);
    let ret = {
        let event_tx = event_tx.clone();
        tokio::spawn(async move {
            return_after_drain(
                &event_tx,
                "m",
                "membership_changed",
                Duration::from_secs(30),
                vec![make_id(2)],
                recheck,
            )
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!lifecycle.lock().await.is_accepting_work(), "draining");
    assert_eq!(calls.load(Ordering::SeqCst), 0, "rechecked only after");
    // The request completes; meanwhile a peer that wins the election joined.
    lifecycle.lock().await.complete_request();
    let outcome = tokio::time::timeout(Duration::from_secs(5), ret)
        .await
        .expect("return ends")
        .unwrap();
    assert!(outcome.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    assert!(
        lifecycle.lock().await.is_accepting_work(),
        "the local model takes the next request"
    );
    assert!(Arc::ptr_eq(
        &tracker,
        &lifecycle.lock().await.in_flight_tracker()
    ));
    lifecycle.lock().await.admit_request();
    drop(event_tx);
    assert_eq!(runtime.await.unwrap(), vec!["drain"], "no relaunch asked");
}

/// A return still viable after the drain goes ahead, the local model staying
/// closed to new requests until the relaunch.
#[tokio::test(start_paused = true)]
async fn a_return_still_viable_after_the_drain_goes_ahead() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let runtime = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);
    let nodes = vec![make_id(2)];
    let (calls, recheck) = counted_recheck(Some(nodes.clone()));
    let (returned, requested) = return_after_drain(
        &event_tx,
        "m",
        "membership_changed",
        Duration::from_secs(30),
        nodes.clone(),
        recheck,
    )
    .await
    .expect("still viable");
    assert_eq!(returned, nodes);
    assert!(matches!(requested, Ok(true)));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(!lifecycle.lock().await.is_accepting_work());
    drop(event_tx);
    assert_eq!(runtime.await.unwrap(), vec!["drain", "return"]);
}

/// The loop is busy and acknowledges the drain only after the return gave
/// up waiting. The wait is no answer, not a refusal: the return is checked
/// again, a peer that wins the election joined meanwhile, so no relaunch is
/// asked for. The late acknowledgement finds nobody waiting and the local
/// model keeps serving with the same in-flight tracker.
#[tokio::test(start_paused = true)]
async fn a_late_drain_ack_keeps_the_local_model_and_sends_no_return() {
    let lifecycle = serving_lifecycle();
    let tracker = lifecycle.lock().await.in_flight_tracker();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let late = LoopAnswer::After(RETURN_TO_SPLIT_DRAIN_TIMEOUT + Duration::from_secs(20));
    let runtime = fake_runtime_loop(event_rx, lifecycle.clone(), late);

    let (calls, recheck) = counted_recheck(None);
    let outcome = return_after_drain(
        &event_tx,
        "m",
        "membership_changed",
        RETURN_TO_SPLIT_DRAIN_TIMEOUT,
        vec![make_id(2)],
        recheck,
    )
    .await;
    assert!(outcome.is_none(), "the return no longer holds");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "checked again after the wait"
    );

    drop(event_tx);
    assert_eq!(runtime.await.unwrap(), vec!["drain"], "no relaunch asked");
    let record = lifecycle.lock().await;
    assert_eq!(record.state(), InstanceLifecycleState::Serving);
    assert!(Arc::ptr_eq(&tracker, &record.in_flight_tracker()));
    record.admit_request();
}

/// Same late acknowledgement, but the return still holds after the wait:
/// it goes ahead, and the late drain did not leave the model closed.
#[tokio::test(start_paused = true)]
async fn a_late_drain_ack_with_the_return_still_viable_goes_ahead() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let late = LoopAnswer::After(RETURN_TO_SPLIT_DRAIN_TIMEOUT + Duration::from_secs(20));
    let runtime = fake_runtime_loop(event_rx, lifecycle.clone(), late);
    let nodes = vec![make_id(3)];
    let (calls, recheck) = counted_recheck(Some(nodes.clone()));
    let (returned, requested) = return_after_drain(
        &event_tx,
        "m",
        "membership_changed",
        RETURN_TO_SPLIT_DRAIN_TIMEOUT,
        vec![make_id(2)],
        recheck,
    )
    .await
    .expect("still viable");
    assert_eq!(returned, nodes, "the rechecked plan, not the old one");
    assert!(matches!(requested, Ok(true)));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(event_tx);
    assert_eq!(runtime.await.unwrap(), vec!["drain", "return"]);
    assert!(lifecycle.lock().await.is_accepting_work());
}

/// A planned cutover (auto-balance) whose drain is acknowledged after its
/// deadline does not cut over, and the late acknowledgement leaves the
/// serving generation open with the same in-flight tracker.
#[tokio::test(start_paused = true)]
async fn a_cutover_drain_acknowledged_too_late_keeps_the_generation_serving() {
    let lifecycle = serving_lifecycle();
    let tracker = lifecycle.lock().await.in_flight_tracker();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let late = LoopAnswer::After(AUTO_BALANCE_DRAIN_TIMEOUT + Duration::from_secs(20));
    let runtime = fake_runtime_loop(event_rx, lifecycle.clone(), late);

    assert!(
        drain_for_cutover(&event_tx, "m", "auto_balance")
            .await
            .is_none(),
        "no cutover without an acknowledgement"
    );
    drop(event_tx);
    assert_eq!(runtime.await.unwrap(), vec!["drain"]);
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

    let (calls, recheck) = counted_recheck(None);
    let outcome = return_after_drain(
        &event_tx,
        "m",
        "membership_changed",
        Duration::from_millis(200),
        vec![make_id(2)],
        recheck,
    )
    .await;
    assert!(outcome.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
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
    assert!(matches!(outcome, DrainOutcome::Drained { .. }));
}
