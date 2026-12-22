use super::super::test_support::make_id;
use super::*;
use crate::runtime::instance_lifecycle::{InstanceLifecycleRecord, InstanceLifecycleState};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};

type Lifecycle = Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>;
type Nodes = Vec<iroh::EndpointId>;
type Seen = Arc<StdMutex<Vec<&'static str>>>;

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
    /// The first drain after `delay`, later ones at once.
    FirstAfter(Duration),
    /// The loop cannot drain.
    Refuse,
}

const IMMEDIATE: LoopAnswer = LoopAnswer::After(Duration::ZERO);
const LATE: Duration = Duration::from_secs(20);

/// Stands in for the runtime loop serving the local fallback. A `Drain` is
/// answered by [`answer_drain`], the startup loop's own handler, and a
/// `ReturnToSplit` is accepted. Records the events it saw, in order.
fn fake_runtime_loop(
    mut events: tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>,
    lifecycle: Lifecycle,
    answer: LoopAnswer,
) -> (tokio::task::JoinHandle<()>, Seen) {
    let seen: Seen = Arc::new(StdMutex::new(Vec::new()));
    let log = seen.clone();
    let task = tokio::spawn(async move {
        let mut drains = 0;
        while let Some(event) = events.recv().await {
            match event {
                SplitCoordinatorEvent::Drain(event) => {
                    log.lock().unwrap().push("drain");
                    drains += 1;
                    let delay = match answer {
                        LoopAnswer::After(delay) => delay,
                        LoopAnswer::FirstAfter(delay) if drains == 1 => delay,
                        LoopAnswer::FirstAfter(_) => Duration::ZERO,
                        LoopAnswer::Refuse => {
                            let _ = event.ack.send(None);
                            continue;
                        }
                    };
                    tokio::time::sleep(delay).await;
                    answer_drain(&lifecycle, event).await;
                }
                SplitCoordinatorEvent::ReturnToSplit(event) => {
                    log.lock().unwrap().push("return");
                    let _ = event.ack.send(SplitCoordinatorAck::Accepted);
                }
                _ => log.lock().unwrap().push("other"),
            }
        }
    });
    (task, seen)
}

fn seen_now(seen: &Seen) -> Vec<&'static str> {
    seen.lock().unwrap().clone()
}

/// A recheck that answers from a script (then `None`), counts its calls,
/// and can hold its first call open until released.
struct ScriptedRecheck {
    answers: VecDeque<Option<Nodes>>,
    hold_first: Option<tokio::sync::oneshot::Receiver<()>>,
    calls: Arc<AtomicUsize>,
}

impl ScriptedRecheck {
    fn new(answers: impl IntoIterator<Item = Option<Nodes>>) -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let recheck = Self {
            answers: answers.into_iter().collect(),
            hold_first: None,
            calls: calls.clone(),
        };
        (recheck, calls)
    }
}

impl ReturnRecheck<Nodes> for ScriptedRecheck {
    async fn recheck(&mut self) -> Option<Nodes> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = self.hold_first.take() {
            let _ = gate.await;
        }
        self.answers.pop_front().flatten()
    }
}

async fn attempt_return(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    timeout: Duration,
    nodes: Nodes,
    recheck: &mut ScriptedRecheck,
) -> ReturnAttempt<Nodes> {
    return_after_drain(event_tx, "m", "membership_changed", timeout, nodes, recheck).await
}

fn requested(attempt: ReturnAttempt<Nodes>) -> Option<Nodes> {
    match attempt {
        ReturnAttempt::Requested(nodes, Ok(true)) => Some(nodes),
        _ => None,
    }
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
    assert!(matches!(outcome, DrainOutcome::Drained { .. }));
}

/// A loop that refuses to drain is not admitting requests; the return goes
/// ahead with the nodes already checked, as before draining existed.
#[tokio::test(start_paused = true)]
async fn a_refused_drain_does_not_hold_the_return() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let (runtime, seen) = fake_runtime_loop(event_rx, lifecycle, LoopAnswer::Refuse);
    let (mut recheck, calls) = ScriptedRecheck::new([]);
    let nodes = vec![make_id(2)];
    let attempt = attempt_return(
        &event_tx,
        Duration::from_secs(30),
        nodes.clone(),
        &mut recheck,
    )
    .await;
    assert_eq!(requested(attempt), Some(nodes));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    drop(event_tx);
    runtime.await.unwrap();
    assert_eq!(seen_now(&seen), vec!["drain", "return"]);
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
    let (runtime, seen) = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);

    let (mut recheck, calls) = ScriptedRecheck::new([None]);
    let ret = {
        let event_tx = event_tx.clone();
        tokio::spawn(async move {
            attempt_return(
                &event_tx,
                Duration::from_secs(30),
                vec![make_id(2)],
                &mut recheck,
            )
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!lifecycle.lock().await.is_accepting_work(), "draining");
    assert_eq!(calls.load(Ordering::SeqCst), 0, "rechecked only after");
    // The request completes; meanwhile a peer that wins the election joined.
    lifecycle.lock().await.complete_request();
    let attempt = tokio::time::timeout(Duration::from_secs(5), ret)
        .await
        .expect("return ends")
        .unwrap();
    assert!(matches!(attempt, ReturnAttempt::NotViable));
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
    runtime.await.unwrap();
    assert_eq!(seen_now(&seen), vec!["drain"], "no relaunch asked");
}

/// The recheck asks peers while the drained local model turns requests away. A
/// peer that does not answer ends the return, and the local model serves again.
#[tokio::test(start_paused = true)]
async fn a_recheck_that_does_not_end_reopens_the_local_model() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let (_runtime, seen) = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);
    let nodes = vec![make_id(2)];
    let (mut recheck, _calls) = ScriptedRecheck::new([Some(nodes.clone())]);
    let (_silent_peer, held) = tokio::sync::oneshot::channel();
    recheck.hold_first = Some(held);

    let attempt = tokio::time::timeout(
        Duration::from_secs(120),
        attempt_return(
            &event_tx,
            Duration::from_secs(30),
            nodes.clone(),
            &mut recheck,
        ),
    )
    .await
    .expect("the drained model must not wait for the recheck");

    assert!(matches!(attempt, ReturnAttempt::Unconfirmed(held) if held == nodes));
    assert!(lifecycle.lock().await.is_accepting_work());
    assert_eq!(seen_now(&seen), vec!["drain"]);
}

/// A return still viable after the drain goes ahead, the local model staying
/// closed to new requests until the relaunch.
#[tokio::test(start_paused = true)]
async fn a_return_still_viable_after_the_drain_goes_ahead() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let (runtime, seen) = fake_runtime_loop(event_rx, lifecycle.clone(), IMMEDIATE);
    let nodes = vec![make_id(2)];
    let (mut recheck, calls) = ScriptedRecheck::new([Some(nodes.clone())]);
    let attempt = attempt_return(
        &event_tx,
        Duration::from_secs(30),
        nodes.clone(),
        &mut recheck,
    )
    .await;
    assert_eq!(requested(attempt), Some(nodes));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(!lifecycle.lock().await.is_accepting_work());
    drop(event_tx);
    runtime.await.unwrap();
    assert_eq!(seen_now(&seen), vec!["drain", "return"]);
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
    let late = LoopAnswer::After(RETURN_TO_SPLIT_DRAIN_TIMEOUT + LATE);
    let (runtime, seen) = fake_runtime_loop(event_rx, lifecycle.clone(), late);

    let (mut recheck, calls) = ScriptedRecheck::new([None]);
    let attempt = attempt_return(
        &event_tx,
        RETURN_TO_SPLIT_DRAIN_TIMEOUT,
        vec![make_id(2)],
        &mut recheck,
    )
    .await;
    assert!(matches!(attempt, ReturnAttempt::NotViable));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "checked again after the wait"
    );

    drop(event_tx);
    runtime.await.unwrap();
    assert_eq!(seen_now(&seen), vec!["drain"], "no relaunch asked");
    let record = lifecycle.lock().await;
    assert_eq!(record.state(), InstanceLifecycleState::Serving);
    assert!(Arc::ptr_eq(&tracker, &record.in_flight_tracker()));
    record.admit_request();
}

/// Same late acknowledgement, but the return still holds after the wait. The
/// late answer reopened admissions, so the return drains again and only an
/// acknowledged drain lets the relaunch go out, with the model closed.
#[tokio::test(start_paused = true)]
async fn a_late_drain_ack_with_the_return_still_viable_drains_again_first() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let late = LoopAnswer::FirstAfter(RETURN_TO_SPLIT_DRAIN_TIMEOUT + LATE);
    let (runtime, seen) = fake_runtime_loop(event_rx, lifecycle.clone(), late);
    let nodes = vec![make_id(3)];
    let (mut recheck, calls) = ScriptedRecheck::new([Some(nodes.clone()), Some(nodes.clone())]);
    let attempt = attempt_return(
        &event_tx,
        RETURN_TO_SPLIT_DRAIN_TIMEOUT,
        vec![make_id(2)],
        &mut recheck,
    )
    .await;
    assert_eq!(
        requested(attempt),
        Some(nodes),
        "the rechecked plan, not the old one"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(
        !lifecycle.lock().await.is_accepting_work(),
        "closed by the second, acknowledged drain"
    );
    drop(event_tx);
    runtime.await.unwrap();
    assert_eq!(seen_now(&seen), vec!["drain", "drain", "return"]);
}

/// The late acknowledgement arrives while the recheck is still collecting
/// participants and reopens admissions; a request starts. The recheck then
/// finds the return viable, but no relaunch goes out while that request is
/// active: the return drains again and waits for it.
#[tokio::test(start_paused = true)]
async fn a_request_admitted_after_a_late_drain_ack_holds_the_relaunch() {
    let lifecycle = serving_lifecycle();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let late = LoopAnswer::FirstAfter(RETURN_TO_SPLIT_DRAIN_TIMEOUT + LATE);
    let (runtime, seen) = fake_runtime_loop(event_rx, lifecycle.clone(), late);
    let nodes = vec![make_id(2)];
    let (mut recheck, calls) = ScriptedRecheck::new([Some(nodes.clone()), Some(nodes.clone())]);
    let (release, gate) = tokio::sync::oneshot::channel();
    recheck.hold_first = Some(gate);
    let ret = {
        let event_tx = event_tx.clone();
        let nodes = nodes.clone();
        tokio::spawn(async move {
            attempt_return(
                &event_tx,
                RETURN_TO_SPLIT_DRAIN_TIMEOUT,
                nodes,
                &mut recheck,
            )
            .await
        })
    };

    // Past the deadline and the late acknowledgement; the recheck is held.
    tokio::time::sleep(RETURN_TO_SPLIT_DRAIN_TIMEOUT + LATE + Duration::from_secs(10)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 1, "recheck running");
    assert!(
        lifecycle.lock().await.is_accepting_work(),
        "the late acknowledgement reopened admissions"
    );
    lifecycle.lock().await.admit_request();
    release.send(()).unwrap();

    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(!ret.is_finished(), "the return waits for the request");
    assert!(
        !seen_now(&seen).contains(&"return"),
        "no relaunch while the request is active: {:?}",
        seen_now(&seen)
    );

    lifecycle.lock().await.complete_request();
    let attempt = tokio::time::timeout(Duration::from_secs(5), ret)
        .await
        .expect("the return goes on once the request completes")
        .unwrap();
    assert_eq!(requested(attempt), Some(nodes));
    drop(event_tx);
    runtime.await.unwrap();
    assert_eq!(seen_now(&seen), vec!["drain", "drain", "return"]);
}

/// Neither drain is acknowledged in time: the model may be taking requests,
/// so no relaunch goes out and the caller backs off on these nodes.
#[tokio::test(start_paused = true)]
async fn two_unacknowledged_drains_keep_the_local_model() {
    let lifecycle = serving_lifecycle();
    let tracker = lifecycle.lock().await.in_flight_tracker();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let late = LoopAnswer::After(RETURN_TO_SPLIT_DRAIN_TIMEOUT + LATE);
    let (runtime, seen) = fake_runtime_loop(event_rx, lifecycle.clone(), late);
    let nodes = vec![make_id(3)];
    let (mut recheck, calls) = ScriptedRecheck::new([Some(nodes.clone())]);
    let attempt = attempt_return(
        &event_tx,
        RETURN_TO_SPLIT_DRAIN_TIMEOUT,
        vec![make_id(2)],
        &mut recheck,
    )
    .await;
    assert!(matches!(attempt, ReturnAttempt::Unconfirmed(held) if held == nodes));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(event_tx);
    runtime.await.unwrap();
    assert_eq!(seen_now(&seen), vec!["drain", "drain"], "no relaunch asked");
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
    let late = LoopAnswer::After(AUTO_BALANCE_DRAIN_TIMEOUT + LATE);
    let (runtime, seen) = fake_runtime_loop(event_rx, lifecycle.clone(), late);

    assert!(
        drain_for_cutover(&event_tx, "m", "auto_balance")
            .await
            .is_none(),
        "no cutover without an acknowledgement"
    );
    drop(event_tx);
    runtime.await.unwrap();
    assert_eq!(seen_now(&seen), vec!["drain"]);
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

    let (mut recheck, calls) = ScriptedRecheck::new([None]);
    let attempt = attempt_return(
        &event_tx,
        Duration::from_millis(200),
        vec![make_id(2)],
        &mut recheck,
    )
    .await;
    assert!(matches!(attempt, ReturnAttempt::NotViable));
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
