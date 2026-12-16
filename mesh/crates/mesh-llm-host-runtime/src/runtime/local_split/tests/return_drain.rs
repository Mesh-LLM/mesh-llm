use super::*;
use crate::runtime::instance_lifecycle::{
    DrainResult, InstanceLifecycleRecord, InstanceLifecycleState,
};

/// Stands in for the runtime loop serving the local fallback: enters
/// draining when asked, or refuses when `accept` is false.
fn fake_runtime_loop(
    mut events: tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>,
    lifecycle: Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>,
    accept: bool,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(event) = events.recv().await {
            if let SplitCoordinatorEvent::Drain(event) = event {
                let marked = accept && lifecycle.lock().await.mark_draining(event.deadline).is_ok();
                let _ = event.ack.send(marked.then(|| lifecycle.clone()));
            }
        }
    })
}

/// A return to the split stops admissions and waits for the request still
/// running on the local fallback before the relaunch goes ahead.
#[tokio::test]
async fn a_return_to_split_waits_for_in_flight_local_requests() {
    let lifecycle = Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        32,
    )));
    lifecycle.lock().await.admit_request();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, lifecycle.clone(), true);

    let drain = tokio::spawn(async move {
        drain_before_return(&event_tx, "membership_changed", Duration::from_secs(30)).await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!drain.is_finished(), "the relaunch waits for the request");
    assert!(!lifecycle.lock().await.is_accepting_work());

    lifecycle.lock().await.complete_request();
    let result = tokio::time::timeout(Duration::from_secs(5), drain)
        .await
        .expect("drain ends once the request completes")
        .unwrap();
    assert_eq!(result, Some(DrainResult::Graceful));
}

/// A loop that cannot drain answers at once; the return goes ahead as before.
#[tokio::test]
async fn a_refused_drain_does_not_hold_the_return() {
    let lifecycle = Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        32,
    )));
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, lifecycle, false);
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        drain_before_return(&event_tx, "membership_changed", Duration::from_secs(30)),
    )
    .await
    .expect("a refused drain answers at once");
    assert_eq!(result, None);
}
