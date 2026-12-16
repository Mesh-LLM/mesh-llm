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
    assert_eq!(
        result.map(|(_, result)| result),
        Some(DrainResult::Graceful)
    );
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
    assert!(result.is_none());
}

/// Peers change while a request finishes on the drained local model, so the
/// return is no longer viable: the local model takes requests again and no
/// relaunch is asked for.
#[tokio::test]
async fn a_return_no_longer_viable_after_the_drain_resumes_the_local_model() {
    let lifecycle = Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        32,
    )));
    lifecycle.lock().await.admit_request();
    let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(4);
    let seen = Arc::new(StdMutex::new(Vec::new()));
    let runtime = {
        let lifecycle = lifecycle.clone();
        let seen = seen.clone();
        tokio::spawn(async move {
            while let Some(event) = event_rx.recv().await {
                match event {
                    SplitCoordinatorEvent::Drain(event) => {
                        seen.lock().unwrap().push("drain");
                        let marked = lifecycle.lock().await.mark_draining(event.deadline).is_ok();
                        let _ = event.ack.send(marked.then(|| lifecycle.clone()));
                    }
                    SplitCoordinatorEvent::ReturnToSplit(_) => seen.lock().unwrap().push("return"),
                    _ => seen.lock().unwrap().push("other"),
                }
            }
        })
    };

    let drain = {
        let event_tx = event_tx.clone();
        tokio::spawn(async move {
            drain_before_return(&event_tx, "membership_changed", Duration::from_secs(30)).await
        })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!lifecycle.lock().await.is_accepting_work(), "draining");
    // The request completes; meanwhile a peer that wins the election joined.
    lifecycle.lock().await.complete_request();
    let (drained, _) = tokio::time::timeout(Duration::from_secs(5), drain)
        .await
        .expect("drain ends")
        .unwrap()
        .expect("the loop entered draining");
    let recheck: Option<Vec<iroh::EndpointId>> = None;
    assert!(settle_after_drain(&drained, recheck).await.is_none());

    assert!(
        lifecycle.lock().await.is_accepting_work(),
        "the local model takes the next request"
    );
    lifecycle.lock().await.admit_request();
    drop(event_tx);
    runtime.await.unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        vec!["drain"],
        "no relaunch was asked for"
    );
}

/// A return still viable after the drain goes ahead, the local model staying
/// closed to new requests until the relaunch.
#[tokio::test]
async fn a_return_still_viable_after_the_drain_goes_ahead() {
    let lifecycle = Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        32,
    )));
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
    let _runtime = fake_runtime_loop(event_rx, lifecycle.clone(), true);
    let (drained, _) =
        drain_before_return(&event_tx, "membership_changed", Duration::from_secs(30))
            .await
            .expect("the loop entered draining");
    let nodes = vec![make_id(2)];
    assert_eq!(
        settle_after_drain(&drained, Some(nodes.clone())).await,
        Some(nodes)
    );
    assert!(!lifecycle.lock().await.is_accepting_work());
}
