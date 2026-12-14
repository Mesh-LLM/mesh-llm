use super::*;
use std::{future::Future, time::Duration};
use tokio::sync::{Notify, oneshot};

const WAIT_LIMIT: Duration = Duration::from_secs(10);

#[derive(Default)]
struct DecisionProbe {
    started: Notify,
    cancelled: Notify,
    finish: Notify,
}

#[async_trait]
impl InferenceBackend for DecisionProbe {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new(MODEL)])
    }

    async fn chat_completion(&self, _: GenerationRequest) -> InferenceResult<GenerationResponse> {
        Err(InferenceError::unsupported("decisions only"))
    }

    async fn chat_completion_stream(
        &self,
        _: GenerationRequest,
        _: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        Err(InferenceError::unsupported("decisions only"))
    }

    async fn system_one_with_context(
        &self,
        _: SystemOneRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<SystemOneResponse> {
        self.started.notify_one();
        context.cancellation_token().cancelled().await;
        self.cancelled.notify_one();
        // The runtime can need time to unwind after observing cancellation.
        self.finish.notified().await;
        Err(InferenceError::cancelled("decision worker stopped"))
    }
}

async fn wait<F: Future>(event: F) -> F::Output {
    tokio::time::timeout(WAIT_LIMIT, event)
        .await
        .expect("timed out waiting for task progress")
}

#[tokio::test]
async fn cancelling_a_queued_decision_never_enters_the_backend() {
    let probe = Arc::new(DecisionProbe::default());
    let node = task_node(&["system_one"], probe.clone(), None).await;
    let slots = node.native_inference.slots.available_permits();
    let instance = Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        8,
    )));
    node.register_runtime_instance_lifecycle(PORT, instance.clone());
    let admission_gate = instance.lock().await;

    let mut task =
        Box::pin(node.native_run_task(MODEL, TaskRouting::LocalFirst, decide(decision_schema())));
    assert!(futures_util::poll!(&mut task).is_pending());
    assert_eq!(node.native_inference.slots.available_permits(), slots - 1);
    assert_eq!(node.inflight_requests(), 0);
    drop(task);
    drop(admission_gate);

    assert_eq!(node.native_inference.slots.available_permits(), slots);
    assert_eq!(node.inflight_requests(), 0);
    assert!(futures_util::poll!(Box::pin(probe.started.notified())).is_pending());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sdk_cancellation_drains_the_backend_while_the_caller_runtime_is_parked() {
    let probe = Arc::new(DecisionProbe::default());
    let node = task_node(&["system_one"], probe.clone(), None).await;
    let slots = node.native_inference.slots.available_permits();
    let mut inflight = node.inflight_change_rx();
    let (sdk, _shutdown) = crate::sdk::EmbeddedServeHandle::for_native_task_test(node.clone());
    let (cancel, cancelled) = oneshot::channel();
    let (outcome, caller_returned) = oneshot::channel();
    let (finish_caller, caller_finished) = oneshot::channel::<()>();
    let caller = tokio::task::spawn_blocking(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let result =
            runtime.block_on(
                sdk.run_task_cancellable(MODEL, decide(decision_schema()), async {
                    let _ = cancelled.await;
                }),
            );
        outcome.send(result).unwrap();
        // Keep the caller runtime alive without polling it again.
        let _ = caller_finished.blocking_recv();
        drop(runtime);
    });

    wait(probe.started.notified()).await;
    assert_eq!(node.inflight_requests(), 1);
    assert!(cancel.send(()).is_ok());
    let failure = wait(caller_returned).await.unwrap().unwrap_err();
    assert_eq!(failure.kind, TaskErrorKind::Cancelled);
    wait(probe.cancelled.notified()).await;
    assert_eq!(node.native_inference.slots.available_permits(), slots - 1);
    assert_eq!(node.inflight_requests(), 1);

    probe.finish.notify_one();
    wait(inflight.wait_for(|current| *current == 0))
        .await
        .unwrap();
    assert_eq!(node.native_inference.slots.available_permits(), slots);
    finish_caller.send(()).unwrap();
    wait(caller).await.unwrap();
}

#[tokio::test]
async fn shutting_down_the_node_cancels_admitted_decision_work() {
    let probe = Arc::new(DecisionProbe::default());
    let node = task_node(&["system_one"], probe.clone(), None).await;
    let slots = node.native_inference.slots.available_permits();
    let task = {
        let node = node.clone();
        tokio::spawn(async move {
            node.native_run_task(MODEL, TaskRouting::LocalFirst, decide(decision_schema()))
                .await
        })
    };

    wait(probe.started.notified()).await;
    wait(node.endpoint.close()).await;
    wait(probe.cancelled.notified()).await;
    assert!(!task.is_finished());
    assert_eq!(node.native_inference.slots.available_permits(), slots - 1);

    probe.finish.notify_one();
    let failure = wait(task).await.unwrap().unwrap_err();
    assert_eq!(failure.kind, TaskErrorKind::Cancelled);
    assert_eq!(node.native_inference.slots.available_permits(), slots);
    assert_eq!(node.inflight_requests(), 0);
}

#[tokio::test]
async fn dropping_a_task_future_releases_its_admission_slot() {
    let enter = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let node = task_node(
        &["embedding"],
        Arc::new(TaskBackend::parked(enter.clone(), release.clone())),
        None,
    )
    .await;
    let permits = node.native_inference.slots.available_permits();

    let task = {
        let node = node.clone();
        tokio::spawn(async move {
            node.native_run_task(
                MODEL,
                TaskRouting::LocalFirst,
                TaskRequest::Embed {
                    input: vec!["alpha".into()],
                },
            )
            .await
        })
    };
    tokio::time::timeout(std::time::Duration::from_secs(5), enter.notified())
        .await
        .expect("the parked backend must be reached");
    assert_eq!(
        node.native_inference.slots.available_permits(),
        permits - 1,
        "a running task holds one admission slot"
    );

    // Dropping the caller's future is the cancellation signal: the provider's
    // work stops and everything the task held is released.
    task.abort();
    let _ = task.await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while node.native_inference.slots.available_permits() != permits {
        assert!(
            std::time::Instant::now() < deadline,
            "a dropped task must release its admission slot"
        );
        tokio::task::yield_now().await;
    }
}
