//! Returning to the split after a local fallback, on the model task's side:
//! how long the relaunch stands by for another coordinator, and what becomes of
//! the fallback's coordinator once the outcome is known. The coordinator's side
//! is in `local_split`.

use super::*;

/// The local fallback's coordinator, kept alive across a return to the
/// split. It asked for the relaunch and waits on `ack`; once the launch phase
/// knows the outcome, [`PendingSplitReturn::settle`] either retires it (the
/// split started with its own coordinator) or hands it back to the restored
/// local runtime, which would otherwise have nothing watching for peers.
pub(super) struct PendingSplitReturn {
    pub(super) ack: tokio::sync::oneshot::Sender<SplitCoordinatorAck>,
    pub(super) coordinator_task: Option<tokio::task::JoinHandle<()>>,
    pub(super) split_event_rx: Option<tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>>,
}

/// What a settled return leaves for the next event-loop pass.
pub(super) struct SettledSplitReturn {
    pub(super) coordinator_task: Option<tokio::task::JoinHandle<()>>,
    pub(super) split_event_rx: Option<tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>>,
}

impl PendingSplitReturn {
    /// `split_started` is true when the relaunch brought up a split runtime,
    /// which comes with a coordinator of its own; the old one is retired.
    /// Otherwise the model is local again and the old coordinator, told the
    /// relaunch was declined, keeps watching and is returned for re-arming.
    pub(super) fn settle(self, split_started: bool) -> Option<SettledSplitReturn> {
        if split_started {
            if let Some(task) = self.coordinator_task {
                task.abort();
            }
            let _ = self.ack.send(SplitCoordinatorAck::Accepted);
            return None;
        }
        let _ = self.ack.send(SplitCoordinatorAck::Declined);
        Some(SettledSplitReturn {
            coordinator_task: self.coordinator_task,
            split_event_rx: self.split_event_rx,
        })
    }

    /// Neither the split nor the local model started, for instance because
    /// another model took the memory in between. The model was serving before
    /// the return, so the launch is tried again after a delay instead of
    /// leaving it offline. `None` when a stop ends the wait.
    pub(super) async fn wait_to_retry(
        self,
        model_name: &str,
        stop_rx: &mut tokio::sync::watch::Receiver<bool>,
    ) -> Option<Self> {
        if !*stop_rx.borrow() {
            let _ = emit_event(OutputEvent::Warning {
                message: format!(
                    "Model '{model_name}' is offline: neither the split nor the local copy started; trying again in {}s",
                    SPLIT_STANDBY_RETRY_INTERVAL.as_secs()
                ),
                context: None,
            });
            tokio::select! {
                _ = tokio::time::sleep(SPLIT_STANDBY_RETRY_INTERVAL) => return Some(self),
                _ = stop_rx.changed() => {}
            }
        }
        self.abandon();
        None
    }

    /// The launch phase ended without serving: nothing is left to watch for.
    pub(super) fn abandon(self) {
        if let Some(task) = self.coordinator_task {
            task.abort();
        }
        let _ = self.ack.send(SplitCoordinatorAck::Failed);
    }
}

/// How long a return to the split may stand by for another coordinator's
/// stage assignment before the model is served locally again. The local
/// runtime stopped for the relaunch, so an open-ended wait would leave a
/// model that was working offline.
const RETURN_TO_SPLIT_STANDBY_LIMIT: Duration = Duration::from_secs(60);

/// How long to wait before the next split start attempt: the usual retry
/// interval, cut short so a return to the split standing by wakes at its
/// deadline instead of up to one interval later.
pub(super) fn split_retry_wait(
    restore_local_on_failure: bool,
    standby_since: Option<Instant>,
    now: Instant,
) -> Duration {
    let Some(since) = standby_since.filter(|_| restore_local_on_failure) else {
        return SPLIT_STANDBY_RETRY_INTERVAL;
    };
    let remaining =
        RETURN_TO_SPLIT_STANDBY_LIMIT.saturating_sub(now.saturating_duration_since(since));
    if remaining.is_zero() {
        // Past the deadline yet still standing by: a stage runs here.
        return SPLIT_STANDBY_RETRY_INTERVAL;
    }
    remaining.min(SPLIT_STANDBY_RETRY_INTERVAL)
}

/// Whether a return to the split that has stood by since `since` gives up
/// and serves the model locally again: past the limit, with no stage of
/// `coordinator` known to run here.
async fn return_standby_gives_up(
    node: &mesh::Node,
    model_ref: &str,
    restore_local_on_failure: bool,
    since: Instant,
    coordinator: iroh::EndpointId,
) -> bool {
    return_to_split_standby_expired(restore_local_on_failure, since, Instant::now())
        && standby_gives_up(stage_assigned_by(node, model_ref, Some(coordinator)).await)
}

/// End standby if the coordinator did not assign a stage before the deadline.
pub(super) async fn check_standby_limit(
    node: &mesh::Node,
    model_ref: &str,
    restore_local_on_failure: bool,
    standby: Option<(Instant, iroh::EndpointId)>,
) -> anyhow::Result<()> {
    let Some((since, coordinator)) = standby else {
        return Ok(());
    };
    if return_standby_gives_up(
        node,
        model_ref,
        restore_local_on_failure,
        since,
        coordinator,
    )
    .await
    {
        return Err(standby_limit_error(coordinator));
    }
    Ok(())
}

fn standby_limit_error(coordinator: iroh::EndpointId) -> anyhow::Error {
    anyhow::anyhow!(
        "split coordinator {} assigned no stage within {}s",
        coordinator.fmt_short(),
        RETURN_TO_SPLIT_STANDBY_LIMIT.as_secs()
    )
}

/// True when a return to the split has stood by since `since` for longer than
/// [`RETURN_TO_SPLIT_STANDBY_LIMIT`]. A first split start has no local model
/// to restore and keeps standing by.
fn return_to_split_standby_expired(
    restore_local_on_failure: bool,
    since: Instant,
    now: Instant,
) -> bool {
    restore_local_on_failure
        && now.saturating_duration_since(since) >= RETURN_TO_SPLIT_STANDBY_LIMIT
}

/// How long to wait for this node's own stage statuses. A free stage-control
/// loop answers at once; one loading a stage of any model answers only when the
/// load ends, and a stop must not wait for that.
const LOCAL_STAGE_STATUS_WAIT: Duration = Duration::from_secs(5);

/// Whether this node runs a stage of `model_ref` that `coordinator` assigned
/// (any coordinator when `None`), still starting or ready. A participant keeps
/// getting `Standby` after its stage was assigned, so the return-to-split
/// deadline must not restore a full local copy next to that stage. The
/// stage-control loop is asked, not the status cache: a newer coordinator's
/// claim shuts down the older stages there, so a stage from an earlier
/// coordinator or generation does not count.
pub(super) async fn stage_assigned_by(
    node: &mesh::Node,
    model_ref: &str,
    coordinator: Option<iroh::EndpointId>,
) -> StageAssignment {
    let query =
        node.query_local_stage_status(crate::inference::skippy::StageStatusFilter::default());
    let statuses = match tokio::time::timeout(LOCAL_STAGE_STATUS_WAIT, query)
        .await
        .unwrap_or_else(|_| Err(anyhow::anyhow!("no answer in {LOCAL_STAGE_STATUS_WAIT:?}")))
    {
        Ok(statuses) => statuses,
        Err(error) => {
            tracing::debug!(
                model_ref,
                error = %format!("{error:#}"),
                "stage status unknown past the standby deadline; standing by another round"
            );
            return StageAssignment::Unknown;
        }
    };
    let held = holds_stage_assigned_by(
        statuses.iter().map(|status| {
            (
                status.model_id.as_str(),
                status.coordinator_id,
                status.state,
            )
        }),
        model_ref,
        coordinator,
    );
    if held {
        StageAssignment::Held
    } else {
        StageAssignment::None
    }
}

/// What the stage-control loop says about a stage assigned by the current
/// coordinator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StageAssignment {
    /// A `Starting` or `Ready` stage from that coordinator runs here.
    Held,
    /// The loop answered and runs no such stage.
    None,
    /// The loop did not answer (busy loading, or timed out): the stage may
    /// well be there.
    Unknown,
}

/// Whether a participant past the standby deadline gives up and serves the
/// model locally. Only a loop that answered with no stage from the current
/// coordinator counts; an unknown status stands by another round, so a stage
/// whose status reply timed out never gets a local copy beside it.
pub(super) fn standby_gives_up(assignment: StageAssignment) -> bool {
    assignment == StageAssignment::None
}

/// The decision of [`stage_assigned_by`] over `(model, assigning
/// coordinator, state)` triples; `None` accepts any coordinator.
fn holds_stage_assigned_by<'s>(
    stages: impl IntoIterator<
        Item = (
            &'s str,
            Option<iroh::EndpointId>,
            crate::inference::skippy::StageRuntimeState,
        ),
    >,
    model_ref: &str,
    coordinator: Option<iroh::EndpointId>,
) -> bool {
    stages.into_iter().any(|(model, assigned_by, state)| {
        model == model_ref
            && coordinator.is_none_or(|coordinator| assigned_by == Some(coordinator))
            && matches!(
                state,
                crate::inference::skippy::StageRuntimeState::Starting
                    | crate::inference::skippy::StageRuntimeState::Ready
            )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// Stands in for a fallen-back coordinator: asks to return to the split
    /// and, while the relaunch is declined, keeps watching and asks again.
    /// Counts its requests.
    fn fake_fallback_coordinator(
        event_tx: tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
        requests: Arc<AtomicU32>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            loop {
                requests.fetch_add(1, Ordering::SeqCst);
                let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
                let event = SplitCoordinatorEvent::ReturnToSplit(
                    crate::runtime::local_split::SplitCoordinatorReturnEvent {
                        reason: "membership_changed",
                        ack: ack_tx,
                    },
                );
                if event_tx.send(event).await.is_err() {
                    return;
                }
                if !matches!(ack_rx.await, Ok(SplitCoordinatorAck::Declined)) {
                    return;
                }
            }
        })
    }

    async fn next_return_ack(
        rx: &mut tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>,
    ) -> tokio::sync::oneshot::Sender<SplitCoordinatorAck> {
        match rx.recv().await {
            Some(SplitCoordinatorEvent::ReturnToSplit(event)) => event.ack,
            _ => panic!("expected a return-to-split request"),
        }
    }

    #[tokio::test]
    async fn a_failed_relaunch_rearms_the_coordinator_for_a_second_recovery() {
        let requests = Arc::new(AtomicU32::new(0));
        let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
        let task = fake_fallback_coordinator(event_tx, requests.clone());

        // First return: the split does not start, the model is local again.
        let mut event_rx = event_rx;
        let ack = next_return_ack(&mut event_rx).await;
        let rearmed = PendingSplitReturn {
            ack,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        }
        .settle(false)
        .expect("a restored local runtime takes the coordinator back");
        let task = rearmed.coordinator_task.expect("coordinator kept");
        let mut event_rx = rearmed.split_event_rx.expect("its events are rewired");

        // Peers are healthy later: the same coordinator asks again through
        // the rewired channel, and this time the split starts.
        let ack = next_return_ack(&mut event_rx).await;
        assert!(!task.is_finished(), "the coordinator kept watching");
        assert_eq!(requests.load(Ordering::SeqCst), 2);
        let settled = PendingSplitReturn {
            ack,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        }
        .settle(true);
        assert!(settled.is_none(), "the old coordinator is retired");
    }

    /// The relaunch failed and so did the local reload: the return is kept for
    /// another try, with its coordinator still waiting for the outcome.
    #[tokio::test(start_paused = true)]
    async fn a_return_that_restored_nothing_is_tried_again_after_a_delay() {
        let requests = Arc::new(AtomicU32::new(0));
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(4);
        let task = fake_fallback_coordinator(event_tx, requests.clone());
        let pending = PendingSplitReturn {
            ack: next_return_ack(&mut event_rx).await,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        };
        let (_stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);

        let failed_at = tokio::time::Instant::now();
        let pending = pending
            .wait_to_retry("model-a", &mut stop_rx)
            .await
            .expect("the launch is tried again");
        assert!(failed_at.elapsed() >= SPLIT_STANDBY_RETRY_INTERVAL);

        // This try restores the local model: the coordinator watches again.
        let mut rearmed = pending.settle(false).expect("coordinator handed back");
        let mut event_rx = rearmed.split_event_rx.take().expect("its events");
        let _ack = next_return_ack(&mut event_rx).await;
        assert_eq!(requests.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_ends_the_wait_to_retry_a_return() {
        let requests = Arc::new(AtomicU32::new(0));
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(4);
        let task = fake_fallback_coordinator(event_tx, requests);
        let pending = PendingSplitReturn {
            ack: next_return_ack(&mut event_rx).await,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        };
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
        let failed_at = tokio::time::Instant::now();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let _ = stop_tx.send(true);
        });

        let retried = pending.wait_to_retry("model-a", &mut stop_rx).await;
        assert!(retried.is_none());
        assert!(failed_at.elapsed() < SPLIT_STANDBY_RETRY_INTERVAL);
    }

    #[tokio::test]
    async fn an_abandoned_return_stops_the_coordinator() {
        let requests = Arc::new(AtomicU32::new(0));
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(4);
        let task = fake_fallback_coordinator(event_tx, requests.clone());
        let ack = next_return_ack(&mut event_rx).await;
        PendingSplitReturn {
            ack,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        }
        .abandon();
        tokio::task::yield_now().await;
        assert_eq!(requests.load(Ordering::SeqCst), 1, "no second request");
    }

    /// The first standby comes after an election delay, and retries are
    /// 30 s apart: a return that stood by at 0 s and again at 38 s wakes at
    /// the 60 s deadline, not at 68 s, so local service comes back on time.
    #[test]
    fn a_return_standing_by_wakes_at_its_deadline() {
        let since = Instant::now();
        let at = |secs| since + Duration::from_secs(secs);
        assert_eq!(
            split_retry_wait(true, Some(since), at(0)),
            SPLIT_STANDBY_RETRY_INTERVAL
        );
        assert_eq!(
            split_retry_wait(true, Some(since), at(38)),
            Duration::from_secs(22)
        );
        assert_eq!(
            split_retry_wait(true, Some(since), at(59)),
            Duration::from_secs(1)
        );
        // Past the deadline, still standing by for a stage that runs here.
        assert_eq!(
            split_retry_wait(true, Some(since), at(61)),
            SPLIT_STANDBY_RETRY_INTERVAL
        );
        // A first split start has nothing local to restore: no deadline.
        assert_eq!(
            split_retry_wait(false, Some(since), at(38)),
            SPLIT_STANDBY_RETRY_INTERVAL
        );
        assert_eq!(
            split_retry_wait(true, None, at(38)),
            SPLIT_STANDBY_RETRY_INTERVAL
        );
    }

    #[test]
    fn repeated_standby_on_a_return_restores_local_once_the_limit_passes() {
        let since = Instant::now();
        // The loop retries every SPLIT_STANDBY_RETRY_INTERVAL (30 s), or
        // sooner on peer changes; each retry that stands by again checks the
        // same start time.
        for retry_after in [0, 2, 30, 59] {
            assert!(!return_to_split_standby_expired(
                true,
                since,
                since + Duration::from_secs(retry_after)
            ));
        }
        assert!(return_to_split_standby_expired(
            true,
            since,
            since + RETURN_TO_SPLIT_STANDBY_LIMIT
        ));
        assert!(return_to_split_standby_expired(
            true,
            since,
            since + Duration::from_secs(90)
        ));
        // A first split start has nothing local to restore.
        assert!(!return_to_split_standby_expired(
            false,
            since,
            since + Duration::from_secs(3600)
        ));
    }

    /// Past the deadline, the first status query times out and the second
    /// finds the stage Ready: neither round launches a local copy.
    #[tokio::test(start_paused = true)]
    async fn a_timed_out_status_query_does_not_launch_a_local_copy() {
        use crate::inference::skippy::{StageControlCommand, StageControlResponse};
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .unwrap();
        let coordinator = iroh::SecretKey::from_bytes(&[2; 32]).public();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            let mut answered = 0;
            while let Some(command) = rx.recv().await {
                match command {
                    StageControlCommand::Execute { resp, .. } => {
                        answered += 1;
                        if answered == 1 {
                            // Busy loading: never replies, so the query times out.
                            std::mem::forget(resp);
                            continue;
                        }
                        let mut status = crate::inference::skippy::test_stage_status_snapshot();
                        status.model_id = "model-a".into();
                        status.coordinator_id = Some(coordinator);
                        status.state = crate::inference::skippy::StageRuntimeState::Ready;
                        let _ = resp.send(Ok(StageControlResponse::Status(vec![status])));
                    }
                    StageControlCommand::ValidateLoad { resp, .. } => {
                        let _ = resp.send(None);
                    }
                }
            }
        });
        *node.stage_control_tx.lock().await = Some(tx);

        let first = stage_assigned_by(&node, "model-a", Some(coordinator)).await;
        assert_eq!(first, StageAssignment::Unknown);
        assert!(!standby_gives_up(first));
        let second = stage_assigned_by(&node, "model-a", Some(coordinator)).await;
        assert_eq!(second, StageAssignment::Held);
        assert!(!standby_gives_up(second));
        assert!(standby_gives_up(StageAssignment::None));
    }

    /// A load of any model holds the stage gate until it ends: the status is
    /// unknown for this round instead of holding the launch, and a stop, for
    /// as long as that load.
    #[tokio::test(start_paused = true)]
    async fn a_load_holding_the_stage_gate_leaves_the_status_unknown() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .unwrap();
        let _load = node.stage_control_tx.lock().await;

        let assigned = tokio::time::timeout(
            SPLIT_STANDBY_RETRY_INTERVAL,
            stage_assigned_by(&node, "model-a", None),
        )
        .await
        .expect("the status must not wait for the load");
        assert_eq!(assigned, StageAssignment::Unknown);
    }

    /// The coordinator changed from A to B while this node was standing by,
    /// and B assigned it a stage that is ready. The next standby round
    /// crosses the deadline: the node keeps its stage instead of loading a
    /// local copy. A stage left from A, or one that failed, does not count.
    #[test]
    fn a_stage_from_the_current_coordinator_keeps_the_participant_standing_by() {
        use crate::inference::skippy::StageRuntimeState::{Failed, Ready, Starting};
        let key = |seed: u8| iroh::SecretKey::from_bytes(&[seed; 32]).public();
        let (old, current) = (key(1), key(2));
        let model = "model-a";

        assert!(holds_stage_assigned_by(
            [(model, Some(current), Ready)],
            model,
            Some(current)
        ));
        assert!(holds_stage_assigned_by(
            [(model, Some(old), Ready), (model, Some(current), Starting)],
            model,
            Some(current)
        ));
        assert!(!holds_stage_assigned_by(
            [(model, Some(old), Ready)],
            model,
            Some(current)
        ));
        assert!(!holds_stage_assigned_by(
            [
                (model, Some(current), Failed),
                ("model-b", Some(current), Ready)
            ],
            model,
            Some(current)
        ));
        assert!(!holds_stage_assigned_by([], model, Some(current)));
        // With no coordinator named, a stage from any coordinator counts.
        assert!(holds_stage_assigned_by(
            [(model, Some(old), Ready)],
            model,
            None
        ));
        assert!(!holds_stage_assigned_by(
            [(model, Some(old), Failed), ("model-b", Some(old), Ready)],
            model,
            None
        ));
    }
}
