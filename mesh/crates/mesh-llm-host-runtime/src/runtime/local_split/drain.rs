//! Draining the serving instance before a planned change: the coordinator's
//! side (a cutover to new boundaries, a return to the split after a local
//! fallback) and the runtime loop's answer.

use super::{
    SplitCoordinatorAck, SplitCoordinatorDrainEvent, SplitCoordinatorEvent,
    SplitCoordinatorReturnEvent,
};
use anyhow::Result;
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;

/// Longest a planned performance cutover waits for in-flight requests.
pub(super) const AUTO_BALANCE_DRAIN_TIMEOUT: Duration = Duration::from_secs(180);

/// Longest a return to the split waits for the local fallback's in-flight
/// requests: the same bound as a planned cutover.
pub(super) const RETURN_TO_SPLIT_DRAIN_TIMEOUT: Duration = AUTO_BALANCE_DRAIN_TIMEOUT;

/// Longest the recheck after a drain may take. It asks each peer in turn, up
/// to 30 s each, while the drained local model turns requests away.
const RETURN_RECHECK_LIMIT: Duration = Duration::from_secs(30);

/// How a drain request ended.
pub(super) enum DrainOutcome {
    /// The loop stopped admissions and the wait for in-flight work ended
    /// (gracefully or at the deadline). The caller either goes on or
    /// reopens `lifecycle`.
    Drained { lifecycle: DrainAckLifecycle },
    /// The loop answered that it cannot drain, or has ended.
    NotDraining,
    /// No answer within the deadline: the loop's state is unknown, and the
    /// time spent waiting may have changed what the caller decided on. A
    /// late answer finds nobody waiting and the loop reopens admissions.
    NoAnswer,
}

/// Ask the runtime loop to stop admitting requests to the serving instance,
/// then wait up to `timeout` for the ones in flight. Shared by a planned
/// cutover and a return to the split.
pub(super) async fn drain_and_wait(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    model_ref: &str,
    reason: &'static str,
    timeout: Duration,
) -> DrainOutcome {
    let (ack, ack_rx) = tokio::sync::oneshot::channel();
    let event = SplitCoordinatorEvent::Drain(SplitCoordinatorDrainEvent {
        reason,
        deadline: Instant::now() + timeout,
        ack,
    });
    if event_tx.send(event).await.is_err() {
        return DrainOutcome::NotDraining;
    }
    match await_drain_ack(ack_rx, timeout).await {
        DrainAck::Draining(lifecycle) => {
            wait_for_drained(&lifecycle, model_ref, reason).await;
            DrainOutcome::Drained { lifecycle }
        }
        DrainAck::Refused => DrainOutcome::NotDraining,
        DrainAck::Missing => {
            tracing::warn!(
                model_ref,
                reason,
                "runtime loop did not acknowledge the drain within the deadline"
            );
            DrainOutcome::NoAnswer
        }
    }
}

/// The runtime loop's answer to a drain request, as the coordinator saw it.
enum DrainAck {
    Draining(DrainAckLifecycle),
    Refused,
    Missing,
}

/// Bounded wait for the drain acknowledgement. A dropped sender is no
/// answer either: the loop may be gone, or may have marked the instance
/// before failing.
async fn await_drain_ack(
    mut ack_rx: tokio::sync::oneshot::Receiver<Option<DrainAckLifecycle>>,
    timeout: Duration,
) -> DrainAck {
    match tokio::time::timeout(timeout, &mut ack_rx).await {
        Ok(Ok(Some(lifecycle))) => DrainAck::Draining(lifecycle),
        Ok(Ok(None)) => DrainAck::Refused,
        Ok(Err(_)) | Err(_) => {
            // Closing first means a later answer fails to send and the
            // loop reopens admissions itself; one that slipped in before
            // the close is reopened here.
            ack_rx.close();
            if let Ok(Some(lifecycle)) = ack_rx.try_recv() {
                let _ = lifecycle.lock().await.reopen_after_drain();
            }
            DrainAck::Missing
        }
    }
}

/// Waits until the drained instance has no request in flight, or its
/// deadline passed.
async fn wait_for_drained(lifecycle: &DrainAckLifecycle, model_ref: &str, reason: &'static str) {
    let started = Instant::now();
    let result = crate::runtime::instance_lifecycle::DrainCoordinator::default()
        .wait_for_unload_ready(lifecycle)
        .await;
    tracing::info!(
        model_ref,
        reason,
        drain_ms = started.elapsed().as_millis() as u64,
        graceful = matches!(
            result,
            crate::runtime::instance_lifecycle::DrainResult::Graceful
        ),
        "serving instance drained"
    );
}

/// The drain step of a planned cutover: the drained lifecycle, or `None`
/// when the loop did not drain (or did not answer in time), in which case
/// the cutover does not go ahead and the generation keeps serving.
pub(super) async fn drain_for_cutover(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    model_ref: &str,
    reason: &'static str,
) -> Option<DrainAckLifecycle> {
    match drain_and_wait(event_tx, model_ref, reason, AUTO_BALANCE_DRAIN_TIMEOUT).await {
        DrainOutcome::Drained { lifecycle } => Some(lifecycle),
        DrainOutcome::NotDraining | DrainOutcome::NoAnswer => None,
    }
}

/// Checks again whether a return to the split still holds, as the
/// coordinator does before its first drain.
pub(super) trait ReturnRecheck<T> {
    fn recheck(&mut self) -> impl std::future::Future<Output = Option<T>> + Send + '_;
}

/// How a return to the split ended.
pub(super) enum ReturnAttempt<T> {
    /// The recheck failed: no `ReturnToSplit` was sent and the local model
    /// serves.
    NotViable,
    /// No drain was acknowledged, so the model may still be taking
    /// requests, or the recheck after one took too long: no `ReturnToSplit`
    /// was sent, the local model serves, and the caller backs off on these
    /// stage nodes.
    Unconfirmed(T),
    /// `ReturnToSplit` was sent for these stage nodes.
    Requested(T, Result<bool>),
}

/// Drains the local fallback, checks the return again with `recheck` (peers
/// may have changed during the wait), and asks the loop to relaunch the
/// split.
///
/// The relaunch only follows a drain the loop acknowledged, so nothing it
/// admitted after the drain is shut down. A loop that does not answer in
/// time is unknown, not a refusal: its late answer reopens admissions, so a
/// return that still holds drains again, and if that drain is not
/// acknowledged either the local model stays. A loop that refuses to drain
/// is not admitting requests (its instance is not serving), so the return
/// goes ahead with the nodes already checked, as before draining existed.
pub(super) async fn return_after_drain<T, R: ReturnRecheck<T>>(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    model_ref: &str,
    reason: &'static str,
    timeout: Duration,
    stage_nodes: T,
    recheck: &mut R,
) -> ReturnAttempt<T> {
    let mut stage_nodes = stage_nodes;
    let mut unanswered = false;
    loop {
        match drain_and_wait(event_tx, model_ref, reason, timeout).await {
            DrainOutcome::Drained { lifecycle } => {
                let rechecked = tokio::time::timeout(RETURN_RECHECK_LIMIT, recheck.recheck()).await;
                let timed_out = rechecked.is_err();
                let Some(nodes) = settle_after_drain(&lifecycle, rechecked.ok().flatten()).await
                else {
                    if timed_out {
                        log_slow_recheck(model_ref, reason);
                        return ReturnAttempt::Unconfirmed(stage_nodes);
                    }
                    log_return_fell_through(model_ref, reason);
                    return ReturnAttempt::NotViable;
                };
                return request_return(event_tx, reason, nodes).await;
            }
            DrainOutcome::NotDraining => {
                log_undrained_return(model_ref, reason);
                return request_return(event_tx, reason, stage_nodes).await;
            }
            DrainOutcome::NoAnswer if unanswered => {
                log_unacknowledged_return(model_ref, reason);
                return ReturnAttempt::Unconfirmed(stage_nodes);
            }
            DrainOutcome::NoAnswer => {
                let Some(nodes) = recheck.recheck().await else {
                    log_return_fell_through(model_ref, reason);
                    return ReturnAttempt::NotViable;
                };
                stage_nodes = nodes;
                unanswered = true;
            }
        }
    }
}

async fn request_return<T>(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    reason: &'static str,
    stage_nodes: T,
) -> ReturnAttempt<T> {
    let requested = request_return_to_split(event_tx, reason).await;
    ReturnAttempt::Requested(stage_nodes, requested)
}

fn log_undrained_return(model_ref: &str, reason: &'static str) {
    tracing::warn!(
        model_ref,
        reason,
        "local fallback could not drain before the split relaunch; it is not admitting requests"
    );
}

fn log_unacknowledged_return(model_ref: &str, reason: &'static str) {
    tracing::warn!(
        model_ref,
        reason,
        "local fallback did not acknowledge a drain twice; keeping the local model"
    );
}

fn log_slow_recheck(model_ref: &str, reason: &'static str) {
    tracing::warn!(
        model_ref,
        reason,
        "split peers took too long to confirm the return after the drain; the local model serves again"
    );
}

fn log_return_fell_through(model_ref: &str, reason: &'static str) {
    tracing::info!(
        model_ref,
        reason,
        "split return no longer viable after the drain wait; the local model serves again"
    );
}

/// After a drain, keeps the return going when `recheck` still finds it
/// viable. When it does not, the drained local model takes requests again
/// with its in-flight count kept, the way a failed planned cutover resumes
/// its generation, and `None` is returned.
async fn settle_after_drain<T>(lifecycle: &DrainAckLifecycle, recheck: Option<T>) -> Option<T> {
    if recheck.is_none() {
        let _ = lifecycle.lock().await.reopen_after_drain();
    }
    recheck
}

/// Returns whether the split started; `false` means the runtime loop
/// tried, failed, and serves the model locally again.
async fn request_return_to_split(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    reason: &'static str,
) -> Result<bool> {
    let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
    let event = SplitCoordinatorEvent::ReturnToSplit(SplitCoordinatorReturnEvent {
        reason,
        ack: ack_tx,
    });
    if event_tx.send(event).await.is_err() {
        anyhow::bail!("publish split relaunch to runtime loop: receiver closed");
    }
    match ack_rx.await {
        Ok(SplitCoordinatorAck::Accepted) => Ok(true),
        Ok(SplitCoordinatorAck::Declined) => Ok(false),
        Ok(SplitCoordinatorAck::Failed) => {
            anyhow::bail!("runtime loop ended before the split relaunch")
        }
        Err(_) => anyhow::bail!("runtime loop dropped split relaunch ack"),
    }
}

/// Lifecycle record the runtime loop hands back once a generation drained.
pub(super) type DrainAckLifecycle =
    std::sync::Arc<tokio::sync::Mutex<crate::runtime::instance_lifecycle::InstanceLifecycleRecord>>;

/// How the runtime loop answered a [`SplitCoordinatorDrainEvent`].
#[derive(Debug)]
pub(in crate::runtime) enum DrainAnswer {
    /// Admissions stopped and the coordinator holds the record.
    Draining,
    /// The instance could not enter draining; nothing changed.
    Refused(crate::runtime::instance_lifecycle::InstanceLifecycleError),
    /// The coordinator stopped waiting before the answer arrived, so nobody
    /// would ever resume or finish this drain: admissions reopened.
    Abandoned,
}

/// The runtime loop's side of a drain: stop admissions and hand the record
/// to the coordinator. A coordinator whose acknowledgement deadline passed
/// has dropped its receiver; a drain started for it would turn requests
/// away for good, so the instance serves again, keeping its in-flight
/// tracker. A drain some earlier request already holds is left alone.
pub(in crate::runtime) async fn answer_drain(
    lifecycle: &std::sync::Arc<
        tokio::sync::Mutex<crate::runtime::instance_lifecycle::InstanceLifecycleRecord>,
    >,
    event: SplitCoordinatorDrainEvent,
) -> DrainAnswer {
    let mut record = lifecycle.lock().await;
    let was_serving =
        record.state() == crate::runtime::instance_lifecycle::InstanceLifecycleState::Serving;
    if let Err(error) = record.mark_draining(event.deadline) {
        let _ = event.ack.send(None);
        return DrainAnswer::Refused(error);
    }
    // The record stays locked until the answer is out, so no drain waiter
    // sees the instance draining before it is known whether one exists.
    if event.ack.send(Some(lifecycle.clone())).is_ok() {
        return DrainAnswer::Draining;
    }
    if was_serving {
        let _ = record.reopen_after_drain();
    }
    DrainAnswer::Abandoned
}
