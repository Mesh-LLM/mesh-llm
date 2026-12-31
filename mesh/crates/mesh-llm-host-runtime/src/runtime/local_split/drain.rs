//! Draining the serving instance before a planned change: the coordinator's
//! side (a cutover to new boundaries, a return to the split after a local
//! fallback) and the runtime loop's answer.

use super::{
    SplitCoordinatorAck, SplitCoordinatorDrainEvent, SplitCoordinatorEvent,
    SplitCoordinatorReturnEvent,
};
use crate::runtime::instance_lifecycle::{DrainCoordinator, DrainResult};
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

/// Ask the runtime loop to stop admitting requests to the serving instance,
/// then wait up to `timeout` for the ones in flight. Shared by a planned
/// cutover and a return to the split.
pub(super) async fn drain_and_wait(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    model_ref: &str,
    reason: &'static str,
    timeout: Duration,
) -> Option<(DrainAckLifecycle, Instant)> {
    let deadline = Instant::now() + timeout;
    let (ack, ack_rx) = tokio::sync::oneshot::channel();
    let event = SplitCoordinatorEvent::Drain(SplitCoordinatorDrainEvent {
        reason,
        deadline,
        ack,
    });
    // Queueing, acknowledgement and the drain share a single deadline.
    let request = async {
        event_tx.send(event).await.ok()?;
        ack_rx.await.ok()
    };
    let lifecycle = match tokio::time::timeout_at(deadline.into(), request).await {
        Ok(Some(lifecycle)) => lifecycle,
        _ => {
            tracing::warn!(
                model_ref,
                reason,
                "runtime loop did not acknowledge the drain"
            );
            return None;
        }
    };
    let mut record = tokio::time::timeout_at(deadline.into(), lifecycle.lock())
        .await
        .ok()?;
    if !record.begin_cutover_drain(deadline) {
        return None;
    }
    drop(record);
    let graceful = wait_for_cutover(&lifecycle, deadline).await;
    tracing::info!(
        model_ref,
        reason,
        graceful,
        "finished waiting for split transition"
    );
    graceful.then_some((lifecycle, deadline))
}

/// A voluntary cutover never cancels active work. An explicit unload may
/// take over the drain while we wait, even with the same or a later deadline.
pub(super) async fn wait_for_cutover(lifecycle: &DrainAckLifecycle, deadline: Instant) -> bool {
    let result = tokio::time::timeout_at(
        deadline.into(),
        DrainCoordinator::default().wait_for_unload_ready(lifecycle),
    )
    .await;
    let mut record = lifecycle.lock().await;
    if matches!(result, Ok(DrainResult::Graceful))
        && Instant::now() < deadline
        && record.owns_cutover_drain(deadline)
    {
        return true;
    }
    record.cancel_cutover_drain(deadline);
    false
}

/// The drain step of a planned cutover: the drained lifecycle, or `None`
/// when the loop did not drain (or did not answer in time), in which case
/// the cutover does not go ahead and the generation keeps serving.
pub(super) async fn drain_for_cutover(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    model_ref: &str,
    reason: &'static str,
) -> Option<(DrainAckLifecycle, Instant)> {
    drain_and_wait(event_tx, model_ref, reason, AUTO_BALANCE_DRAIN_TIMEOUT).await
}

/// Drains the local fallback before a return to the split and checks with
/// `recheck` that it still holds, as peers may have changed during the wait.
/// Only the owner of a completed drain may relaunch. An explicit unload or
/// a missing acknowledgement always takes precedence.
pub(super) async fn drain_for_return(
    event_tx: &tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    model_ref: &str,
    reason: &'static str,
    timeout: Duration,
    recheck: impl std::future::Future<Output = bool>,
) -> bool {
    let Some((lifecycle, deadline)) = drain_and_wait(event_tx, model_ref, reason, timeout).await
    else {
        return false;
    };
    recheck_or_reopen(&lifecycle, deadline, model_ref, reason, recheck).await
}

/// Whether the return still holds once the local model is drained. If not,
/// the local model takes requests again.
async fn recheck_or_reopen(
    lifecycle: &DrainAckLifecycle,
    deadline: Instant,
    model_ref: &str,
    reason: &'static str,
    recheck: impl std::future::Future<Output = bool>,
) -> bool {
    let rechecked = tokio::time::timeout(RETURN_RECHECK_LIMIT, recheck).await;
    let mut record = lifecycle.lock().await;
    if matches!(rechecked, Ok(true)) {
        return record.owns_cutover_drain(deadline);
    }
    record.cancel_cutover_drain(deadline);
    tracing::info!(
        model_ref,
        reason,
        timed_out = rechecked.is_err(),
        "split return no longer viable after the drain wait; the local model serves again"
    );
    false
}

/// Returns whether the split started; `false` means the runtime loop
/// tried, failed, and serves the model locally again.
pub(super) async fn request_return_to_split(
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

/// Lifecycle record offered by the runtime loop for a reversible drain.
pub(super) type DrainAckLifecycle =
    std::sync::Arc<tokio::sync::Mutex<crate::runtime::instance_lifecycle::InstanceLifecycleRecord>>;

/// Only a coordinator that received the reply may start a reversible drain.
/// A late reply or a cancelled request must never stop admissions.
pub(in crate::runtime) fn answer_drain(
    lifecycle: &DrainAckLifecycle,
    event: SplitCoordinatorDrainEvent,
) {
    if Instant::now() < event.deadline {
        let _ = event.ack.send(lifecycle.clone());
    }
}
