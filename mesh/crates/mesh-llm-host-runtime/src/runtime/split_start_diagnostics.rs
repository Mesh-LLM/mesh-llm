//! Active warnings for a split start that cannot make progress.
//!
//! A split start fails on one node, the elected coordinator, and every other
//! participant only learns that the coordinator has not assigned stages yet.
//! Without these warnings the coordinator logs its failure once and the
//! participants log `standing by for stage assignment` forever, while
//! `/api/status` on every node reads as an idle split that is still forming.
//!
//! Both warnings are keyed by runtime instance, so two startup tasks for the
//! same model never clear each other's warnings; the model ref stays in the
//! text. A start clears its own warnings, and the start failures that ended
//! instances of the same model left behind.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use mesh_llm_runtime_event_contracts::{DiagnosticEventKind, ReasonCode, UnknownReasonCode};

use super::local_split::{MIN_STAGE_SOURCE_LOAD_TIMEOUT, STAGE_SOURCE_LOAD_ALLOWANCE};
use super::tracing_writer::submit_warning;

/// The split start stopped on this node with an error it will not retry.
const SPLIT_START_FAILED_REASON: &str = "split_start_failed";

/// This node has waited on the same coordinator past [`SPLIT_STANDBY_STALL_AFTER`].
const SPLIT_STANDBY_STALLED_REASON: &str = "split_standby_stalled";

/// How long a participant waits on one coordinator before it reports the
/// split as stalled: 40 minutes. A participant shows no stage until its own
/// load is accepted and its package is fetched, and the coordinator loads
/// stages one at a time, so a shorter wait fires on large splits that are
/// still forming.
pub(super) const SPLIT_STANDBY_STALL_AFTER: Duration =
    MIN_STAGE_SOURCE_LOAD_TIMEOUT.saturating_add(STAGE_SOURCE_LOAD_ALLOWANCE);

/// `HumanSummary` refuses longer text, which would drop the explanation.
const MAX_SUMMARY_BYTES: usize = 512;

/// Room for the model ref in a summary. A longer alias is cut so the fixed
/// wording and the start error still fit in [`MAX_SUMMARY_BYTES`].
const MAX_MODEL_REF_BYTES: usize = 160;

fn failed_summary(model_ref: &str, error: &str) -> String {
    format!(
        "Split start for {model_ref} stopped: {error}. Fix the cause, then restart \
         mesh-llm on this node."
    )
}

/// The failure summary with the model ref and the error cut to fit
/// [`MAX_SUMMARY_BYTES`]: the alias gets at most [`MAX_MODEL_REF_BYTES`], the
/// error gets what the fixed wording and the alias leave.
fn bounded_failed_summary(model_ref: &str, error: &str) -> String {
    let model_ref = shorten(model_ref, MAX_MODEL_REF_BYTES);
    let error_budget = MAX_SUMMARY_BYTES.saturating_sub(failed_summary(&model_ref, "").len());
    let error = shorten(error, error_budget);
    failed_summary(&model_ref, &error)
}

fn stalled_summary(model_ref: &str, coordinator: &str, waited: Duration) -> String {
    format!(
        "Split for {model_ref} has waited {} min on coordinator {coordinator} with no \
         stage assignment. Check that node's active warnings and log.",
        waited.as_secs() / 60
    )
}

/// Cut `text` to at most `max` bytes on a character boundary, marking the cut.
fn shorten(text: &str, max: usize) -> std::borrow::Cow<'_, str> {
    if text.len() <= max {
        return text.into();
    }
    const MARK: &str = "...";
    let mut end = max.saturating_sub(MARK.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{MARK}", &text[..end]).into()
}

/// Start failures of instances whose start loop has ended, by instance, with
/// every name of their model (model ref, served name, config id). A later
/// start of the model under any of these names clears them.
fn ended_failures() -> &'static Mutex<HashMap<String, Vec<String>>> {
    static ENDED: OnceLock<Mutex<HashMap<String, Vec<String>>>> = OnceLock::new();
    ENDED.get_or_init(Default::default)
}

/// Stall clears that the full queue dropped after their tracker was gone,
/// and the retry task that sends them again until accepted.
#[derive(Debug, Default)]
struct PendingStallClears {
    instances: HashSet<String>,
    /// The running retry task, if any. Set only once a task is spawned, so a
    /// clear kept where no runtime could take a task does not stop the next
    /// one from starting it.
    retry_task: Option<u64>,
    next_task: u64,
}

fn pending_stall_clears() -> &'static Mutex<PendingStallClears> {
    static PENDING: OnceLock<Mutex<PendingStallClears>> = OnceLock::new();
    PENDING.get_or_init(Default::default)
}

fn lock_pending_stall_clears() -> std::sync::MutexGuard<'static, PendingStallClears> {
    pending_stall_clears()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// How often a pending stall clear is sent again.
const PENDING_CLEAR_RETRY: Duration = Duration::from_secs(1);

/// Frees the retry slot when its task ends, including when the runtime drops
/// the task before it finishes, so a later clear starts a new task.
struct RetryTaskSlot(u64);

impl Drop for RetryTaskSlot {
    fn drop(&mut self) {
        let mut pending = lock_pending_stall_clears();
        if pending.retry_task == Some(self.0) {
            pending.retry_task = None;
        }
    }
}

/// Keep a stall clear the engine dropped when its tracker went away, and
/// start the retry task if none is running.
fn keep_stall_clear(instance_id: &str) {
    let mut pending = lock_pending_stall_clears();
    pending.instances.insert(instance_id.to_string());
    if pending.retry_task.is_some() {
        return;
    }
    // Without a runtime the clear stays kept, and the next kept clear
    // starts the task for both.
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let task = pending.next_task;
    pending.next_task = pending.next_task.wrapping_add(1);
    pending.retry_task = Some(task);
    drop(pending);
    let slot = RetryTaskSlot(task);
    runtime.spawn(async move {
        let _slot = slot;
        loop {
            tokio::time::sleep(PENDING_CLEAR_RETRY).await;
            if !retry_pending_stall_clears(task) {
                break;
            }
        }
    });
}

/// Send the pending stall clears again from retry task `task`. Returns
/// whether some are still pending. When none are, the task gives up its slot
/// under the same lock, so a clear kept right after starts a new task.
fn retry_pending_stall_clears(task: u64) -> bool {
    let mut pending = lock_pending_stall_clears();
    pending
        .instances
        .retain(|instance| !clear_split_standby_stalled(instance));
    if !pending.instances.is_empty() {
        return true;
    }
    if pending.retry_task == Some(task) {
        pending.retry_task = None;
    }
    false
}

/// Report a split start that stopped with an error the loop will not retry.
/// The start loop of `instance_id` ends with this report. `other_names` are
/// the other names the model may start under later, such as the config id
/// behind a declared alias, so that a local start under one of them clears
/// the failure too.
pub(super) fn report_split_start_failed(
    instance_id: &str,
    model_ref: &str,
    other_names: &[&str],
    error: &str,
) {
    let mut names = vec![model_ref.to_string()];
    for name in other_names {
        if !name.is_empty() && !names.iter().any(|known| known == name) {
            names.push((*name).to_string());
        }
    }
    // Raise under the lock, so a clear that finds the entry always submits
    // its WarningCleared after this WarningRaised. `submit` does not take
    // this lock.
    let mut ended = ended_failures()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ended.insert(instance_id.to_string(), names);
    submit(
        DiagnosticEventKind::WarningRaised,
        SPLIT_START_FAILED_REASON,
        instance_id,
        Some(&bounded_failed_summary(model_ref, error)),
    );
}

/// Report a participant that has waited on one coordinator for `waited`.
fn report_split_standby_stalled(
    instance_id: &str,
    model_ref: &str,
    coordinator: &str,
    waited: Duration,
) -> bool {
    tracing::warn!("{}", stalled_summary(model_ref, coordinator, waited));
    let model_ref = shorten(model_ref, MAX_MODEL_REF_BYTES);
    let summary = stalled_summary(&model_ref, coordinator, waited);
    submit(
        DiagnosticEventKind::WarningRaised,
        SPLIT_STANDBY_STALLED_REASON,
        instance_id,
        Some(&shorten(&summary, MAX_SUMMARY_BYTES)),
    )
}

/// Clear the warnings of `instance_id` once its split has started, and the
/// start failures that ended instances of `model_ref` left behind.
pub(super) fn clear_split_start_warnings(instance_id: &str, model_ref: &str) {
    for reason in [SPLIT_START_FAILED_REASON, SPLIT_STANDBY_STALLED_REASON] {
        submit(
            DiagnosticEventKind::WarningCleared,
            reason,
            instance_id,
            None,
        );
    }
    clear_ended_split_start_failures(model_ref);
}

/// Clear the start failures that ended split instances of `model_ref` left
/// behind, once the model runs again, split or local. Warnings of instances
/// whose start loop is still running stay.
pub(super) fn clear_ended_split_start_failures(model_ref: &str) {
    // Clear under the same lock as the raise: see report_split_start_failed.
    let mut ended = ended_failures()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let names_model = |names: &Vec<String>| names.iter().any(|name| name == model_ref);
    let instances: Vec<String> = ended
        .iter()
        .filter(|(_, names)| names_model(names))
        .map(|(instance, _)| instance.clone())
        .collect();
    // An entry is forgotten only once its clear is accepted, so a clear the
    // full queue dropped is sent again the next time the model starts.
    for instance in instances {
        if submit(
            DiagnosticEventKind::WarningCleared,
            SPLIT_START_FAILED_REASON,
            &instance,
            None,
        ) {
            ended.remove(&instance);
        }
    }
}

/// Clear only the stall warning, keeping a `split_start_failed` raised by
/// this instance.
fn clear_split_standby_stalled(instance_id: &str) -> bool {
    submit(
        DiagnosticEventKind::WarningCleared,
        SPLIT_STANDBY_STALLED_REASON,
        instance_id,
        None,
    )
}

/// Whether this node already runs, or is loading, a stage of `model_ref`.
///
/// Only the coordinator ever leaves the start loop with `Started`: a
/// participant keeps getting `Standby` every round even after the coordinator
/// assigned it a stage, because stages reach it through stage control. Its
/// own stage statuses are the only sign that the split is not stalled.
async fn has_local_stage(node: &crate::mesh::Node, model_ref: &str) -> bool {
    let local = node.id();
    node.stage_runtime_statuses().await.iter().any(|status| {
        status.node_id == Some(local)
            && status.model_id == model_ref
            && matches!(
                status.state,
                crate::inference::skippy::StageRuntimeState::Starting
                    | crate::inference::skippy::StageRuntimeState::Ready
            )
    })
}

/// Whether the elected coordinator already serves the model. A split needs
/// fewer stages than it has candidates, so an unassigned candidate keeps
/// standing by while the split it waits on is healthy.
async fn coordinator_hosts_model(
    node: &crate::mesh::Node,
    coordinator: iroh::EndpointId,
    model_ref: &str,
    model_name: &str,
) -> bool {
    node.peers().await.iter().any(|peer| {
        peer.id == coordinator
            && (crate::mesh::routes_model(peer, model_ref)
                || crate::mesh::routes_model(peer, model_name))
    })
}

/// Hand one warning change, keyed by `instance_id`, to the event engine.
/// Returns false when the engine dropped it, so the caller keeps it pending.
fn submit(
    kind: DiagnosticEventKind,
    reason: &str,
    instance_id: &str,
    message: Option<&str>,
) -> bool {
    let reason =
        UnknownReasonCode::new(reason).expect("the reason code is within the contract bound");
    submit_warning(kind, ReasonCode::Unknown(reason), instance_id, message)
}

/// What the start loop should do with the stall warning after one standby round.
#[derive(Debug, PartialEq, Eq)]
enum StandbyStall {
    /// Nothing to report or clear.
    Quiet,
    /// The wait on this coordinator just reached [`SPLIT_STANDBY_STALL_AFTER`].
    Raise(Duration),
    /// A raised warning no longer holds: the split is making progress, or
    /// another coordinator was elected and gets its own full wait.
    Clear,
}

/// Tracks how long one runtime instance has stood by for one coordinator
/// while the split made no progress, so the stall warning is raised once and
/// cleared when it stops being true. Dropping the tracker, which happens on
/// every exit of the start loop (start, failure, stop, unload), clears it.
#[derive(Debug)]
pub(super) struct StandbyStallTracker {
    instance_id: String,
    model_ref: String,
    model_name: String,
    current: Option<(String, Instant)>,
    /// The coordinator named by the stall warning this tracker has raised.
    /// Changed only once the engine accepts the raise or the clear, so a
    /// change the full queue dropped is tried again on the next round.
    reported_for: Option<String>,
}

impl StandbyStallTracker {
    pub(super) fn new(instance_id: &str, model_ref: &str, model_name: &str) -> Self {
        Self {
            instance_id: instance_id.to_string(),
            model_ref: model_ref.to_string(),
            model_name: model_name.to_string(),
            current: None,
            reported_for: None,
        }
    }

    /// Handle one standby round of the start loop: raise the stall warning
    /// when this node has waited too long on `coordinator` while the split
    /// made no progress, clear it when that stops being true.
    pub(super) async fn record_round(
        &mut self,
        node: &crate::mesh::Node,
        coordinator: iroh::EndpointId,
    ) {
        let progressing = has_local_stage(node, &self.model_ref).await
            || coordinator_hosts_model(node, coordinator, &self.model_ref, &self.model_name).await;
        let coordinator = coordinator.fmt_short().to_string();
        self.apply_round(&coordinator, progressing, Instant::now());
    }

    /// Observe one round and send the warning change it calls for. A change
    /// the engine drops is rolled back, so the next round sends it again.
    fn apply_round(&mut self, coordinator: &str, progressing: bool, now: Instant) {
        let before = self.reported_for.clone();
        let accepted = match self.observe(coordinator, progressing, now) {
            StandbyStall::Raise(waited) => report_split_standby_stalled(
                &self.instance_id,
                &self.model_ref,
                coordinator,
                waited,
            ),
            StandbyStall::Clear => clear_split_standby_stalled(&self.instance_id),
            StandbyStall::Quiet => true,
        };
        if !accepted {
            self.reported_for = before;
        }
    }

    /// The start loop has no coordinator to wait on any more: the wait starts
    /// over with the next one, and a raised warning no longer holds.
    pub(super) fn lose_coordinator(&mut self) {
        self.current = None;
        let before = self.reported_for.clone();
        if self.take_reported() == StandbyStall::Clear
            && !clear_split_standby_stalled(&self.instance_id)
        {
            self.reported_for = before;
        }
    }

    /// Record one standby round for `coordinator` at `now`. `progressing`
    /// says whether this node has a stage of the model or the coordinator
    /// already serves it.
    fn observe(&mut self, coordinator: &str, progressing: bool, now: Instant) -> StandbyStall {
        if progressing {
            self.current = None;
            return self.take_reported();
        }
        let changed = !matches!(&self.current, Some((current, _)) if current == coordinator);
        if changed {
            self.current = Some((coordinator.to_string(), now));
        }
        // A warning that names another coordinator no longer holds: clear it
        // first, and the new coordinator gets its own full wait.
        if self
            .reported_for
            .as_deref()
            .is_some_and(|reported| reported != coordinator)
        {
            return self.take_reported();
        }
        let Some((_, since)) = self.current.as_ref() else {
            return StandbyStall::Quiet;
        };
        let waited = now.saturating_duration_since(*since);
        if self.reported_for.is_some() || waited < SPLIT_STANDBY_STALL_AFTER {
            return StandbyStall::Quiet;
        }
        self.reported_for = Some(coordinator.to_string());
        StandbyStall::Raise(waited)
    }

    fn take_reported(&mut self) -> StandbyStall {
        if self.reported_for.take().is_some() {
            StandbyStall::Clear
        } else {
            StandbyStall::Quiet
        }
    }
}

impl Drop for StandbyStallTracker {
    /// No later round will retry a clear dropped here, so a dropped clear is
    /// kept outside the tracker until the engine accepts it.
    fn drop(&mut self) {
        if self.reported_for.is_some() && !clear_split_standby_stalled(&self.instance_id) {
            keep_stall_clear(&self.instance_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_event_api::state_projection;
    use crate::runtime_events::engine::RuntimeEventEngine;
    use crate::runtime_events::{clear_runtime_event_engine, install_runtime_event_engine};

    const MODEL: &str = "meshllm/GLM-5.3-Flash-UD-Q4_K_XL-layers";

    fn active_warnings(engine: &RuntimeEventEngine) -> Vec<serde_json::Value> {
        engine.drain();
        let node =
            serde_json::to_value(&state_projection::build(engine).node).expect("serializable node");
        node["diagnostics"]["active_warnings"]
            .as_array()
            .cloned()
            .unwrap_or_default()
    }

    fn reasons(warnings: &[serde_json::Value]) -> Vec<String> {
        let mut reasons: Vec<String> = warnings
            .iter()
            .filter_map(|warning| warning["reason_code"].as_str().map(str::to_string))
            .collect();
        reasons.sort();
        reasons
    }

    fn installed_engine() -> std::sync::Arc<RuntimeEventEngine> {
        clear_runtime_event_engine();
        ended_failures()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let mut pending = lock_pending_stall_clears();
        pending.instances.clear();
        pending.retry_task = None;
        drop(pending);
        let engine = RuntimeEventEngine::new();
        install_runtime_event_engine(engine.clone());
        engine
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_stopped_split_start_stays_visible_until_the_model_starts() {
        let engine = installed_engine();

        report_split_start_failed(
            "runtime-1",
            MODEL,
            &[],
            "create native stage planner: stage planner cannot load explicit metadata shards",
        );
        let warnings = active_warnings(&engine);
        assert_eq!(reasons(&warnings), [SPLIT_START_FAILED_REASON]);
        let summary = warnings[0]["summary"].as_str().unwrap_or_default();
        assert!(summary.contains(MODEL), "{summary}");
        assert!(summary.contains("stage planner cannot load"), "{summary}");

        // A second failure of the same instance replaces the first one.
        report_split_start_failed("runtime-1", MODEL, &[], "a later error");
        let warnings = active_warnings(&engine);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0]["summary"]
                .as_str()
                .unwrap_or_default()
                .contains("a later error")
        );

        // A later instance of the model starts: the ended instance's failure
        // goes, and another model keeps its own warning.
        report_split_standby_stalled(
            "runtime-7",
            "other/model-layers",
            "abcdef",
            SPLIT_STANDBY_STALL_AFTER,
        );
        clear_split_start_warnings("runtime-2", MODEL);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON]
        );

        clear_runtime_event_engine();
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_local_start_clears_ended_split_failures_and_keeps_running_stalls() {
        let engine = installed_engine();

        report_split_start_failed("runtime-1", MODEL, &[], "stage planner cannot load");
        report_split_standby_stalled("runtime-2", MODEL, "abcdef", SPLIT_STANDBY_STALL_AFTER);
        report_split_start_failed("runtime-3", "other/model-layers", &[], "other error");
        clear_ended_split_start_failures(MODEL);
        let warnings = active_warnings(&engine);
        assert_eq!(
            reasons(&warnings),
            [SPLIT_STANDBY_STALLED_REASON, SPLIT_START_FAILED_REASON]
        );
        assert!(
            warnings.iter().any(|warning| warning["summary"]
                .as_str()
                .unwrap_or_default()
                .contains("other/model-layers")),
            "{warnings:?}"
        );

        clear_runtime_event_engine();
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_local_start_under_the_config_id_clears_a_failure_recorded_under_an_alias() {
        let engine = installed_engine();

        // Startup recorded the failure under the declared alias; a later
        // dynamic load runs the model under its config id.
        report_split_start_failed(
            "runtime-1",
            "chat",
            &[MODEL, "chat"],
            "stage planner cannot load",
        );
        clear_ended_split_start_failures("unrelated/model");
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_START_FAILED_REASON]
        );
        clear_ended_split_start_failures(MODEL);
        assert!(active_warnings(&engine).is_empty());

        clear_runtime_event_engine();
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_start_does_not_clear_another_running_instance_of_the_same_model() {
        let engine = installed_engine();

        // Two startup tasks for one model ref: one is stalled, the other starts.
        report_split_standby_stalled("runtime-1", MODEL, "abcdef", SPLIT_STANDBY_STALL_AFTER);
        clear_split_start_warnings("runtime-2", MODEL);
        let warnings = active_warnings(&engine);
        assert_eq!(reasons(&warnings), [SPLIT_STANDBY_STALLED_REASON]);
        let summary = warnings[0]["summary"].as_str().unwrap_or_default();
        assert!(summary.contains(MODEL), "{summary}");
        assert!(summary.contains("active warnings and log"), "{summary}");

        clear_runtime_event_engine();
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_long_alias_and_a_long_error_fit_the_summary() {
        let engine = installed_engine();
        // Multi-byte characters on both sides of the cuts.
        let alias = format!("meshllm/{}-layers", "模型".repeat(120));
        let error = "é".repeat(1_000);

        report_split_start_failed("runtime-1", &alias, &[], &error);
        report_split_standby_stalled("runtime-2", &alias, "abcdef", SPLIT_STANDBY_STALL_AFTER);
        let warnings = active_warnings(&engine);
        assert_eq!(
            reasons(&warnings),
            [SPLIT_STANDBY_STALLED_REASON, SPLIT_START_FAILED_REASON]
        );
        for warning in &warnings {
            let summary = warning["summary"].as_str().unwrap_or_default();
            assert!(!summary.is_empty(), "summary dropped: {warning}");
            assert!(summary.len() <= MAX_SUMMARY_BYTES, "{}", summary.len());
            assert!(summary.contains("meshllm/模型"), "{summary}");
        }
        let failed = bounded_failed_summary(&alias, &error);
        assert!(failed.contains("é..."), "{failed}");
        assert!(
            failed.ends_with("restart mesh-llm on this node."),
            "{failed}"
        );

        clear_runtime_event_engine();
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn leaving_the_start_loop_clears_the_stall_and_keeps_a_start_failure() {
        let engine = installed_engine();

        report_split_start_failed("runtime-1", MODEL, &[], "stage planner cannot load");
        let mut tracker = StandbyStallTracker::new("runtime-1", MODEL, "GLM");
        report_split_standby_stalled("runtime-1", MODEL, "abcdef", SPLIT_STANDBY_STALL_AFTER);
        tracker.reported_for = Some("abcdef".to_string());
        drop(tracker);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_START_FAILED_REASON]
        );

        // Losing the coordinator clears the stall too.
        let mut tracker = StandbyStallTracker::new("runtime-3", MODEL, "GLM");
        report_split_standby_stalled("runtime-3", MODEL, "abcdef", SPLIT_STANDBY_STALL_AFTER);
        tracker.reported_for = Some("abcdef".to_string());
        tracker.lose_coordinator();
        assert!(tracker.current.is_none());
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_START_FAILED_REASON]
        );

        clear_runtime_event_engine();
    }

    // Ends with a raised stall, so dropping the tracker clears `runtime-1` in
    // the shared event engine.
    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn the_stall_is_reported_once_per_coordinator() {
        let start = Instant::now();
        let mut tracker = StandbyStallTracker::new("runtime-1", MODEL, "GLM");

        assert_eq!(
            tracker.observe("coord-a", false, start),
            StandbyStall::Quiet
        );
        let just_before = start + SPLIT_STANDBY_STALL_AFTER - Duration::from_secs(1);
        assert_eq!(
            tracker.observe("coord-a", false, just_before),
            StandbyStall::Quiet
        );
        let at = start + SPLIT_STANDBY_STALL_AFTER;
        assert_eq!(
            tracker.observe("coord-a", false, at),
            StandbyStall::Raise(SPLIT_STANDBY_STALL_AFTER)
        );
        assert_eq!(
            tracker.observe("coord-a", false, at + Duration::from_secs(30)),
            StandbyStall::Quiet
        );

        // A newly elected coordinator clears the old warning and gets its own
        // full wait.
        let switched = at + Duration::from_secs(60);
        assert_eq!(
            tracker.observe("coord-b", false, switched),
            StandbyStall::Clear
        );
        assert_eq!(
            tracker.observe("coord-b", false, switched + Duration::from_secs(30)),
            StandbyStall::Quiet
        );
        assert_eq!(
            tracker.observe("coord-b", false, switched + SPLIT_STANDBY_STALL_AFTER),
            StandbyStall::Raise(SPLIT_STANDBY_STALL_AFTER)
        );
    }

    /// A full diagnostic queue drops a raise or a clear. The tracker keeps
    /// the change pending and sends it on the next round, and an ended start
    /// failure stays recorded until its clear goes through.
    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_warning_change_dropped_by_a_full_queue_is_sent_again() {
        let engine = installed_engine();
        let start = Instant::now();
        let stalled = start + SPLIT_STANDBY_STALL_AFTER;
        let mut tracker = StandbyStallTracker::new("runtime-1", MODEL, "GLM");
        tracker.apply_round("coord-a", false, start);

        engine.set_progress_diagnostic_class_bypass(true);
        tracker.apply_round("coord-a", false, stalled);
        assert!(
            tracker.reported_for.is_none(),
            "the dropped raise is pending"
        );
        engine.set_progress_diagnostic_class_bypass(false);
        tracker.apply_round("coord-a", false, stalled + Duration::from_secs(30));
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON]
        );

        let moved = stalled + Duration::from_secs(60);
        engine.set_progress_diagnostic_class_bypass(true);
        tracker.apply_round("coord-a", true, moved);
        assert_eq!(tracker.reported_for.as_deref(), Some("coord-a"));
        engine.set_progress_diagnostic_class_bypass(false);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON]
        );
        tracker.apply_round("coord-a", true, moved + Duration::from_secs(30));
        assert!(active_warnings(&engine).is_empty());

        report_split_start_failed("runtime-2", MODEL, &[], "stage planner cannot load");
        engine.set_progress_diagnostic_class_bypass(true);
        clear_ended_split_start_failures(MODEL);
        engine.set_progress_diagnostic_class_bypass(false);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_START_FAILED_REASON]
        );
        clear_ended_split_start_failures(MODEL);
        assert!(active_warnings(&engine).is_empty());

        drop(tracker);
        clear_runtime_event_engine();
    }

    /// A tracker dropped while the queue is full leaves its clear pending;
    /// it goes through once ingress recovers, with no further round.
    #[tokio::test(start_paused = true)]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn a_stall_clear_dropped_with_its_tracker_goes_through_later() {
        let engine = installed_engine();
        let start = Instant::now();
        let mut tracker = StandbyStallTracker::new("runtime-1", MODEL, "GLM");
        tracker.apply_round("coord-a", false, start);
        tracker.apply_round("coord-a", false, start + SPLIT_STANDBY_STALL_AFTER);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON]
        );

        engine.set_progress_diagnostic_class_bypass(true);
        drop(tracker);
        tokio::time::sleep(PENDING_CLEAR_RETRY * 3).await;
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON],
            "the clear stays pending while the queue is full"
        );

        engine.set_progress_diagnostic_class_bypass(false);
        tokio::time::sleep(PENDING_CLEAR_RETRY * 2).await;
        assert!(active_warnings(&engine).is_empty());
        assert!(lock_pending_stall_clears().instances.is_empty());
        clear_runtime_event_engine();
    }

    /// A tracker whose stall warning is raised for `coord-a`.
    fn stalled_tracker(instance_id: &str) -> StandbyStallTracker {
        let start = Instant::now();
        let mut tracker = StandbyStallTracker::new(instance_id, MODEL, "GLM");
        tracker.apply_round("coord-a", false, start);
        tracker.apply_round("coord-a", false, start + SPLIT_STANDBY_STALL_AFTER);
        assert_eq!(tracker.reported_for.as_deref(), Some("coord-a"));
        tracker
    }

    fn paused_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .expect("test runtime")
    }

    /// A stall clear kept where no runtime could take the retry task is not
    /// stranded: the next kept clear starts the task, which sends both.
    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_stall_clear_kept_without_a_runtime_goes_through_with_the_next_one() {
        let engine = installed_engine();
        let first = stalled_tracker("runtime-1");
        let second = stalled_tracker("runtime-2");

        engine.set_progress_diagnostic_class_bypass(true);
        drop(first);
        paused_runtime().block_on(async {
            drop(second);
            engine.set_progress_diagnostic_class_bypass(false);
            tokio::time::sleep(PENDING_CLEAR_RETRY * 3).await;
        });
        assert!(active_warnings(&engine).is_empty());
        assert!(lock_pending_stall_clears().instances.is_empty());
        clear_runtime_event_engine();
    }

    /// A runtime that shuts down drops its retry task; a clear kept later
    /// starts a new one instead of waiting on the dead task.
    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_stall_clear_outlives_a_runtime_that_dropped_its_retry_task() {
        let engine = installed_engine();
        let first = stalled_tracker("runtime-1");
        let second = stalled_tracker("runtime-2");

        engine.set_progress_diagnostic_class_bypass(true);
        let old = paused_runtime();
        old.block_on(async { drop(first) });
        drop(old);
        paused_runtime().block_on(async {
            drop(second);
            engine.set_progress_diagnostic_class_bypass(false);
            tokio::time::sleep(PENDING_CLEAR_RETRY * 3).await;
        });
        assert!(active_warnings(&engine).is_empty());
        assert!(lock_pending_stall_clears().instances.is_empty());
        clear_runtime_event_engine();
    }

    #[test]
    fn a_progressing_split_is_not_stalled() {
        let start = Instant::now();
        let mut tracker = StandbyStallTracker::new("runtime-1", MODEL, "GLM");

        // A participant with a stage, or an unassigned candidate whose
        // coordinator hosts the model, keeps getting Standby.
        for round in 0..20 {
            let now = start + Duration::from_secs(30 * round);
            assert_eq!(tracker.observe("coord-a", true, now), StandbyStall::Quiet);
        }

        // A participant that stalled clears the warning once the split moves.
        let later = start + Duration::from_secs(3_600);
        tracker.observe("coord-a", false, later);
        let stalled = later + SPLIT_STANDBY_STALL_AFTER;
        assert_eq!(
            tracker.observe("coord-a", false, stalled),
            StandbyStall::Raise(SPLIT_STANDBY_STALL_AFTER)
        );
        let moved = stalled + Duration::from_secs(30);
        assert_eq!(tracker.observe("coord-a", true, moved), StandbyStall::Clear);
        assert_eq!(
            tracker.observe("coord-a", true, moved + Duration::from_secs(30)),
            StandbyStall::Quiet
        );
    }

    #[tokio::test]
    async fn an_unassigned_candidate_sees_the_coordinator_host_the_model() {
        use crate::mesh::{Node, NodeRole};

        let coordinator = Node::new_for_tests(NodeRole::Worker).await.unwrap();
        let candidate = Node::new_for_tests(NodeRole::Worker).await.unwrap();
        coordinator
            .set_role(NodeRole::Host { http_port: 9337 })
            .await;
        coordinator.set_hosted_models(vec![MODEL.into()]).await;
        coordinator.set_serving_models(vec![MODEL.into()]).await;

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            candidate.sync_from_peer_for_tests(&coordinator).await;
            if coordinator_hosts_model(&candidate, coordinator.id(), MODEL, "GLM").await {
                break;
            }
            assert!(Instant::now() < deadline, "coordinator never seen hosting");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        // The candidate has no stage of its own, yet the split is healthy.
        assert!(!has_local_stage(&candidate, MODEL).await);
        assert!(
            !coordinator_hosts_model(&candidate, coordinator.id(), "other-layers", "Other").await
        );
        assert!(!coordinator_hosts_model(&candidate, candidate.id(), MODEL, "GLM").await);
    }
}
