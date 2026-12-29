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

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use mesh_llm_runtime_event_contracts::{DiagnosticEventKind, ReasonCode, UnknownReasonCode};

use super::local_split::{MIN_STAGE_SOURCE_LOAD_TIMEOUT, STAGE_SOURCE_LOAD_ALLOWANCE};
use super::tracing_writer::submit_warning;
use crate::inference::skippy::StageRuntimeState;

/// The split start stopped on this node with an error it will not retry.
const SPLIT_START_FAILED_REASON: &str = "split_start_failed";

/// The split this node waits on made no progress for [`SPLIT_STANDBY_STALL_AFTER`].
const SPLIT_STANDBY_STALLED_REASON: &str = "split_standby_stalled";

/// How long a participant waits on one coordinator without progress before it
/// reports the split as stalled: 40 minutes. A participant shows no stage until
/// its own load is accepted and its package is fetched, and the coordinator
/// loads stages one at a time, so a shorter wait fires on large splits that are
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
        "Split for {model_ref} made no progress on this node for {} min and coordinator \
         {coordinator} is not serving it. Check that node's active warnings and log.",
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

/// How often a stall clear dropped with its tracker is sent again.
const DROPPED_CLEAR_RETRY: Duration = Duration::from_secs(1);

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

/// Report a participant whose split made no progress for `waited`.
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

/// What a participant waits on: the elected coordinator, and the stages of the
/// model this node holds, by run and stage id. The wait starts over when either
/// changes. A stage that stays the same is not a sign of progress, since a
/// `Ready` from a previous coordinator outlives the split it was part of.
#[derive(Debug, PartialEq, Eq)]
struct StandbyWait {
    coordinator: String,
    stages: HashMap<(String, String), StageRuntimeState>,
}

/// The stages of `model_ref` on this node. They reach a participant through
/// stage control, so its start loop never sees them.
async fn local_stages(
    node: &crate::mesh::Node,
    model_ref: &str,
) -> HashMap<(String, String), StageRuntimeState> {
    let local = node.id();
    node.stage_runtime_statuses()
        .await
        .into_iter()
        .filter(|status| status.node_id == Some(local) && status.model_id == model_ref)
        .map(|status| ((status.run_id, status.stage_id), status.state))
        .collect()
}

/// Whether the elected coordinator already serves the model. Only the
/// coordinator ever leaves the start loop with `Started`: every other candidate,
/// with a stage or without one, keeps standing by while the split is healthy.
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

/// Tracks how long the split of one runtime instance has made no progress, so
/// the stall warning is raised once and cleared when it stops being true.
/// Dropping the tracker, which happens on every exit of the start loop (start,
/// failure, stop, unload), clears it.
#[derive(Debug)]
pub(super) struct StandbyStallTracker {
    instance_id: String,
    model_ref: String,
    model_name: String,
    /// What this node waits on, and since when.
    current: Option<(StandbyWait, Instant)>,
    /// Whether the stall warning is raised. Changed only once the engine
    /// accepts the raise or the clear, so a change the full queue dropped is
    /// tried again on the next round.
    raised: bool,
}

impl StandbyStallTracker {
    pub(super) fn new(instance_id: &str, model_ref: &str, model_name: &str) -> Self {
        Self {
            instance_id: instance_id.to_string(),
            model_ref: model_ref.to_string(),
            model_name: model_name.to_string(),
            current: None,
            raised: false,
        }
    }

    /// Handle one standby round of the start loop.
    pub(super) async fn record_round(
        &mut self,
        node: &crate::mesh::Node,
        coordinator: iroh::EndpointId,
    ) {
        let wait = self.wait_on(node, coordinator).await;
        self.apply_round(wait, Instant::now());
    }

    /// The start loop has no coordinator to wait on any more.
    pub(super) fn lose_coordinator(&mut self) {
        self.apply_round(None, Instant::now());
    }

    /// What this node waits on, or `None` once `coordinator` serves the model.
    async fn wait_on(
        &self,
        node: &crate::mesh::Node,
        coordinator: iroh::EndpointId,
    ) -> Option<StandbyWait> {
        if coordinator_hosts_model(node, coordinator, &self.model_ref, &self.model_name).await {
            return None;
        }
        Some(StandbyWait {
            coordinator: coordinator.fmt_short().to_string(),
            stages: local_stages(node, &self.model_ref).await,
        })
    }

    /// Record one round at `now`, and raise or clear the warning to match.
    fn apply_round(&mut self, wait: Option<StandbyWait>, now: Instant) {
        if self.current.as_ref().map(|(current, _)| current) != wait.as_ref() {
            self.current = wait.map(|wait| (wait, now));
        }
        let stalled = self.current.as_ref().and_then(|(wait, since)| {
            let waited = now.saturating_duration_since(*since);
            (waited >= SPLIT_STANDBY_STALL_AFTER).then_some((&wait.coordinator, waited))
        });
        match stalled {
            Some((coordinator, waited)) if !self.raised => {
                self.raised = report_split_standby_stalled(
                    &self.instance_id,
                    &self.model_ref,
                    coordinator,
                    waited,
                );
            }
            None if self.raised => self.raised = !clear_split_standby_stalled(&self.instance_id),
            _ => {}
        }
    }
}

impl Drop for StandbyStallTracker {
    /// No later round retries a clear the full queue drops here, so a task
    /// sends it again until the engine accepts it. The task ends with the
    /// runtime, and so do the engine and its warnings.
    fn drop(&mut self) {
        if !self.raised || clear_split_standby_stalled(&self.instance_id) {
            return;
        }
        let instance_id = std::mem::take(&mut self.instance_id);
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                loop {
                    tokio::time::sleep(DROPPED_CLEAR_RETRY).await;
                    if clear_split_standby_stalled(&instance_id) {
                        break;
                    }
                }
            });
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
        let engine = RuntimeEventEngine::new();
        install_runtime_event_engine(engine.clone());
        engine
    }

    /// A round waiting on `coordinator` with no stage on this node.
    fn waiting_on(coordinator: &str) -> Option<StandbyWait> {
        Some(StandbyWait {
            coordinator: coordinator.to_string(),
            stages: HashMap::new(),
        })
    }

    /// A tracker of `instance_id` with its stall warning raised.
    fn stalled_tracker(instance_id: &str) -> StandbyStallTracker {
        let start = Instant::now();
        let mut tracker = StandbyStallTracker::new(instance_id, MODEL, "GLM");
        tracker.apply_round(waiting_on("coord-a"), start);
        tracker.apply_round(waiting_on("coord-a"), start + SPLIT_STANDBY_STALL_AFTER);
        assert!(tracker.raised);
        tracker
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
        drop(stalled_tracker("runtime-1"));
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_START_FAILED_REASON]
        );

        // Losing the coordinator clears the stall too.
        stalled_tracker("runtime-3").lose_coordinator();
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_START_FAILED_REASON]
        );

        clear_runtime_event_engine();
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn the_stall_is_reported_once_the_wait_on_one_coordinator_is_over() {
        let engine = installed_engine();
        let second = Duration::from_secs(1);
        let start = Instant::now();
        let stalled = start + SPLIT_STANDBY_STALL_AFTER;
        let mut tracker = StandbyStallTracker::new("runtime-1", MODEL, "GLM");
        tracker.apply_round(waiting_on("coord-a"), start);
        tracker.apply_round(waiting_on("coord-a"), stalled - second);
        assert!(active_warnings(&engine).is_empty());
        tracker.apply_round(waiting_on("coord-a"), stalled);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON]
        );

        // A newly elected coordinator clears the old warning and gets its own
        // full wait.
        tracker.apply_round(waiting_on("coord-b"), stalled + second);
        tracker.apply_round(waiting_on("coord-b"), stalled + SPLIT_STANDBY_STALL_AFTER);
        assert!(active_warnings(&engine).is_empty());
        let stalled = stalled + second + SPLIT_STANDBY_STALL_AFTER;
        tracker.apply_round(waiting_on("coord-b"), stalled);
        let warnings = active_warnings(&engine);
        assert_eq!(reasons(&warnings), [SPLIT_STANDBY_STALLED_REASON]);
        let summary = warnings[0]["summary"].as_str().unwrap_or_default();
        assert!(summary.contains("coord-b"), "{summary}");

        // The coordinator serves the model.
        tracker.apply_round(None, stalled + second);
        assert!(active_warnings(&engine).is_empty());
        clear_runtime_event_engine();
    }

    /// The previous coordinator went away and this node still holds its
    /// `Ready` stage. The replacement fails before it claims, so nothing here
    /// changes any more: that must read as a stall, while a stage loaded for
    /// a new run is progress.
    #[tokio::test]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn a_stage_of_the_previous_coordinator_does_not_hide_a_stall() {
        use super::super::local_split::test_support::{
            stage_load_request, test_stage_status_from_load,
        };
        use crate::mesh::{Node, NodeRole};
        use skippy_protocol::LoadMode;

        let engine = installed_engine();
        let worker = Node::new_for_tests(NodeRole::Worker).await.unwrap();
        let replacement = iroh::SecretKey::from_bytes(&[0x42; 32]).public();
        let stage = |run_id: &str, state| {
            let mut load = stage_load_request(LoadMode::RuntimeSlice);
            load.model_id = MODEL.to_string();
            load.run_id = run_id.to_string();
            let status = test_stage_status_from_load(&load, state);
            worker.record_stage_status(Some(worker.id()), status)
        };
        stage("run-a", StageRuntimeState::Ready).await;

        let start = Instant::now();
        let stalled = start + SPLIT_STANDBY_STALL_AFTER;
        let mut tracker = StandbyStallTracker::new("runtime-1", MODEL, "GLM");
        for now in [start, stalled] {
            let wait = tracker.wait_on(&worker, replacement).await;
            tracker.apply_round(wait, now);
        }
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON]
        );

        for state in [StageRuntimeState::Starting, StageRuntimeState::Ready] {
            stage("run-b", state).await;
            let wait = tracker.wait_on(&worker, replacement).await;
            tracker.apply_round(wait, stalled + SPLIT_STANDBY_STALL_AFTER);
            assert!(active_warnings(&engine).is_empty(), "{state:?}");
        }
        clear_runtime_event_engine();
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
        tracker.apply_round(waiting_on("coord-a"), start);

        engine.set_progress_diagnostic_class_bypass(true);
        tracker.apply_round(waiting_on("coord-a"), stalled);
        assert!(!tracker.raised, "the dropped raise is pending");
        engine.set_progress_diagnostic_class_bypass(false);
        tracker.apply_round(waiting_on("coord-a"), stalled);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON]
        );

        engine.set_progress_diagnostic_class_bypass(true);
        tracker.apply_round(None, stalled);
        assert!(tracker.raised, "the dropped clear is pending");
        engine.set_progress_diagnostic_class_bypass(false);
        tracker.apply_round(None, stalled);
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

        clear_runtime_event_engine();
    }

    /// A tracker dropped while the queue is full sends its clear again until it
    /// goes through, with no further round.
    #[tokio::test(start_paused = true)]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn a_stall_clear_dropped_with_its_tracker_goes_through_later() {
        let engine = installed_engine();
        let tracker = stalled_tracker("runtime-1");

        engine.set_progress_diagnostic_class_bypass(true);
        drop(tracker);
        tokio::time::sleep(DROPPED_CLEAR_RETRY * 3).await;
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON],
            "the clear stays pending while the queue is full"
        );

        engine.set_progress_diagnostic_class_bypass(false);
        tokio::time::sleep(DROPPED_CLEAR_RETRY * 2).await;
        assert!(active_warnings(&engine).is_empty());
        clear_runtime_event_engine();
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
        let tracker = StandbyStallTracker::new("runtime-1", MODEL, "GLM");
        assert_eq!(tracker.wait_on(&candidate, coordinator.id()).await, None);
        assert!(
            !coordinator_hosts_model(&candidate, coordinator.id(), "other-layers", "Other").await
        );
        assert!(!coordinator_hosts_model(&candidate, candidate.id(), MODEL, "GLM").await);
    }
}
