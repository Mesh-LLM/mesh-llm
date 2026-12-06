//! Active warnings for a split start that cannot make progress.
//!
//! A split start fails on one node, the elected coordinator, and every other
//! participant only learns that the coordinator has not assigned stages yet.
//! Without these warnings the coordinator logs its failure once and the
//! participants log `standing by for stage assignment` forever, while
//! `/api/status` on every node reads as an idle split that is still forming.
//!
//! Both warnings are keyed by model ref, so a later failure for the same model
//! replaces the earlier text and a successful start clears both.

use std::time::Duration;

use mesh_llm_runtime_event_contracts::{
    BoundedNumericSummaries, DiagnosticEventKind, DiagnosticFact, FactData, HumanSummary,
    NumericSummary, NumericSummaryKey, NumericValue, OperationId, OperationScope, ReasonCode,
    RuntimeEventIngress, RuntimeFact, UnknownReasonCode,
};

use crate::runtime::tracing_writer::stable_message_id;
use crate::runtime_events::reducer::WARNING_CORRELATION_KEY;

/// The split start stopped on this node with an error it will not retry.
const SPLIT_START_FAILED_REASON: &str = "split_start_failed";

/// This node has waited on the same coordinator past [`SPLIT_STANDBY_STALL_AFTER`].
const SPLIT_STANDBY_STALLED_REASON: &str = "split_standby_stalled";

/// How long a participant waits on one coordinator before it reports the
/// split as stalled. A healthy coordinator assigns stages well within this,
/// even when it downloads layer packages first.
pub(super) const SPLIT_STANDBY_STALL_AFTER: Duration = Duration::from_secs(5 * 60);

/// `HumanSummary` refuses longer text, which would drop the explanation.
const MAX_SUMMARY_BYTES: usize = 512;

/// Room left for the start error once the fixed wording and the model ref of
/// [`report_split_start_failed`] are in the summary.
fn failed_summary_error_budget(model_ref: &str) -> usize {
    MAX_SUMMARY_BYTES.saturating_sub(failed_summary(model_ref, "").len())
}

fn failed_summary(model_ref: &str, error: &str) -> String {
    format!(
        "Split start for {model_ref} stopped: {error}. Participants waiting on this node \
         stay on standby until the cause is fixed and this node restarts the model."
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

/// Report a split start that stopped with an error the loop will not retry.
pub(super) fn report_split_start_failed(model_ref: &str, error: &str) {
    tracing::warn!("{}", failed_summary(model_ref, error));
    let error = shorten(error, failed_summary_error_budget(model_ref));
    submit(
        DiagnosticEventKind::WarningRaised,
        SPLIT_START_FAILED_REASON,
        model_ref,
        Some(&failed_summary(model_ref, &error)),
    );
}

/// Report a participant that has waited on one coordinator for `waited`.
fn report_split_standby_stalled(model_ref: &str, coordinator: &str, waited: Duration) {
    raise(
        SPLIT_STANDBY_STALLED_REASON,
        model_ref,
        &format!(
            "Split for {model_ref} has waited {} min on coordinator {coordinator} with no \
             stage assignment. The reason is on that node: its log and its /api/status \
             active warnings.",
            waited.as_secs() / 60
        ),
    );
}

/// Clear both split warnings for `model_ref` once its split has started.
pub(super) fn clear_split_start_warnings(model_ref: &str) {
    for reason in [SPLIT_START_FAILED_REASON, SPLIT_STANDBY_STALLED_REASON] {
        submit(DiagnosticEventKind::WarningCleared, reason, model_ref, None);
    }
}

/// Clear only the stall warning, keeping a `split_start_failed` raised by
/// this node for the same model.
fn clear_split_standby_stalled(model_ref: &str) {
    submit(
        DiagnosticEventKind::WarningCleared,
        SPLIT_STANDBY_STALLED_REASON,
        model_ref,
        None,
    );
}

fn raise(reason: &str, model_ref: &str, message: &str) {
    tracing::warn!("{message}");
    let summary = shorten(message, MAX_SUMMARY_BYTES);
    submit(
        DiagnosticEventKind::WarningRaised,
        reason,
        model_ref,
        Some(&summary),
    );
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

fn submit(kind: DiagnosticEventKind, reason: &str, model_ref: &str, message: Option<&str>) {
    let Some(engine) = crate::runtime_events::runtime_event_engine() else {
        return;
    };
    let fact = RuntimeFact::Diagnostic(DiagnosticFact::with_data(
        kind,
        FactData {
            reason: UnknownReasonCode::new(reason).ok().map(ReasonCode::Unknown),
            summary: message.and_then(|message| HumanSummary::new(message).ok()),
            // The key is the model ref, not the message, so a cleared or
            // repeated warning finds the one already raised for this model.
            numeric_summaries: NumericSummaryKey::new(WARNING_CORRELATION_KEY)
                .ok()
                .map(|key| {
                    NumericSummary::new(key, NumericValue::Unsigned(stable_message_id(model_ref)))
                })
                .and_then(|summary| BoundedNumericSummaries::new(vec![summary]).ok())
                .unwrap_or_default(),
            ..FactData::default()
        },
    ));
    let _ = engine
        .unreserved_ingress(OperationScope::root_only(OperationId::new()))
        .try_submit(fact);
}

/// What the start loop should do with the stall warning after one standby round.
#[derive(Debug, PartialEq, Eq)]
enum StandbyStall {
    /// Nothing to report or clear.
    Quiet,
    /// The wait on this coordinator just reached [`SPLIT_STANDBY_STALL_AFTER`].
    Raise(Duration),
    /// A raised warning no longer holds: this node got a stage, or another
    /// coordinator was elected and gets its own full wait.
    Clear,
}

/// Tracks how long this node has stood by for one coordinator with no stage
/// of its own, so the stall warning is raised once and cleared when it stops
/// being true.
#[derive(Debug, Default)]
pub(super) struct StandbyStallTracker {
    current: Option<(String, std::time::Instant)>,
    reported: bool,
}

impl StandbyStallTracker {
    /// Handle one standby round of the start loop for `model_ref`: raise the
    /// stall warning when this node has waited too long with no stage, clear
    /// it when that stops being true.
    pub(super) async fn record_round(
        &mut self,
        node: &crate::mesh::Node,
        model_ref: &str,
        coordinator: &str,
    ) {
        let has_stage = has_local_stage(node, model_ref).await;
        match self.observe(coordinator, has_stage, std::time::Instant::now()) {
            StandbyStall::Raise(waited) => {
                report_split_standby_stalled(model_ref, coordinator, waited);
            }
            StandbyStall::Clear => clear_split_standby_stalled(model_ref),
            StandbyStall::Quiet => {}
        }
    }

    /// Record one standby round for `coordinator` at `now`. `has_local_stage`
    /// says whether this node already runs or loads a stage of the model.
    fn observe(
        &mut self,
        coordinator: &str,
        has_local_stage: bool,
        now: std::time::Instant,
    ) -> StandbyStall {
        if has_local_stage {
            self.current = None;
            return self.take_reported();
        }
        let changed = !matches!(&self.current, Some((current, _)) if current == coordinator);
        if changed {
            let cleared = self.take_reported();
            self.current = Some((coordinator.to_string(), now));
            if cleared == StandbyStall::Clear {
                return cleared;
            }
        }
        let Some((_, since)) = self.current.as_ref() else {
            return StandbyStall::Quiet;
        };
        let waited = now.saturating_duration_since(*since);
        if self.reported || waited < SPLIT_STANDBY_STALL_AFTER {
            return StandbyStall::Quiet;
        }
        self.reported = true;
        StandbyStall::Raise(waited)
    }

    fn take_reported(&mut self) -> StandbyStall {
        if std::mem::take(&mut self.reported) {
            StandbyStall::Clear
        } else {
            StandbyStall::Quiet
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_event_api::state_projection;
    use crate::runtime_events::engine::RuntimeEventEngine;
    use crate::runtime_events::{clear_runtime_event_engine, install_runtime_event_engine};
    use std::time::Instant;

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
        warnings
            .iter()
            .filter_map(|warning| warning["reason_code"].as_str().map(str::to_string))
            .collect()
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_stopped_split_start_stays_visible_until_the_split_starts() {
        clear_runtime_event_engine();
        let engine = RuntimeEventEngine::new();
        install_runtime_event_engine(engine.clone());
        let model = "meshllm/GLM-5.3-Flash-UD-Q4_K_XL-layers";

        report_split_start_failed(
            model,
            "create native stage planner: stage planner cannot load explicit metadata shards",
        );
        let warnings = active_warnings(&engine);
        assert_eq!(reasons(&warnings), [SPLIT_START_FAILED_REASON]);
        let summary = warnings[0]["summary"].as_str().unwrap_or_default();
        assert!(summary.contains(model), "{summary}");
        assert!(summary.contains("stage planner cannot load"), "{summary}");

        // A second failure for the same model replaces the first one.
        report_split_start_failed(model, "a later error");
        let warnings = active_warnings(&engine);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0]["summary"]
                .as_str()
                .unwrap_or_default()
                .contains("a later error")
        );

        // Another model keeps its own warning when this one clears.
        report_split_standby_stalled("other/model-layers", "abcdef", SPLIT_STANDBY_STALL_AFTER);
        clear_split_start_warnings(model);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_STANDBY_STALLED_REASON]
        );

        clear_runtime_event_engine();
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn a_long_start_error_keeps_its_summary() {
        clear_runtime_event_engine();
        let engine = RuntimeEventEngine::new();
        install_runtime_event_engine(engine.clone());
        let model = "meshllm/GLM-5.3-Flash-UD-Q4_K_XL-layers";
        let error = "é".repeat(1_000);

        report_split_start_failed(model, &error);
        let warnings = active_warnings(&engine);
        assert_eq!(reasons(&warnings), [SPLIT_START_FAILED_REASON]);
        let summary = warnings[0]["summary"].as_str().unwrap_or_default();
        assert!(summary.len() <= MAX_SUMMARY_BYTES, "{}", summary.len());
        assert!(summary.contains(model), "{summary}");
        assert!(summary.contains("é..."), "{summary}");
        assert!(summary.ends_with("restarts the model."), "{summary}");

        clear_runtime_event_engine();
    }

    #[test]
    #[serial_test::serial(runtime_event_engine_state)]
    fn clearing_the_stall_keeps_a_start_failure() {
        clear_runtime_event_engine();
        let engine = RuntimeEventEngine::new();
        install_runtime_event_engine(engine.clone());
        let model = "meshllm/GLM-5.3-Flash-UD-Q4_K_XL-layers";

        report_split_start_failed(model, "stage planner cannot load");
        report_split_standby_stalled(model, "abcdef", SPLIT_STANDBY_STALL_AFTER);
        clear_split_standby_stalled(model);
        assert_eq!(
            reasons(&active_warnings(&engine)),
            [SPLIT_START_FAILED_REASON]
        );

        clear_runtime_event_engine();
    }

    #[test]
    fn the_stall_is_reported_once_per_coordinator() {
        let start = Instant::now();
        let mut tracker = StandbyStallTracker::default();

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

    #[test]
    fn a_participant_with_a_stage_is_not_stalled() {
        let start = Instant::now();
        let mut tracker = StandbyStallTracker::default();

        // A healthy participant keeps getting Standby with its stage loaded.
        for round in 0..20 {
            let now = start + Duration::from_secs(30 * round);
            assert_eq!(tracker.observe("coord-a", true, now), StandbyStall::Quiet);
        }

        // A participant that stalled clears the warning once its stage loads.
        let later = start + Duration::from_secs(3_600);
        tracker.observe("coord-a", false, later);
        let stalled = later + SPLIT_STANDBY_STALL_AFTER;
        assert_eq!(
            tracker.observe("coord-a", false, stalled),
            StandbyStall::Raise(SPLIT_STANDBY_STALL_AFTER)
        );
        let loaded = stalled + Duration::from_secs(30);
        assert_eq!(
            tracker.observe("coord-a", true, loaded),
            StandbyStall::Clear
        );
        assert_eq!(
            tracker.observe("coord-a", true, loaded + Duration::from_secs(30)),
            StandbyStall::Quiet
        );
    }
}
