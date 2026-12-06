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

/// Report a split start that stopped with an error the loop will not retry.
pub(super) fn report_split_start_failed(model_ref: &str, error: &str) {
    raise(
        SPLIT_START_FAILED_REASON,
        model_ref,
        &format!(
            "Split start for {model_ref} stopped: {error}. Participants waiting on this node \
             stay on standby until the cause is fixed and this node restarts the model."
        ),
    );
}

/// Report a participant that has waited on one coordinator for `waited`.
pub(super) fn report_split_standby_stalled(model_ref: &str, coordinator: &str, waited: Duration) {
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

fn raise(reason: &str, model_ref: &str, message: &str) {
    tracing::warn!("{message}");
    submit(
        DiagnosticEventKind::WarningRaised,
        reason,
        model_ref,
        Some(message),
    );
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

/// Tracks how long this node has stood by for one coordinator, so the stall
/// warning is raised once per coordinator and restarts when another is elected.
#[derive(Debug, Default)]
pub(super) struct StandbyStallTracker {
    current: Option<(String, std::time::Instant)>,
    reported: bool,
}

impl StandbyStallTracker {
    /// Record one standby round for `coordinator` at `now`. Returns how long
    /// this node has waited on it, the first time that wait reaches
    /// [`SPLIT_STANDBY_STALL_AFTER`].
    pub(super) fn observe(
        &mut self,
        coordinator: &str,
        now: std::time::Instant,
    ) -> Option<Duration> {
        match &self.current {
            Some((current, _)) if current == coordinator => {}
            _ => {
                self.current = Some((coordinator.to_string(), now));
                self.reported = false;
            }
        }
        let (_, since) = self.current.as_ref()?;
        let waited = now.saturating_duration_since(*since);
        if self.reported || waited < SPLIT_STANDBY_STALL_AFTER {
            return None;
        }
        self.reported = true;
        Some(waited)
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
    fn the_stall_is_reported_once_per_coordinator() {
        let start = Instant::now();
        let mut tracker = StandbyStallTracker::default();

        assert_eq!(tracker.observe("coord-a", start), None);
        let just_before = start + SPLIT_STANDBY_STALL_AFTER - Duration::from_secs(1);
        assert_eq!(tracker.observe("coord-a", just_before), None);
        let at = start + SPLIT_STANDBY_STALL_AFTER;
        assert_eq!(
            tracker.observe("coord-a", at),
            Some(SPLIT_STANDBY_STALL_AFTER)
        );
        assert_eq!(
            tracker.observe("coord-a", at + Duration::from_secs(30)),
            None
        );

        // A newly elected coordinator gets its own full wait.
        let switched = at + Duration::from_secs(60);
        assert_eq!(tracker.observe("coord-b", switched), None);
        assert_eq!(
            tracker.observe("coord-b", switched + SPLIT_STANDBY_STALL_AFTER),
            Some(SPLIT_STANDBY_STALL_AFTER)
        );
    }
}
