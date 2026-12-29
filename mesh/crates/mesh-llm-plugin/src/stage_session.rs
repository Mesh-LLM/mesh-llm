//! Host-private authorization and accounting for one stage of a split inference.
//! Declare [`stage_session`] in the manifest and register a handler with
//! [`crate::SimplePlugin::with_stage_session`]. Only the operator-selected
//! plugin receives events. Pricing, reservation and settlement belong to it.

use serde::{Deserialize, Serialize};

pub const CAPABILITY: &str = "stage_session.v1";

pub fn stage_session() -> crate::ManifestEntry {
    crate::capability(CAPABILITY)
}

/// Which side of the agreement this host represents.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StageRole {
    Buyer,
    Worker,
}

/// Immutable identity of a stage. Use the whole binding as the reservation key.
#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StageSession {
    pub role: StageRole,
    pub buyer_id: String,
    pub worker_id: String,
    pub attempt_id: String,
    pub topology_id: String,
    pub run_id: String,
    pub model_revision: String,
    pub stage_id: String,
    pub layer_start: u32,
    pub layer_end: u32,
}

/// Completed work on this worker, excluding queued or failed work.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StageUsage {
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub verify_tokens: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StageOutcome {
    Completed,
    Cancelled,
    Failed,
    Expired,
    /// A buyer lost contact before receiving the worker's final counters.
    Unknown,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "phase", rename_all = "snake_case", deny_unknown_fields)]
pub enum StageSessionEvent {
    /// The first call admits a session, later calls extend the same reservation.
    /// Replaying an absolute ceiling must never reserve additional work.
    Authorize {
        session: StageSession,
        work_limit: u64,
    },
    /// Record the final outcome idempotently. Missing usage means the worker's
    /// counters are unconfirmed and requires reconciliation by the plugin.
    Finish {
        session: StageSession,
        usage: Option<StageUsage>,
        outcome: StageOutcome,
    },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "decision", rename_all = "snake_case", deny_unknown_fields)]
pub enum StageSessionDecision {
    /// Approve exactly the requested absolute ceiling.
    Allow {
        work_limit: u64,
    },
    Deny,
    /// Acknowledge the final report.
    Recorded,
}

pub type StageSessionFuture<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = crate::PluginResult<StageSessionDecision>> + Send + 'a>,
>;
pub(crate) type StageSessionHandler = std::sync::Arc<
    dyn for<'a, 'ctx> Fn(
            StageSessionEvent,
            &'a mut crate::PluginContext<'ctx>,
        ) -> StageSessionFuture<'a>
        + Send
        + Sync,
>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_capabilities::unsupported_requirement;

    #[test]
    fn stage_sessions_have_a_distinct_wire_id_from_model_sources() {
        assert_eq!(crate::proto::ServiceKind::ModelSource as i32, 8);
        assert_eq!(crate::proto::ServiceKind::StageSession as i32, 9);
    }

    #[test]
    fn requires_host_support_and_declares_no_operations() {
        let manifest = crate::plugin_manifest![stage_session()];
        assert_eq!(manifest.capabilities, [CAPABILITY]);
        assert!(manifest.operations.is_empty());
        assert!(unsupported_requirement(Some(&manifest), |_| false).is_some());
        assert!(unsupported_requirement(Some(&manifest), |name| name == CAPABILITY).is_none());
    }

    #[test]
    fn approval_requires_an_explicit_absolute_limit() {
        for invalid in [
            r#"{}"#,
            r#"{"decision":"allow"}"#,
            r#"{"decision":"allow","work_limit":-1}"#,
            r#"{"decision":"allow","work_limit":1,"extra":2}"#,
        ] {
            assert!(serde_json::from_str::<StageSessionDecision>(invalid).is_err());
        }
        let decision = StageSessionDecision::Allow {
            work_limit: u64::MAX,
        };
        assert_eq!(
            serde_json::from_str::<StageSessionDecision>(
                &serde_json::to_string(&decision).unwrap()
            )
            .unwrap(),
            decision
        );
    }
}
