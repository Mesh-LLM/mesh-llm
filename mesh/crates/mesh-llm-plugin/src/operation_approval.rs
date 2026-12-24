//! Operator-required approval of bound operations.
//!
//! An operator names, in the approving plugin's config entry, the bound
//! operations it must allow (`approve_operations`). Before the host dispatches
//! one of them it calls that plugin's [`OPERATION`] and dispatches only on
//! `allow`. A plugin that does not answer refuses. The host knows nothing
//! about what an operation does: the approver reads the operation's own input.
use crate::operation_binding::BoundOperationRequest;
use serde::{Deserialize, Serialize};

/// Listed in `InitializeRequest.host_capabilities` by hosts that accept
/// [`METHOD`] and require approvals.
pub const CAPABILITY: &str = "operation_approval.v1";
/// A [`crate::operation_binding::METHOD`] call that also names the request the
/// operation is for. Only a host listing [`CAPABILITY`] accepts it.
pub const METHOD: &str = "plugin/bound_operation_v2";
/// The operation an approving plugin declares and answers.
pub const OPERATION: &str = "approve_operation";
/// Starts the `NotDispatched` reason of every refusal.
pub const REFUSAL_PREFIX: &str = "approval refused: ";

/// The parameters of [`METHOD`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundOperationRequestV2 {
    pub request: BoundOperationRequest,
    /// The caller's own id for the request this operation belongs to, the same
    /// for every operation of one request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// The OpenAI exchange id, when the caller knows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_id: Option<String>,
}

/// The input of [`OPERATION`]. The ids are what the calling plugin says; the
/// rest is what the host is about to dispatch.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OperationApprovalRequest {
    /// The plugin asking for the operation.
    pub caller: String,
    pub operation: String,
    /// The operation's input, exactly as the provider would receive it.
    pub input_json: String,
    pub request_id: Option<String>,
    pub exchange_id: Option<String>,
}

/// The reply to [`OPERATION`]. Anything that does not parse as this, or an
/// operation error, is a refusal.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OperationApprovalDecision {
    pub allow: bool,
    /// Why the operation was refused, passed on to the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_v2_request_wraps_the_unchanged_request_and_omits_absent_ids() {
        let request = BoundOperationRequestV2 {
            request: BoundOperationRequest {
                binding: "wallet".into(),
                handle: Some("h".into()),
                operation: "wallet_pay".into(),
                input_json: "{}".into(),
            },
            request_id: Some("r1".into()),
            exchange_id: None,
        };
        let value = serde_json::to_value(&request).unwrap();
        assert_eq!(
            value,
            json!({
                "request": {
                    "binding": "wallet", "handle": "h",
                    "operation": "wallet_pay", "input_json": "{}",
                },
                "request_id": "r1",
            })
        );
        // The old method's parser keeps refusing the new shape and the other
        // way round, so neither can be read as the other.
        assert!(serde_json::from_value::<BoundOperationRequest>(value.clone()).is_err());
        assert!(
            serde_json::from_value::<BoundOperationRequestV2>(
                serde_json::to_value(&request.request).unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn a_decision_without_allow_does_not_parse() {
        assert!(serde_json::from_str::<OperationApprovalDecision>("{}").is_err());
        let allowed: OperationApprovalDecision = serde_json::from_str(r#"{"allow":true}"#).unwrap();
        assert!(allowed.allow);
    }
}
