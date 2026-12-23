//! Asks the plugins an operator named before a bound operation is dispatched.
use super::PluginManager;
use mesh_llm_config::MeshConfig;
use mesh_llm_plugin::operation_approval::{
    OPERATION, OperationApprovalDecision, OperationApprovalRequest, REFUSAL_PREFIX,
};
use mesh_llm_plugin::operation_binding::BoundOperationResponse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;

/// One bound call, approvals and provider together. Inside the transport's
/// wait for the reply, so a caller never gives up on a call still being sent.
const CALL_DEADLINE: Duration = Duration::from_secs(30);
/// The approvers' share of [`CALL_DEADLINE`].
const APPROVAL_DEADLINE: Duration = Duration::from_secs(10);
/// How much of an approver's reason is passed on.
const REASON_CHARS: usize = 512;

/// What a bound call carries besides its request.
#[derive(Clone, Debug)]
pub struct BoundCallContext {
    pub(crate) request_id: Option<String>,
    pub(crate) exchange_id: Option<String>,
    pub(crate) deadline: Instant,
}

impl BoundCallContext {
    pub(crate) fn starting_now() -> Self {
        Self {
            request_id: None,
            exchange_id: None,
            deadline: Instant::now() + CALL_DEADLINE,
        }
    }

    pub(super) fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }
}

/// Which operations each plugin must approve.
#[derive(Default)]
pub(super) struct ApprovalRegistry(Mutex<BTreeMap<String, BTreeSet<String>>>);

impl ApprovalRegistry {
    /// Adds what `config` requires. A disabled or missing plugin's entry
    /// counts, so it refuses instead of going unasked. Nothing is removed: a
    /// dropped requirement ends when the node restarts.
    fn require(&self, config: &MeshConfig) {
        let mut required = self.0.lock().unwrap();
        for entry in &config.plugins {
            if !entry.approve_operations.is_empty() {
                required
                    .entry(entry.name.clone())
                    .or_default()
                    .extend(entry.approve_operations.iter().cloned());
            }
        }
    }

    pub(super) fn approvers(&self, operation: &str) -> Vec<String> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, operations)| operations.contains(operation))
            .map(|(plugin, _)| plugin.clone())
            .collect()
    }
}

pub(super) fn refused(reason: &str) -> BoundOperationResponse {
    BoundOperationResponse::NotDispatched {
        reason: format!("{REFUSAL_PREFIX}{reason}"),
    }
}

impl PluginManager {
    pub(crate) fn require_operation_approvals(&self, config: &MeshConfig) {
        self.inner.operation_approvals.require(config);
    }

    /// The approvers that all allowed `operation`, or why it was refused.
    pub(super) async fn approve_bound_operation(
        &self,
        caller: &str,
        operation: &str,
        input_json: &str,
        context: &BoundCallContext,
    ) -> Result<Vec<String>, String> {
        let approvers = self.inner.operation_approvals.approvers(operation);
        if approvers.is_empty() {
            return Ok(approvers);
        }
        let request = serde_json::to_string(&OperationApprovalRequest {
            caller: caller.into(),
            operation: operation.into(),
            input_json: input_json.into(),
            request_id: context.request_id.clone(),
            exchange_id: context.exchange_id.clone(),
        })
        .map_err(|error| format!("approval request not encoded: {error}"))?;
        let deadline = context.deadline.min(Instant::now() + APPROVAL_DEADLINE);
        for approver in &approvers {
            self.ask_approver(approver, &request, deadline).await?;
        }
        Ok(approvers)
    }

    async fn ask_approver(
        &self,
        approver: &str,
        request: &str,
        deadline: Instant,
    ) -> Result<(), String> {
        let reply = tokio::time::timeout_at(deadline, self.call_tool(approver, OPERATION, request))
            .await
            .map_err(|_| format!("{approver} did not answer in time"))?
            .map_err(|error| {
                tracing::warn!(%approver, %error, "Operation approver unavailable");
                format!("{approver} is unavailable")
            })?;
        if reply.is_error {
            return Err(format!("{approver} failed to decide"));
        }
        let decision: OperationApprovalDecision = serde_json::from_str(&reply.content_json)
            .map_err(|_| format!("{approver} sent an unreadable decision"))?;
        if decision.allow {
            return Ok(());
        }
        let reason: String = decision
            .reason
            .unwrap_or_else(|| "no reason given".into())
            .chars()
            .take(REASON_CHARS)
            .collect();
        Err(format!("{approver}: {reason}"))
    }
}
