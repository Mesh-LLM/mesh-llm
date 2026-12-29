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
pub(super) const CALL_DEADLINE: Duration = Duration::from_secs(30);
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
pub(super) struct ApprovalRegistry(Mutex<Requirements>);

#[derive(Default)]
struct Requirements {
    operations: BTreeMap<String, BTreeSet<String>>,
    /// Approvers the config has disabled since the node started. A plugin
    /// still running is not asked: what it must approve is refused.
    disabled: BTreeSet<String>,
}

impl Requirements {
    fn approvers(&self, operation: &str) -> Vec<String> {
        self.operations
            .iter()
            .filter(|(_, operations)| operations.contains(operation))
            .map(|(plugin, _)| plugin.clone())
            .collect()
    }
}

impl ApprovalRegistry {
    /// Adds what `config` requires. A disabled or missing plugin's entry
    /// counts, so it refuses instead of going unasked. Nothing is lifted: a
    /// dropped requirement, or a re-enabled approver, takes a node restart.
    fn require(&self, config: &MeshConfig) {
        let mut required = self.0.lock().unwrap();
        for entry in &config.plugins {
            if !entry.approve_operations.is_empty() {
                required
                    .operations
                    .entry(entry.name.clone())
                    .or_default()
                    .extend(entry.approve_operations.iter().cloned());
            }
            if entry.enabled == Some(false) && required.operations.contains_key(&entry.name) {
                required.disabled.insert(entry.name.clone());
            }
        }
    }

    /// Every `(approver, operation)` pair in force.
    pub(super) fn required(&self) -> Vec<(String, String)> {
        let required = self.0.lock().unwrap();
        let pairs = required
            .operations
            .iter()
            .flat_map(|(approver, operations)| {
                let approver = approver.clone();
                operations
                    .iter()
                    .map(move |name| (approver.clone(), name.clone()))
            });
        pairs.collect()
    }

    pub(super) fn approvers(&self, operation: &str) -> Vec<String> {
        self.0.lock().unwrap().approvers(operation)
    }

    fn is_disabled(&self, approver: &str) -> bool {
        self.0.lock().unwrap().disabled.contains(approver)
    }

    /// Runs `send` only while `approver` is enabled, holding the requirements
    /// so that no disable commits meanwhile.
    fn send_to_enabled<T>(&self, approver: &str, send: impl FnOnce() -> T) -> Option<T> {
        let required = self.0.lock().unwrap();
        (!required.disabled.contains(approver)).then(send)
    }

    #[cfg(test)]
    pub(super) fn require_operation(&self, approver: &str, operation: &str) {
        let mut required = self.0.lock().unwrap();
        let operations = required.operations.entry(approver.into()).or_default();
        operations.insert(operation.into());
    }

    #[cfg(test)]
    pub(super) fn is_locked(&self) -> bool {
        self.0.try_lock().is_err()
    }

    /// Runs `send` only if the approvers of `operation` are still `approved`
    /// and all enabled, holding the requirements so none changes meanwhile.
    pub(super) fn send_if_unchanged<T>(
        &self,
        operation: &str,
        approved: &[String],
        send: impl FnOnce() -> T,
    ) -> Option<T> {
        let required = self.0.lock().unwrap();
        let unchanged = required.approvers(operation) == approved
            && !approved.iter().any(|name| required.disabled.contains(name));
        unchanged.then(send)
    }
}

/// A JSON object only: serde would also read a struct from an array. Parsed
/// from the text, so a repeated `allow` is an error rather than the last one.
fn decision_from(content: &str) -> Option<OperationApprovalDecision> {
    content.trim_start().starts_with('{').then_some(())?;
    serde_json::from_str(content).ok()
}

pub(super) fn refused(reason: &str) -> BoundOperationResponse {
    super::operation_bindings::denied(&format!("{REFUSAL_PREFIX}{reason}"))
}

impl PluginManager {
    #[cfg(test)]
    pub(crate) fn approvers_of(&self, operation: &str) -> Vec<String> {
        self.inner.operation_approvals.approvers(operation)
    }

    #[cfg(test)]
    pub(crate) fn approver_is_disabled(&self, approver: &str) -> bool {
        self.inner.operation_approvals.is_disabled(approver)
    }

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

    /// One attempt on the running process, admitted as a bound provider is:
    /// only the process the host launched, and never a replay. Returns the
    /// reply and whether it is an error.
    async fn decision_reply(
        &self,
        approver: &str,
        request: &str,
        deadline: Instant,
    ) -> Result<(String, bool), String> {
        let plugin = self.inner.plugins.get(approver).ok_or("not loaded")?;
        plugin
            .ensure_running()
            .await
            .map_err(|error| error.to_string())?;
        let generation = plugin
            .bound_generation()
            .await
            .ok_or("not an authenticated plugin process")?;
        let admission = plugin
            .admit_bound_operation(generation, OPERATION, request, deadline)
            .await
            .map_err(|response| format!("{response:?}"))?;
        if Instant::now() >= deadline {
            return Err("deadline passed before the request was sent".into());
        }
        // Admission can wait, and a disabled approver gets no payment input.
        let sent = self
            .inner
            .operation_approvals
            .send_to_enabled(approver, || admission.send())
            .ok_or("disabled while the request was queued")?;
        match sent.response(deadline).await {
            BoundOperationResponse::Responded {
                output_json,
                is_error,
                ..
            } => Ok((output_json, is_error)),
            response => Err(format!("{response:?}")),
        }
    }

    async fn ask_approver(
        &self,
        approver: &str,
        request: &str,
        deadline: Instant,
    ) -> Result<(), String> {
        if self.inner.operation_approvals.is_disabled(approver) {
            return Err(format!("{approver} is disabled"));
        }
        if let Some(plugin) = self.inner.plugins.get(approver)
            && let Some(manifest) = plugin.manifest_snapshot().await
            && !manifest.operations.iter().any(|op| op.name == OPERATION)
        {
            return Err(format!("{approver} does not serve {OPERATION}"));
        }
        let late = || format!("{approver} did not answer in time");
        let call = self.decision_reply(approver, request, deadline);
        let reply = tokio::time::timeout_at(deadline, call)
            .await
            .map_err(|_| late())?;
        // A reply that is ready wins the timeout however late the task runs.
        if Instant::now() >= deadline {
            return Err(late());
        }
        let reply = reply.map_err(|why| {
            tracing::warn!(%approver, %why, "Operation approver unavailable");
            format!("{approver} is unavailable")
        })?;
        if reply.1 {
            return Err(format!("{approver} failed to decide"));
        }
        let decision = decision_from(&reply.0)
            .ok_or_else(|| format!("{approver} sent an unreadable decision"))?;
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
