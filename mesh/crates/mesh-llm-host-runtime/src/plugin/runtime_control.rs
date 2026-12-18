//! `runtime_control.v1`: privileged host operations a plugin may request.
//!
//! Remote administration belongs to the Operator plugin. What stays in Mesh
//! are the mechanisms it cannot own without reaching into host state: the
//! config snapshot and its revision-checked apply, the local model inventory,
//! desired-state model intents, and the disk prompt cache. Each operation
//! answers with the HTTP-equivalent status and JSON body the retired
//! `/api/runtime/*` routes used, so the plugin owns its protocol while the
//! host keeps the invariants (validation, revision CAS, credential redaction,
//! command-approval diffing) that only it can enforce.
//!
//! The capability gate is the plugin's own manifest: a request from a
//! connection whose manifest does not declare `runtime_control.v1` is
//! refused, and the connection always acts under the host's name for it.

use crate::mesh::Node;
use crate::mesh::{
    RuntimeControlOperation, RuntimeControlRefusalReason, record_runtime_control_operation,
};
use crate::plugin::proto;
use crate::runtime::config_diagnostics_payload::local_control_apply_diagnostic_payload_from_local;
use crate::runtime::config_state::{ApplyResult, ConfigApplyMode};
use crate::runtime::kv_cache::{self, KvCacheOperation};
use crate::runtime::{IntentSource, ModelIntent, UnloadOptions, UnloadTarget};
use crate::runtime_data::{InventoryScanDisposition, sorted_inventory_entries};
use mesh_llm_config::{ConfigDiagnostic, MeshConfig};
use serde::{Deserialize, Serialize};
use std::time::Duration;

pub(crate) async fn handle_request(
    node: &Node,
    plugin_id: &str,
    request: proto::RuntimeControlRequest,
) -> Result<proto::RuntimeControlResponse, proto::ErrorResponse> {
    let started = std::time::Instant::now();
    let operation = operation_name(&request);
    let (answer, outcome) = match ensure_declares_runtime_control(node, plugin_id).await {
        Err(error) => (
            Err(error),
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::CapabilityNotDeclared),
        ),
        Ok(()) => match request.operation {
            None => (
                Err(invalid_request(
                    "runtime control request names no operation",
                )),
                RuntimeControlOperation::Refused(RuntimeControlRefusalReason::InvalidRequest),
            ),
            Some(operation) => {
                let response = run_operation(node, operation).await;
                let outcome = classify_status(response.status);
                (Ok(response), outcome)
            }
        },
    };
    record_runtime_control_operation(
        plugin_id,
        operation,
        outcome,
        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    );
    answer
}

/// The audit's operation name: the proto operation, spelled the way
/// `mesh/docs/plugins/host-control.md` names it.
fn operation_name(request: &proto::RuntimeControlRequest) -> &'static str {
    use proto::runtime_control_request::Operation;
    match request.operation {
        Some(Operation::ReadConfig(_)) => "read_config",
        Some(Operation::ApplyConfig(_)) => "apply_config",
        Some(Operation::ScanInventory(_)) => "scan_inventory",
        Some(Operation::ModelIntent(_)) => "model_intent",
        Some(Operation::KvCache(_)) => "kv_cache",
        None => "unspecified",
    }
}

async fn run_operation(
    node: &Node,
    operation: proto::runtime_control_request::Operation,
) -> proto::RuntimeControlResponse {
    use proto::runtime_control_request::Operation;
    match operation {
        Operation::ReadConfig(_) => read_config(node).await,
        Operation::ApplyConfig(request) => apply_config(node, request).await,
        Operation::ScanInventory(_) => scan_inventory(node).await,
        Operation::ModelIntent(request) => submit_model_intent(node, request).await,
        Operation::KvCache(request) => kv_cache_operation(request).await,
    }
}

/// The HTTP-equivalent status an operation answered with maps onto the audit's
/// refusal vocabulary, so a persisted record says why an operation failed
/// without carrying error text.
fn classify_status(status: u32) -> RuntimeControlOperation {
    match status {
        200 => RuntimeControlOperation::Accepted,
        409 => RuntimeControlOperation::Refused(RuntimeControlRefusalReason::RevisionConflict),
        422 => RuntimeControlOperation::Refused(RuntimeControlRefusalReason::InvalidConfiguration),
        500 => RuntimeControlOperation::Refused(RuntimeControlRefusalReason::ServerError),
        503 => RuntimeControlOperation::Refused(RuntimeControlRefusalReason::Unavailable),
        _ => RuntimeControlOperation::Refused(RuntimeControlRefusalReason::BadRequest),
    }
}

async fn ensure_declares_runtime_control(
    node: &Node,
    plugin_id: &str,
) -> Result<(), proto::ErrorResponse> {
    let declared = match node.plugin_manager().await {
        Some(manager) => manager
            .manifest_snapshot(plugin_id)
            .await
            .is_some_and(|manifest| {
                manifest.capabilities.iter().any(|capability| {
                    capability == mesh_llm_plugin::host_capabilities::RUNTIME_CONTROL
                })
            }),
        None => false,
    };
    if declared {
        return Ok(());
    }
    Err(invalid_request(format!(
        "plugin `{plugin_id}` may not use runtime control: its manifest does not declare {}",
        mesh_llm_plugin::host_capabilities::RUNTIME_CONTROL
    )))
}

#[derive(Debug, Serialize)]
struct RuntimeConfigSnapshot {
    node_id: String,
    revision: u64,
    config_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    hostname: Option<String>,
    config: MeshConfig,
}

async fn read_config(node: &Node) -> proto::RuntimeControlResponse {
    let snapshot = {
        let state = node.config_state.lock().await;
        let mut config = state.config().clone();
        crate::protocol::config_redaction::redact_telemetry_headers(&mut config);
        RuntimeConfigSnapshot {
            node_id: hex::encode(node.id().as_bytes()),
            revision: state.revision(),
            config_hash: hex::encode(state.config_hash()),
            hostname: node.hostname.clone(),
            config,
        }
    };
    json_body(200, &snapshot)
}

async fn apply_config(
    node: &Node,
    request: proto::ApplyRuntimeConfigRequest,
) -> proto::RuntimeControlResponse {
    let Ok(config_value) = serde_json::from_str::<serde_json::Value>(&request.config_json) else {
        return error_body(400, "Invalid runtime configuration");
    };
    let approvals = match parse_plugin_command_approvals(&request.plugin_command_approvals_json) {
        Ok(approvals) => approvals,
        Err(message) => return error_body(400, &message),
    };
    let raw_toml = toml::to_string(&config_value).ok();
    let Ok(mut config) = serde_json::from_value::<MeshConfig>(config_value) else {
        return error_body(400, "Invalid runtime configuration");
    };
    {
        let current = node.config_state.lock().await;
        if current.revision() != request.expected_revision {
            let revision = current.revision();
            drop(current);
            return revision_conflict(revision);
        }
        crate::protocol::config_redaction::restore_redacted_telemetry_headers(
            &mut config,
            &current.config().telemetry.headers,
        );
        if let Some(error) =
            crate::mesh::runtime_config::plugin_command_approval::plugin_command_approval_error(
                &current.config().plugins,
                &config,
                &approvals,
            )
        {
            drop(current);
            return error_body(400, &error);
        }
    }
    match node
        .apply_runtime_config(config, raw_toml, request.expected_revision)
        .await
    {
        Ok((result, revision, hash)) => apply_result_body(result, revision, hash),
        Err(error) => error_body(400, &error.to_string()),
    }
}

#[derive(Debug, Serialize)]
struct RuntimeConfigApply {
    success: bool,
    current_revision: u64,
    config_hash: String,
    apply_mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    diagnostics:
        Vec<crate::runtime::config_diagnostics_payload::LocalControlApplyDiagnosticPayload>,
}

fn apply_result_body(
    result: ApplyResult,
    current_revision: u64,
    current_hash: [u8; 32],
) -> proto::RuntimeControlResponse {
    match result {
        ApplyResult::RevisionConflict { current_revision } => revision_conflict(current_revision),
        ApplyResult::Applied {
            revision,
            hash,
            apply_mode,
            diagnostics,
        } => apply_body(200, revision, hash, Some(apply_mode), None, diagnostics),
        ApplyResult::AppliedWithRestartRequired {
            revision,
            hash,
            diagnostics,
        } => apply_body(
            200,
            revision,
            hash,
            Some(ConfigApplyMode::Staged),
            None,
            diagnostics,
        ),
        // The revision was persisted but the host could not track it: report
        // the served revision and the failure, so the caller re-reads rather
        // than retries the same apply.
        ApplyResult::PersistedWithRevisionTrackingError {
            revision,
            hash,
            error,
            diagnostics,
        } => apply_body(
            500,
            revision,
            hash,
            Some(ConfigApplyMode::Staged),
            Some(error),
            diagnostics,
        ),
        ApplyResult::ValidationError { error, diagnostics } => apply_body(
            422,
            current_revision,
            current_hash,
            None,
            Some(error),
            diagnostics,
        ),
        ApplyResult::PersistError(error) => error_body(500, &error),
    }
}

fn apply_body(
    status: u16,
    revision: u64,
    hash: [u8; 32],
    mode: Option<ConfigApplyMode>,
    error: Option<String>,
    diagnostics: Vec<ConfigDiagnostic>,
) -> proto::RuntimeControlResponse {
    let apply_mode = match mode {
        Some(ConfigApplyMode::Staged) => "staged",
        Some(ConfigApplyMode::Live) => "live",
        Some(ConfigApplyMode::Noop) => "noop",
        None => "unspecified",
    };
    json_body(
        status,
        &RuntimeConfigApply {
            success: error.is_none(),
            current_revision: revision,
            config_hash: hex::encode(hash),
            apply_mode: apply_mode.into(),
            error,
            diagnostics: diagnostics
                .iter()
                .map(local_control_apply_diagnostic_payload_from_local)
                .collect(),
        },
    )
}

fn revision_conflict(revision: u64) -> proto::RuntimeControlResponse {
    json_body(
        409,
        &serde_json::json!({
            "error": "runtime configuration revision changed",
            "current_revision": revision,
        }),
    )
}

#[derive(Debug, Serialize)]
struct InventoryEntry {
    canonical_model_ref: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    display_name: Option<String>,
    total_size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<ModelMetadata>,
}

#[derive(Debug, Serialize)]
struct ModelMetadata {
    model_key: String,
    context_length: u32,
    vocab_size: u32,
    embedding_size: u32,
    head_count: u32,
    layer_count: u32,
    feed_forward_length: u32,
    key_length: u32,
    value_length: u32,
    architecture: String,
    tokenizer_model_name: String,
    special_tokens: Vec<SpecialToken>,
    rope_scale: f32,
    rope_freq_base: f32,
    is_moe: bool,
    expert_count: u32,
    used_expert_count: u32,
    quantization_type: String,
    kv_head_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    parameter_size: Option<String>,
}

#[derive(Debug, Serialize)]
struct SpecialToken {
    name: String,
    token_id: u32,
}

async fn scan_inventory(node: &Node) -> proto::RuntimeControlResponse {
    let outcome = match tokio::time::timeout(
        Duration::from_secs(30),
        node.refresh_local_inventory_snapshot(),
    )
    .await
    {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(error)) => return error_body(503, &error.to_string()),
        Err(_) => return error_body(503, "Inventory scan timed out"),
    };
    let disposition = match outcome.disposition {
        InventoryScanDisposition::Executed => "executed",
        InventoryScanDisposition::Coalesced => "coalesced",
    };
    let entries: Vec<_> = sorted_inventory_entries(&outcome.snapshot)
        .into_iter()
        .map(inventory_entry)
        .collect();
    json_body(
        200,
        &serde_json::json!({ "disposition": disposition, "entries": entries }),
    )
}

fn inventory_entry(entry: crate::runtime_data::LocalInventoryEntry) -> InventoryEntry {
    InventoryEntry {
        canonical_model_ref: entry.canonical_model_ref,
        display_name: entry.display_name,
        total_size_bytes: entry.total_size_bytes,
        metadata: entry.metadata.map(model_metadata),
    }
}

fn model_metadata(metadata: mesh_client::proto::node::CompactModelMetadata) -> ModelMetadata {
    ModelMetadata {
        model_key: metadata.model_key,
        context_length: metadata.context_length,
        vocab_size: metadata.vocab_size,
        embedding_size: metadata.embedding_size,
        head_count: metadata.head_count,
        layer_count: metadata.layer_count,
        feed_forward_length: metadata.feed_forward_length,
        key_length: metadata.key_length,
        value_length: metadata.value_length,
        architecture: metadata.architecture,
        tokenizer_model_name: metadata.tokenizer_model_name,
        special_tokens: metadata
            .special_tokens
            .into_iter()
            .map(|token| SpecialToken {
                name: token.name,
                token_id: token.token_id,
            })
            .collect(),
        rope_scale: metadata.rope_scale,
        rope_freq_base: metadata.rope_freq_base,
        is_moe: metadata.is_moe,
        expert_count: metadata.expert_count,
        used_expert_count: metadata.used_expert_count,
        quantization_type: metadata.quantization_type,
        kv_head_count: metadata.kv_head_count,
        parameter_size: metadata.parameter_size,
    }
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum IntentRequest {
    Load {
        model: String,
        profile: Option<String>,
        ctx_size: Option<u32>,
        parallel: Option<usize>,
    },
    Ensure {
        model: String,
        profile: Option<String>,
    },
    Unload {
        model: Option<String>,
        instance_id: Option<String>,
    },
    Drain {
        model: Option<String>,
        instance_id: Option<String>,
        drain_timeout_secs: Option<u64>,
    },
}

async fn submit_model_intent(
    node: &Node,
    request: proto::SubmitModelIntentRequest,
) -> proto::RuntimeControlResponse {
    let Ok(request) = serde_json::from_str::<IntentRequest>(&request.intent_json) else {
        return error_body(400, "Invalid model intent");
    };
    let intent_id = format!("local-{}", uuid::Uuid::new_v4());
    let (intent, accepted_state) = match model_intent(
        request,
        intent_id.clone(),
        DrainWindow {
            default_secs: node.drain_timeout_secs,
            max_secs: node.drain_timeout_max_secs,
        },
    ) {
        Ok(values) => values,
        Err(error) => return error_body(400, error),
    };
    let sender = node.model_intent_tx.lock().await.clone();
    let Some(sender) = sender else {
        return error_body(503, "Model intent channel unavailable");
    };
    if sender.send(intent).await.is_err() {
        return error_body(503, "Model intent channel unavailable");
    }
    json_body(
        200,
        &serde_json::json!({ "intent_id": intent_id, "accepted_state": accepted_state }),
    )
}

/// How long a drain may run, in the host's configured terms.
struct DrainWindow {
    default_secs: u64,
    max_secs: u64,
}

fn model_intent(
    request: IntentRequest,
    intent_id: String,
    drain: DrainWindow,
) -> Result<(ModelIntent, &'static str), &'static str> {
    match request {
        IntentRequest::Load {
            model,
            profile,
            ctx_size,
            parallel,
        } => {
            let sizing = load_sizing(ctx_size, parallel)?;
            present_intent(intent_id, model, profile, sizing, IntentSource::OwnerLoad)
        }
        IntentRequest::Ensure { model, profile } => present_intent(
            intent_id,
            model,
            profile,
            crate::api::RuntimeLoadSizing::default(),
            IntentSource::OwnerEnsure,
        ),
        IntentRequest::Unload { model, instance_id } => {
            let intent = absent_intent(
                intent_id,
                model,
                instance_id,
                UnloadOptions::default(),
                IntentSource::OwnerUnload,
            )?;
            Ok((intent, "absent"))
        }
        IntentRequest::Drain {
            model,
            instance_id,
            drain_timeout_secs,
        } => {
            let seconds = drain_timeout_secs.unwrap_or(drain.default_secs);
            if seconds == 0 || seconds > drain.max_secs {
                return Err("drain_timeout_secs is outside the configured range");
            }
            let intent = absent_intent(
                intent_id,
                model,
                instance_id,
                UnloadOptions {
                    drain_timeout: Duration::from_secs(seconds),
                    force: false,
                },
                IntentSource::OwnerDrain,
            )?;
            Ok((intent, "draining"))
        }
    }
}

/// The optional per-load sizing `POST /api/runtime/models` accepts, with the
/// same rejection messages.
fn load_sizing(
    ctx_size: Option<u32>,
    parallel: Option<usize>,
) -> Result<crate::api::RuntimeLoadSizing, &'static str> {
    if ctx_size == Some(0) {
        return Err("'ctx_size' must be a positive integer number of tokens");
    }
    if parallel == Some(0) {
        return Err("'parallel' must be a positive integer number of lanes");
    }
    Ok(crate::api::RuntimeLoadSizing { ctx_size, parallel })
}

fn present_intent(
    intent_id: String,
    model: String,
    profile: Option<String>,
    sizing: crate::api::RuntimeLoadSizing,
    source: IntentSource,
) -> Result<(ModelIntent, &'static str), &'static str> {
    if model.trim().is_empty() {
        return Err("model must not be empty");
    }
    Ok((
        ModelIntent::Load {
            intent_id: Some(intent_id),
            spec: model.clone(),
            config_model_id: Some(model),
            profile: profile.unwrap_or_default(),
            sizing,
            source,
            completion: None,
        },
        "present",
    ))
}

fn absent_intent(
    intent_id: String,
    model: Option<String>,
    instance_id: Option<String>,
    options: UnloadOptions,
    source: IntentSource,
) -> Result<ModelIntent, &'static str> {
    let target = match (&model, instance_id) {
        (Some(model), None) if !model.trim().is_empty() => UnloadTarget::Model(model.clone()),
        (None, Some(instance)) if !instance.trim().is_empty() => UnloadTarget::Instance(instance),
        _ => return Err("one model or instance_id is required"),
    };
    Ok(ModelIntent::Unload {
        intent_id: Some(intent_id),
        canonical_model_ref: model,
        target,
        options,
        source,
        completion: None,
    })
}

#[derive(Debug, Default, Deserialize)]
struct KvCacheRequest {
    target_bytes: Option<u64>,
    model_identity: Option<String>,
}

async fn kv_cache_operation(
    request: proto::KvCacheControlRequest,
) -> proto::RuntimeControlResponse {
    use proto::kv_cache_control_request::Operation;
    let Ok(operation) = Operation::try_from(request.operation) else {
        return error_body(400, "Invalid KV cache operation");
    };
    if operation == Operation::KvCacheOperationUnspecified {
        return error_body(400, "Invalid KV cache operation");
    }
    if operation == Operation::KvCacheOperationStatus {
        return match kv_cache::status_payload() {
            Ok(status) => json_body(200, &status),
            Err(error) => error_body(500, &error.to_string()),
        };
    }
    let params = match parse_kv_cache_request(&request.params_json) {
        Ok(params) => params,
        Err(error) => return error_body(400, &error),
    };
    if crate::runtime::kv_disk_config::node_kv_disk_manager().is_none() {
        return error_body(409, "disk prompt cache is not active");
    }
    let model_identity = match kv_cache::normalize_model_identity(params.model_identity) {
        Ok(identity) => identity,
        Err(error) => return error_body(400, &error),
    };
    let operation = match operation {
        Operation::KvCacheOperationPrune => {
            // budget_bytes == 0 means "no cap", so the 85%-of-budget default
            // target computes to 0 and a prune would remove every unpinned
            // manifest. That is a clear, which the caller asks for explicitly.
            let budget = crate::runtime::kv_disk_config::node_kv_disk_manager()
                .map(|manager| manager.limits().budget_bytes)
                .unwrap_or_default();
            if params.target_bytes.is_none() && budget == 0 {
                return error_body(
                    400,
                    "prune requires target_bytes when the disk cache has no budget; \
                     use the clear operation to remove every entry",
                );
            }
            KvCacheOperation::Prune {
                target_bytes: params.target_bytes,
                model_identity,
            }
        }
        Operation::KvCacheOperationClear => KvCacheOperation::Clear { model_identity },
        Operation::KvCacheOperationStatus | Operation::KvCacheOperationUnspecified => {
            unreachable!("handled above")
        }
    };
    match kv_cache::execute_operation(operation).await {
        Ok(result) => match serde_json::from_slice::<serde_json::Value>(&result.status_json) {
            Ok(status) => json_body(
                200,
                &serde_json::json!({
                    "freed_bytes": result.freed_bytes.unwrap_or(0),
                    "status": status,
                }),
            ),
            Err(error) => error_body(500, &error.to_string()),
        },
        Err(error) => error_body(500, &error.to_string()),
    }
}

fn parse_kv_cache_request(params_json: &str) -> Result<KvCacheRequest, String> {
    if params_json.trim().is_empty() {
        return Ok(KvCacheRequest::default());
    }
    serde_json::from_str(params_json).map_err(|error| error.to_string())
}

fn parse_plugin_command_approvals(
    approvals_json: &str,
) -> Result<Vec<crate::mesh::runtime_config::plugin_command_approval::PluginCommandApproval>, String>
{
    if approvals_json.trim().is_empty() {
        return Ok(Vec::new());
    }
    serde_json::from_str(approvals_json).map_err(|_| "Invalid plugin command approvals".to_string())
}

fn json_body<T: Serialize>(status: u16, body: &T) -> proto::RuntimeControlResponse {
    proto::RuntimeControlResponse {
        status: u32::from(status),
        body_json: serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string()),
    }
}

fn error_body(status: u16, message: &str) -> proto::RuntimeControlResponse {
    json_body(status, &serde_json::json!({ "error": message }))
}

fn invalid_request(message: impl Into<String>) -> proto::ErrorResponse {
    proto::ErrorResponse {
        code: rmcp::model::ErrorCode::INVALID_PARAMS.0,
        message: message.into(),
        data_json: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::{BridgeFuture, PluginManager, PluginRpcBridge, RpcResult};
    use serial_test::serial;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    const DRAIN: DrainWindow = DrainWindow {
        default_secs: 30,
        max_secs: 600,
    };

    struct NoRpc;

    impl PluginRpcBridge for NoRpc {
        fn handle_request(
            &self,
            _: String,
            _: String,
            _: String,
        ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
            Box::pin(async { unreachable!("runtime control needs no plugin RPC") })
        }

        fn handle_notification(&self, _: String, _: String, _: String) -> BridgeFuture<()> {
            Box::pin(async {})
        }
    }

    /// A manager holding one plugin whose manifest declares `runtime_control.v1`.
    async fn declaring_plugin_manager() -> PluginManager {
        let manager = PluginManager::for_test_bridge(&["operator"], Arc::new(NoRpc));
        manager
            .set_test_manifests(BTreeMap::from([(
                "operator".to_string(),
                mesh_llm_plugin::plugin_manifest![mesh_llm_plugin::capability(
                    mesh_llm_plugin::host_capabilities::RUNTIME_CONTROL
                )],
            )]))
            .await;
        manager
    }

    async fn node_with(manager: Option<PluginManager>) -> anyhow::Result<crate::mesh::Node> {
        let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
        if let Some(manager) = manager {
            node.set_plugin_manager(manager).await;
        }
        Ok(node)
    }

    fn read_config_request() -> proto::RuntimeControlRequest {
        proto::RuntimeControlRequest {
            operation: Some(proto::runtime_control_request::Operation::ReadConfig(
                proto::ReadRuntimeConfigRequest::default(),
            )),
        }
    }

    fn assert_invalid_params(error: proto::ErrorResponse, expected: &str) {
        assert_eq!(error.code, rmcp::model::ErrorCode::INVALID_PARAMS.0);
        assert!(
            error.message.contains(expected),
            "`{}` does not mention `{expected}`",
            error.message
        );
    }

    /// The next recorded `runtime_control_operation` audit, skipping other
    /// codes that concurrent tests in this binary may record.
    async fn next_runtime_control_audit(
        audits: &mut tokio::sync::mpsc::UnboundedReceiver<crate::logging::OperationalAuditRecord>,
    ) -> crate::logging::OperationalAuditRecord {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let record = tokio::time::timeout_at(deadline.into(), audits.recv())
                .await
                .expect("the operation recorded a runtime control audit in time")
                .expect("the capture channel stays open");
            if record.code() == "runtime_control_operation" {
                return record;
            }
        }
    }

    #[tokio::test]
    #[serial]
    async fn every_handled_operation_records_a_runtime_control_audit() -> anyhow::Result<()> {
        let (mut audits, _capture) = crate::mesh::capture_mesh_operational_audits();
        let node = node_with(Some(declaring_plugin_manager().await)).await?;
        let response = handle_request(&node, "operator", read_config_request())
            .await
            .expect("a declaring plugin is allowed through the gate");
        assert_eq!(response.status, 200);

        let record = next_runtime_control_audit(&mut audits).await;
        assert_eq!(record.source(), "mesh");
        assert_eq!(record.code(), "runtime_control_operation");
        let fields = record
            .context()
            .expect("the audit carries context")
            .fields();
        assert_eq!(fields["subject_kind"], "plugin");
        assert_eq!(fields["subject_id"], "operator");
        assert_eq!(fields["operation_id"], "read_config");
        assert_eq!(fields["outcome"], "accepted");
        assert!(fields.get("duration_ms").is_some(), "{fields:?}");
        Ok(())
    }

    #[tokio::test]
    #[serial]
    async fn a_refused_operation_records_its_reason() -> anyhow::Result<()> {
        let (mut audits, _capture) = crate::mesh::capture_mesh_operational_audits();
        // No plugin manager at all: nothing can have declared the capability.
        let node = node_with(None).await?;
        let error = handle_request(&node, "operator", read_config_request())
            .await
            .expect_err("runtime control must be refused");
        assert_invalid_params(error, "runtime_control.v1");

        let record = next_runtime_control_audit(&mut audits).await;
        assert_eq!(record.code(), "runtime_control_operation");
        let fields = record
            .context()
            .expect("the audit carries context")
            .fields();
        assert_eq!(fields["subject_kind"], "plugin");
        assert_eq!(fields["subject_id"], "operator");
        assert_eq!(fields["operation_id"], "read_config");
        assert_eq!(fields["outcome"], "refused");
        assert_eq!(fields["reason_code"], "capability_not_declared");
        Ok(())
    }

    #[test]
    fn operation_statuses_map_onto_the_audit_refusal_vocabulary() {
        assert_eq!(classify_status(200), RuntimeControlOperation::Accepted);
        assert_eq!(
            classify_status(409),
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::RevisionConflict)
        );
        assert_eq!(
            classify_status(422),
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::InvalidConfiguration)
        );
        assert_eq!(
            classify_status(500),
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::ServerError)
        );
        assert_eq!(
            classify_status(503),
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::Unavailable)
        );
        assert_eq!(
            classify_status(400),
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::BadRequest)
        );
    }

    #[tokio::test]
    async fn runtime_control_is_refused_without_a_declaring_plugin() -> anyhow::Result<()> {
        // No plugin manager at all: nothing can have declared the capability.
        let node = node_with(None).await?;
        let error = handle_request(&node, "operator", read_config_request())
            .await
            .expect_err("runtime control must be refused");
        assert_invalid_params(error, "runtime_control.v1");

        // A running manager with no such plugin is refused the same way.
        let node = node_with(Some(PluginManager::for_test_summaries(Vec::new()))).await?;
        let error = handle_request(&node, "operator", read_config_request())
            .await
            .expect_err("runtime control must be refused");
        assert_invalid_params(error, "runtime_control.v1");

        // A plugin that declares the capability is allowed through the gate.
        let node = node_with(Some(declaring_plugin_manager().await)).await?;
        let response = handle_request(&node, "operator", read_config_request())
            .await
            .expect("a declaring plugin is allowed through the gate");
        assert_eq!(response.status, 200);
        Ok(())
    }

    #[tokio::test]
    async fn read_config_redacts_telemetry_headers() -> anyhow::Result<()> {
        let node = node_with(Some(declaring_plugin_manager().await)).await?;
        let directory = tempfile::tempdir()?;
        let config_path = directory.path().join("config.toml");
        std::fs::write(
            &config_path,
            "[telemetry]\nheaders = { Authorization = \"Bearer sk-live-secret\" }\n",
        )?;
        let mut node = node;
        node.config_state = Arc::new(tokio::sync::Mutex::new(
            crate::runtime::config_state::ConfigState::load(&config_path)?,
        ));

        let response = handle_request(&node, "operator", read_config_request())
            .await
            .expect("the declaring plugin may read the config");

        assert_eq!(response.status, 200);
        assert!(
            !response.body_json.contains("sk-live-secret"),
            "the snapshot leaked the telemetry credential: {}",
            response.body_json
        );
        let body: serde_json::Value = serde_json::from_str(&response.body_json)?;
        assert_eq!(body["revision"], 0);
        assert_eq!(
            body["config"]["telemetry"]["headers"]["Authorization"],
            crate::protocol::config_redaction::REDACTED_TELEMETRY_HEADER_VALUE
        );
        Ok(())
    }

    #[tokio::test]
    async fn apply_config_with_a_stale_revision_reports_the_current_revision() -> anyhow::Result<()>
    {
        let node = node_with(Some(declaring_plugin_manager().await)).await?;
        let config_json = {
            let state = node.config_state.lock().await;
            serde_json::to_string(state.config())?
        };

        let response = handle_request(
            &node,
            "operator",
            proto::RuntimeControlRequest {
                operation: Some(proto::runtime_control_request::Operation::ApplyConfig(
                    proto::ApplyRuntimeConfigRequest {
                        config_json,
                        expected_revision: 7,
                        plugin_command_approvals_json: String::new(),
                    },
                )),
            },
        )
        .await
        .expect("the declaring plugin may apply the config");

        assert_eq!(response.status, 409);
        let body: serde_json::Value = serde_json::from_str(&response.body_json)?;
        assert_eq!(body["error"], "runtime configuration revision changed");
        assert_eq!(body["current_revision"], 0);
        assert_eq!(node.config_state.lock().await.revision(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn kv_cache_operations_must_name_a_known_operation() -> anyhow::Result<()> {
        for operation in [
            proto::kv_cache_control_request::Operation::KvCacheOperationUnspecified as i32,
            99,
        ] {
            let response = kv_cache_operation(proto::KvCacheControlRequest {
                operation,
                params_json: String::new(),
            })
            .await;
            assert_eq!(
                response.status, 400,
                "operation {operation} must be a client error"
            );
            let body: serde_json::Value = serde_json::from_str(&response.body_json)?;
            assert_eq!(body["error"], "Invalid KV cache operation");
        }
        Ok(())
    }

    /// Mirrors the retired `POST /api/runtime/model-intents` body contract: an
    /// unknown field, a missing target, or an out-of-range drain is a 400.
    fn intent_rejection(intent_json: &str) -> String {
        let Ok(request) = serde_json::from_str::<IntentRequest>(intent_json) else {
            return "Invalid model intent".to_string();
        };
        match model_intent(request, "intent-1".to_string(), DRAIN) {
            Ok(_) => panic!("expected `{intent_json}` to be rejected"),
            Err(message) => message.to_string(),
        }
    }

    #[test]
    fn model_intents_reject_ambiguous_or_invalid_targets() {
        for (intent_json, expected) in [
            (r#"{"action":"load","model":""}"#, "model must not be empty"),
            (
                r#"{"action":"ensure","instance_id":"runtime-2"}"#,
                "Invalid model intent",
            ),
            (
                r#"{"action":"unload","model":"model/test","instance_id":"runtime-2"}"#,
                "one model or instance_id",
            ),
            (r#"{"action":"drain"}"#, "one model or instance_id"),
            (
                r#"{"action":"drain","model":"model/test","drain_timeout_secs":0}"#,
                "outside the configured range",
            ),
            (
                r#"{"action":"unload","model":"model/test","profile":"low-ctx"}"#,
                "Invalid model intent",
            ),
            (
                r#"{"action":"load","endpoint":"unused","model":"model/test"}"#,
                "Invalid model intent",
            ),
            (
                r#"{"action":"load","model":"model/test","ctx_size":0}"#,
                "'ctx_size' must be a positive integer number of tokens",
            ),
            (
                r#"{"action":"load","model":"model/test","parallel":0}"#,
                "'parallel' must be a positive integer number of lanes",
            ),
        ] {
            let rejection = intent_rejection(intent_json);
            assert!(
                rejection.contains(expected),
                "`{intent_json}` produced `{rejection}`, expected `{expected}`"
            );
        }
    }

    #[test]
    fn model_intents_accept_the_documented_shapes() {
        for intent_json in [
            r#"{"action":"load","model":"org/model","profile":"low-ctx"}"#,
            r#"{"action":"load","model":"org/model","ctx_size":8192,"parallel":1}"#,
            r#"{"action":"ensure","model":"org/model"}"#,
            r#"{"action":"unload","model":"model/test"}"#,
            r#"{"action":"unload","instance_id":"runtime-2"}"#,
            r#"{"action":"drain","model":"model/test","drain_timeout_secs":60}"#,
        ] {
            let request = serde_json::from_str::<IntentRequest>(intent_json).expect(intent_json);
            model_intent(request, "intent-1".to_string(), DRAIN).expect(intent_json);
        }
    }
}
