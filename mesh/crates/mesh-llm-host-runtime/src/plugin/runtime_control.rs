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
    generation: u64,
    request: proto::RuntimeControlRequest,
) -> Result<proto::RuntimeControlResponse, proto::ErrorResponse> {
    let started = std::time::Instant::now();
    let operation = operation_name(&request);
    let (answer, outcome) = match ensure_declares_runtime_control(node, plugin_id, generation).await
    {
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
            Some(requested) => {
                let response = run_operation(node, requested).await;
                let outcome = classify_status(operation, response.status);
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

/// Only the transport can account for a request the node never received.
pub(super) fn record_enqueue_refusal(
    plugin_id: &str,
    request: &proto::RuntimeControlRequest,
    elapsed: Duration,
) {
    record_runtime_control_operation(
        plugin_id,
        operation_name(request),
        RuntimeControlOperation::Refused(RuntimeControlRefusalReason::Unavailable),
        u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
    );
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
        Some(Operation::NodeStatus(_)) => "node_status",
        None => "unspecified",
    }
}

async fn run_operation(
    node: &Node,
    operation: proto::runtime_control_request::Operation,
) -> proto::RuntimeControlResponse {
    use proto::runtime_control_request::Operation;
    match operation {
        Operation::ReadConfig(_) => json_body(200, &config_snapshot(node).await),
        Operation::NodeStatus(_) => node_status(node).await,
        Operation::ApplyConfig(request) => apply_config(node, request).await,
        Operation::ScanInventory(_) => scan_inventory(node).await,
        Operation::ModelIntent(request) => submit_model_intent(node, request).await,
        Operation::KvCache(request) => kv_cache_operation(request).await,
    }
}

/// The HTTP-equivalent status an operation answered with maps onto the audit's
/// refusal vocabulary, so a persisted record says why an operation failed
/// without carrying error text.
fn classify_status(operation: &str, status: u32) -> RuntimeControlOperation {
    match (operation, status) {
        (_, 200) => RuntimeControlOperation::Accepted,
        ("apply_config", 409) => {
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::RevisionConflict)
        }
        (_, 422) => {
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::InvalidConfiguration)
        }
        (_, 500) => RuntimeControlOperation::Refused(RuntimeControlRefusalReason::ServerError),
        (_, 409 | 503) => {
            RuntimeControlOperation::Refused(RuntimeControlRefusalReason::Unavailable)
        }
        _ => RuntimeControlOperation::Refused(RuntimeControlRefusalReason::BadRequest),
    }
}

async fn ensure_declares_runtime_control(
    node: &Node,
    plugin_id: &str,
    generation: u64,
) -> Result<(), proto::ErrorResponse> {
    // A queued request must never inherit a replacement process's manifest.
    // Check both sides of the asynchronous snapshot before dispatching.
    let declared = match node.plugin_manager().await {
        Some(manager) if manager.running_generation(plugin_id).await == Some(generation) => {
            manager
                .manifest_snapshot(plugin_id)
                .await
                .is_some_and(|manifest| {
                    manifest.capabilities.iter().any(|capability| {
                        capability == mesh_llm_plugin::host_capabilities::RUNTIME_CONTROL
                    })
                })
                && manager.running_generation(plugin_id).await == Some(generation)
        }
        _ => false,
    };
    if declared {
        return Ok(());
    }
    Err(invalid_request(format!(
        "plugin `{plugin_id}` may not use runtime control: its connection is no longer current or its manifest does not declare {}",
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

async fn node_status(node: &Node) -> proto::RuntimeControlResponse {
    let role = match node.role().await {
        crate::mesh::NodeRole::Host { .. } => "host",
        crate::mesh::NodeRole::Worker => "worker",
        crate::mesh::NodeRole::Client => "client",
    };
    let serving = node.serving_models().await;
    let hosted = node.hosted_models().await;
    json_body(
        200,
        &serde_json::json!({
            "node_id": hex::encode(node.id().as_bytes()),
            "hostname": node.hostname,
            "role": role,
            "version": env!("CARGO_PKG_VERSION"),
            "serving_models": serving,
            "hosted_models": hosted,
            "vram_bytes": node.vram_bytes(),
            "host_ram_capacity_bytes": node.host_ram_capacity_bytes,
        }),
    )
}

async fn config_snapshot(node: &Node) -> RuntimeConfigSnapshot {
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
            return revision_conflict(request.expected_revision, revision);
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
        Ok((result, revision, hash)) => {
            apply_result_body(result, request.expected_revision, revision, hash)
        }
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
    expected_revision: u64,
    current_revision: u64,
    current_hash: [u8; 32],
) -> proto::RuntimeControlResponse {
    match result {
        ApplyResult::RevisionConflict { current_revision } => {
            revision_conflict(expected_revision, current_revision)
        }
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

fn revision_conflict(expected: u64, revision: u64) -> proto::RuntimeControlResponse {
    let message = if expected == revision {
        "Config changed on disk. Check the file, restore it if missing, and validate its access rules before restarting the node. Fetch a fresh snapshot before applying again."
    } else {
        "runtime configuration revision changed"
    };
    json_body(
        409,
        &serde_json::json!({
            "error": message,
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
    inventory_response(outcome, config_snapshot(node).await)
}

fn inventory_response(
    outcome: crate::runtime_data::InventoryScanOutcome,
    snapshot: RuntimeConfigSnapshot,
) -> proto::RuntimeControlResponse {
    let disposition = match outcome.disposition {
        InventoryScanDisposition::Executed => "executed",
        InventoryScanDisposition::Coalesced => "coalesced",
    };
    let entries: Vec<_> = sorted_inventory_entries(&outcome.snapshot)
        .into_iter()
        .map(inventory_entry)
        .collect();
    // Return the redacted snapshot with the outcome so a second RPC failure
    // cannot turn a completed scan into a client-visible failure.
    json_body(
        200,
        &serde_json::json!({ "disposition": disposition, "entries": entries, "snapshot": snapshot }),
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
mod tests;
