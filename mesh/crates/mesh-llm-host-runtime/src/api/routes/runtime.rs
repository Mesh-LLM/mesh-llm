use super::super::{
    MeshApi, RuntimeControlRequest,
    http::{respond_error, respond_json, respond_runtime_error},
    status::decode_runtime_model_path,
};
use super::control_apply_diagnostics::{
    LocalControlApplyDiagnosticPayload, local_control_apply_diagnostic_payload_from_local,
};
use super::runtime_control_state::collect_runtime_config_control_state_payload;
mod local_config;
mod local_operations;
mod owner_control_credential;
use super::runtime_load_request::parse_runtime_load_request;
use crate::config_schema::{EngineConfigSchemaDescriptor, export_runtime_config_schema_reference};
use crate::mesh::runtime_config::plugin_command_approval::PluginCommandApproval;
use crate::plugin::validate_config_diagnostics_with_installed_plugin_schemas;
use mesh_llm_config::ConfigDiagnosticSeverity;
use mesh_llm_config::{
    ConfigConditionValue, ConfigControlAvailabilitySource, ConfigDisabledWritePolicy,
    ConfigOptionsSource,
};
use mesh_llm_node::serving::{UnloadOptions, UnloadTarget};
use serde::{Deserialize, Serialize};
use skippy_inference_api::GuardrailMode;
use std::collections::BTreeMap;
use std::net::SocketAddr;

use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

/// A route future that is already on the heap.
///
/// In a debug build, a `match` whose arms each await an `async fn` reserves one
/// stack slot per arm, sized by that arm's future, and the slots are not
/// overlapped: the router's frame is the sum of its routes rather than the
/// largest one. Returning an already-boxed future leaves a pointer in the
/// caller instead. Same shape as `DispatchRequestFn` in the parent module.
/// Measured on #1915: this takes `handle_get` from 332 KiB to under 4 KiB and
/// the whole `/api/status` poll chain from 1904 KiB to 1197 KiB.
type BoxedRouteFuture<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = anyhow::Result<()>> + Send + 'a>>;

pub(super) async fn handle(
    stream: &mut TcpStream,
    state: &MeshApi,
    method: &str,
    path_only: &str,
    body: &str,
    raw_request: &[u8],
) -> anyhow::Result<()> {
    if requires_owner_control_credential(method, path_only)
        && !ensure_owner_control_caller(stream, state, raw_request).await?
    {
        return Ok(());
    }
    match method {
        "GET" => handle_get(stream, state, path_only).await,
        "POST" => handle_post(stream, state, path_only, body).await,
        "PUT" => handle_put(stream, state, path_only, body).await,
        "DELETE" => handle_delete(stream, state, path_only, body).await,
        _ => Ok(()),
    }
}

/// Reads that disclose local configuration and writes that change runtime
/// state require the management credential in addition to loopback access.
fn requires_owner_control_credential(method: &str, path_only: &str) -> bool {
    matches!(
        (method, path_only),
        ("GET" | "PUT", "/api/runtime/config")
            | (
                "POST",
                "/api/runtime/inventory/scan" | "/api/runtime/model-intents"
            )
            | ("POST", "/api/runtime/models")
            | ("POST", "/api/runtime/kv-cache/prune")
            | ("POST", "/api/runtime/mesh-guardrails")
            | ("DELETE", "/api/runtime/kv-cache")
    ) || (method == "DELETE"
        && (path_only.starts_with("/api/runtime/models/")
            || path_only.starts_with("/api/runtime/instances/")))
}

async fn handle_get(
    stream: &mut TcpStream,
    state: &MeshApi,
    path_only: &str,
) -> anyhow::Result<()> {
    match path_only {
        "/api/status" => handle_status(stream, state).await,
        "/api/models" => handle_models(stream, state).await,
        "/api/runtime" => handle_runtime_status(stream, state).await,
        "/api/runtime/llama" => handle_runtime_llama(stream, state).await,
        "/api/runtime/events" => handle_runtime_events(stream, state).await,
        "/api/runtime/endpoints" => handle_runtime_endpoints(stream, state).await,
        "/api/runtime/processes" => handle_runtime_processes(stream, state).await,
        "/api/runtime/stages" => handle_runtime_stages(stream, state).await,
        "/api/runtime/config-schema" => handle_runtime_config_schema(stream).await,
        "/api/runtime/config" => Box::pin(local_config::get(stream, state)).await,
        "/api/runtime/config-control-state" => {
            handle_runtime_config_control_state(stream, state).await
        }
        "/api/runtime/kv-cache" => super::kv_cache::handle_status(stream).await,
        "/api/runtime/control/owner-control-token" => {
            owner_control_credential::reject_token_disclosure(stream).await
        }
        "/api/runtime/intents" => handle_get_intents(stream, state).await,
        "/api/runtime/activity" => super::runtime_activity::handle_get(stream, state).await,
        "/api/events" => handle_events(stream, state).await,
        _ => Ok(()),
    }
}

async fn handle_post(
    stream: &mut TcpStream,
    state: &MeshApi,
    path_only: &str,
    body: &str,
) -> anyhow::Result<()> {
    match path_only {
        "/api/runtime/inventory/scan" => {
            Box::pin(local_operations::scan_inventory(stream, state)).await
        }
        "/api/runtime/model-intents" => {
            Box::pin(local_operations::submit_intent(stream, state, body)).await
        }
        "/api/runtime/config/validate" => handle_runtime_config_validate(stream, body).await,
        "/api/runtime/mesh-guardrails" => handle_set_mesh_guardrails(stream, state, body).await,
        "/api/runtime/models" => handle_load_model(stream, state, body).await,
        "/api/runtime/kv-cache/prune" => super::kv_cache::handle_prune(stream, body).await,
        _ => Ok(()),
    }
}

async fn handle_put(
    stream: &mut TcpStream,
    state: &MeshApi,
    path_only: &str,
    body: &str,
) -> anyhow::Result<()> {
    match path_only {
        "/api/runtime/config" => Box::pin(local_config::apply(stream, state, body)).await,
        "/api/runtime/activity/override" => {
            super::runtime_activity::handle_put(stream, state, body).await
        }
        _ => Ok(()),
    }
}

async fn handle_delete(
    stream: &mut TcpStream,
    state: &MeshApi,
    path_only: &str,
    body: &str,
) -> anyhow::Result<()> {
    match path_only {
        "/api/runtime/activity/override" => {
            super::runtime_activity::handle_delete(stream, state).await
        }
        "/api/runtime/kv-cache" => super::kv_cache::handle_clear(stream, body).await,
        p if p.starts_with("/api/runtime/instances/") => {
            handle_unload_instance(stream, state, p).await
        }
        p if p.starts_with("/api/runtime/models/") => handle_unload_model(stream, state, p).await,
        _ => Ok(()),
    }
}

fn handle_runtime_config_schema<'a>(stream: &'a mut TcpStream) -> BoxedRouteFuture<'a> {
    Box::pin(handle_runtime_config_schema_inner(stream))
}

async fn handle_runtime_config_schema_inner(stream: &mut TcpStream) -> anyhow::Result<()> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }

    match export_runtime_config_schema_reference(std::iter::empty::<EngineConfigSchemaDescriptor>())
    {
        Ok(schema) => respond_json(stream, 200, &schema).await,
        Err(error) => respond_error(stream, 500, &error.to_string()).await,
    }
}

fn handle_runtime_config_control_state<'a>(
    stream: &'a mut TcpStream,
    state: &'a MeshApi,
) -> BoxedRouteFuture<'a> {
    Box::pin(handle_runtime_config_control_state_inner(stream, state))
}

async fn handle_runtime_config_control_state_inner(
    stream: &mut TcpStream,
    state: &MeshApi,
) -> anyhow::Result<()> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }

    respond_json(
        stream,
        200,
        &collect_runtime_config_control_state_payload(state).await,
    )
    .await
}

#[derive(Debug, Deserialize)]
struct ValidateConfigRequest {
    toml: String,
    path: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiGuardrailsModeRequest {
    mode: String,
}

#[derive(Debug, Serialize)]
struct LocalControlSnapshotPayload {
    node_id: String,
    revision: u64,
    config_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    hostname: Option<String>,
    config: crate::plugin::MeshConfig,
}

#[derive(Debug, Serialize)]
struct LocalControlInventoryEntryPayload {
    canonical_model_ref: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    display_name: Option<String>,
    total_size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<LocalControlModelMetadataPayload>,
}

#[derive(Debug, Serialize)]
struct LocalControlModelMetadataPayload {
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
    special_tokens: Vec<LocalControlSpecialTokenPayload>,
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
struct LocalControlSpecialTokenPayload {
    name: String,
    token_id: u32,
}

#[derive(Debug, Serialize)]
struct LocalControlApplyPayload {
    success: bool,
    current_revision: u64,
    config_hash: String,
    apply_mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    diagnostics: Vec<LocalControlApplyDiagnosticPayload>,
}

#[derive(Debug, Serialize)]
struct LocalConfigValidatePayload {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    diagnostics: Vec<LocalControlApplyDiagnosticPayload>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct ConfigControlStatePayload {
    #[serde(default)]
    pub(crate) settings: BTreeMap<String, ConfigControlStateEntry>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ConfigControlStateEntry {
    pub(crate) enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) note: Option<String>,
    pub(crate) source: ConfigControlAvailabilitySource,
    pub(crate) write_policy: ConfigDisabledWritePolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) options: Option<Vec<ConfigControlOption>>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ConfigControlOption {
    pub(crate) value: ConfigConditionValue,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) note: Option<String>,
    pub(crate) disabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<String>,
    pub(crate) source: ConfigOptionsSource,
}

async fn handle_runtime_config_validate(stream: &mut TcpStream, body: &str) -> anyhow::Result<()> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }

    let request: ValidateConfigRequest = match serde_json::from_str(body) {
        Ok(request) => request,
        Err(_) => return respond_error(stream, 400, "Invalid JSON body").await,
    };

    let config: crate::plugin::MeshConfig = match toml::from_str(&request.toml) {
        Ok(config) => config,
        Err(error) => {
            return respond_json(
                stream,
                200,
                &LocalConfigValidatePayload {
                    ok: false,
                    path: request.path,
                    error: Some(format!("Invalid config TOML: {error}")),
                    diagnostics: Vec::new(),
                },
            )
            .await;
        }
    };

    let diagnostics =
        validate_config_diagnostics_with_installed_plugin_schemas(&config, Some(&request.toml));
    let ok = diagnostics
        .iter()
        .all(|diagnostic| diagnostic.severity != ConfigDiagnosticSeverity::Error);
    respond_json(
        stream,
        200,
        &LocalConfigValidatePayload {
            ok,
            path: request.path,
            error: None,
            diagnostics: diagnostics
                .iter()
                .map(local_control_apply_diagnostic_payload_from_local)
                .collect(),
        },
    )
    .await
}

pub(super) async fn ensure_loopback_control_caller(stream: &mut TcpStream) -> anyhow::Result<bool> {
    ensure_loopback_control_caller_for_peer_addr(stream, stream.peer_addr()).await
}

pub(crate) async fn ensure_loopback_control_caller_for_peer_addr(
    stream: &mut TcpStream,
    peer_addr: std::io::Result<std::net::SocketAddr>,
) -> anyhow::Result<bool> {
    match peer_addr {
        Ok(addr) if is_loopback_control_caller(addr) => Ok(true),
        Ok(addr) => {
            tracing::warn!("runtime control: rejected non-loopback caller {addr}");
            respond_json(
                stream,
                403,
                &serde_json::json!({"error": "runtime control endpoints only accept localhost connections"}),
            )
            .await?;
            Ok(false)
        }
        Err(error) => {
            tracing::warn!("runtime control: could not determine caller address: {error}");
            respond_json(
                stream,
                403,
                &serde_json::json!({"error": "runtime control endpoints require a localhost caller"}),
            )
            .await?;
            Ok(false)
        }
    }
}

fn is_loopback_control_caller(addr: SocketAddr) -> bool {
    addr.ip().is_loopback()
}

/// Loopback reachability is not owner identity: an owner-control route also
/// requires the host's owner-control bearer credential. A caller without it
/// is rejected before the host signs any owner-control traffic on its
/// behalf, and the host fails closed when no token is configured.
async fn ensure_owner_control_caller(
    stream: &mut TcpStream,
    state: &MeshApi,
    raw_request: &[u8],
) -> anyhow::Result<bool> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(false);
    }
    if !ensure_owner_control_local_user(stream).await? {
        return Ok(false);
    }
    let presented = mesh_llm_control_api::access::request_authorization_bearer(raw_request)
        .map_err(|_| anyhow::anyhow!("invalid owner-control credential header"))?
        .unwrap_or_default();
    if let Some(expected) = state.owner_control_token().await
        && crate::api::owner_control_token::owner_control_tokens_match(&expected, presented)
    {
        return Ok(true);
    }
    tracing::warn!("owner control: rejected loopback caller without owner-control credential");
    respond_json(
        stream,
        401,
        &serde_json::json!({"error": "owner control credential required"}),
    )
    .await?;
    Ok(false)
}

/// Owner-control surfaces the host's owner key material, so loopback
/// reachability is not enough: where the platform exposes the peer process's
/// credentials (Unix-domain sockets), the caller must also run as the OS
/// user that runs the host. Loopback TCP never exposes peer credentials on
/// the supported platforms, so there the bearer credential alone remains the
/// owner-control requirement (see `crate::api::peer_identity`).
async fn ensure_owner_control_local_user(stream: &mut TcpStream) -> anyhow::Result<bool> {
    match crate::api::peer_identity::peer_runs_as_current_user(&*stream) {
        Some(false) => {
            tracing::warn!("owner control: rejected caller running as another OS user");
            respond_json(
                stream,
                403,
                &serde_json::json!({"error": "owner control is only available to the host service user"}),
            )
            .await?;
            Ok(false)
        }
        Some(true) | None => Ok(true),
    }
}

fn local_control_inventory_entry_payload(
    entry: crate::runtime_data::LocalInventoryEntry,
) -> LocalControlInventoryEntryPayload {
    LocalControlInventoryEntryPayload {
        canonical_model_ref: entry.canonical_model_ref,
        display_name: entry.display_name,
        total_size_bytes: entry.total_size_bytes,
        metadata: entry.metadata.map(local_control_model_metadata_payload),
    }
}

fn local_control_model_metadata_payload(
    metadata: mesh_client::proto::node::CompactModelMetadata,
) -> LocalControlModelMetadataPayload {
    LocalControlModelMetadataPayload {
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
            .map(|token| LocalControlSpecialTokenPayload {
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

fn handle_runtime_stages<'a>(
    stream: &'a mut TcpStream,
    state: &'a MeshApi,
) -> BoxedRouteFuture<'a> {
    Box::pin(handle_runtime_stages_inner(stream, state))
}

async fn handle_runtime_stages_inner(
    stream: &mut TcpStream,
    state: &MeshApi,
) -> anyhow::Result<()> {
    match tokio::time::timeout(std::time::Duration::from_secs(5), state.runtime_stages()).await {
        Ok(runtime_stages) => respond_json(stream, 200, &runtime_stages).await,
        Err(_) => respond_error(stream, 503, "Runtime stage status temporarily unavailable").await,
    }
}

fn handle_status<'a>(stream: &'a mut TcpStream, state: &'a MeshApi) -> BoxedRouteFuture<'a> {
    Box::pin(handle_status_inner(stream, state))
}

async fn handle_status_inner(stream: &mut TcpStream, state: &MeshApi) -> anyhow::Result<()> {
    match tokio::time::timeout(std::time::Duration::from_secs(5), state.status()).await {
        Ok(status) => respond_json(stream, 200, &status).await,
        Err(_) => respond_error(stream, 503, "Status temporarily unavailable").await,
    }
}

fn handle_models<'a>(stream: &'a mut TcpStream, state: &'a MeshApi) -> BoxedRouteFuture<'a> {
    Box::pin(handle_models_inner(stream, state))
}

async fn handle_models_inner(stream: &mut TcpStream, state: &MeshApi) -> anyhow::Result<()> {
    let mesh_models = state.mesh_models().await;
    respond_json(
        stream,
        200,
        &serde_json::json!({ "mesh_models": mesh_models }),
    )
    .await
}

fn handle_runtime_status<'a>(
    stream: &'a mut TcpStream,
    state: &'a MeshApi,
) -> BoxedRouteFuture<'a> {
    Box::pin(handle_runtime_status_inner(stream, state))
}

async fn handle_runtime_status_inner(
    stream: &mut TcpStream,
    state: &MeshApi,
) -> anyhow::Result<()> {
    match tokio::time::timeout(std::time::Duration::from_secs(5), state.runtime_status()).await {
        Ok(runtime_status) => respond_json(stream, 200, &runtime_status).await,
        Err(_) => respond_error(stream, 503, "Runtime status temporarily unavailable").await,
    }
}

fn handle_runtime_processes<'a>(
    stream: &'a mut TcpStream,
    state: &'a MeshApi,
) -> BoxedRouteFuture<'a> {
    Box::pin(handle_runtime_processes_inner(stream, state))
}

async fn handle_runtime_processes_inner(
    stream: &mut TcpStream,
    state: &MeshApi,
) -> anyhow::Result<()> {
    match tokio::time::timeout(std::time::Duration::from_secs(5), state.runtime_processes()).await {
        Ok(runtime_processes) => respond_json(stream, 200, &runtime_processes).await,
        Err(_) => {
            respond_error(
                stream,
                503,
                "Runtime process status temporarily unavailable",
            )
            .await
        }
    }
}

fn handle_runtime_llama<'a>(stream: &'a mut TcpStream, state: &'a MeshApi) -> BoxedRouteFuture<'a> {
    Box::pin(handle_runtime_llama_inner(stream, state))
}

async fn handle_runtime_llama_inner(stream: &mut TcpStream, state: &MeshApi) -> anyhow::Result<()> {
    match tokio::time::timeout(std::time::Duration::from_secs(5), state.runtime_llama()).await {
        Ok(runtime_llama) => respond_json(stream, 200, &runtime_llama).await,
        Err(_) => {
            respond_error(
                stream,
                503,
                "Runtime llama snapshot temporarily unavailable",
            )
            .await
        }
    }
}

fn handle_runtime_events<'a>(
    stream: &'a mut TcpStream,
    state: &'a MeshApi,
) -> BoxedRouteFuture<'a> {
    Box::pin(handle_runtime_events_inner(stream, state))
}

async fn handle_runtime_events_inner(
    stream: &mut TcpStream,
    state: &MeshApi,
) -> anyhow::Result<()> {
    let request_id = super::super::management_lifecycle::response_request_id_header()
        .map(|request_id| format!("x-request-id: {request_id}\r\n"))
        .unwrap_or_default();
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n{request_id}\r\n"
    );
    stream.write_all(header.as_bytes()).await?;
    super::super::management_lifecycle::record_response_status(200);

    let mut subscription = {
        state
            .inner
            .lock()
            .await
            .runtime_data_collector
            .clone()
            .subscribe()
    };
    let mut last_sent_json = None;

    let runtime_llama = state.runtime_llama().await;
    if let Ok(json) = serde_json::to_string(&runtime_llama) {
        stream
            .write_all(format!("data: {json}\n\n").as_bytes())
            .await?;
        last_sent_json = Some(json);
    }

    loop {
        tokio::select! {
            changed = subscription.changed() => {
                match changed {
                    Ok(()) => {
                        let subscription_state = *subscription.borrow_and_update();
                        if !subscription_state.dirty.contains(crate::runtime_data::RuntimeDataDirty::RUNTIME) {
                            continue;
                        }
                        let runtime_llama = state.runtime_llama().await;
                        let Ok(json) = serde_json::to_string(&runtime_llama) else {
                            continue;
                        };
                        if last_sent_json.as_deref() == Some(json.as_str()) {
                            continue;
                        }
                        if stream.write_all(format!("data: {json}\n\n").as_bytes()).await.is_err() {
                            break;
                        }
                        last_sent_json = Some(json);
                    }
                    Err(_) => break,
                }
            }
            _ = tokio::time::sleep(std::time::Duration::from_secs(15)) => {
                if stream.write_all(b": keepalive\n\n").await.is_err() {
                    break;
                }
            }
        }
    }

    Ok(())
}

fn handle_runtime_endpoints<'a>(
    stream: &'a mut TcpStream,
    state: &'a MeshApi,
) -> BoxedRouteFuture<'a> {
    Box::pin(handle_runtime_endpoints_inner(stream, state))
}

async fn handle_runtime_endpoints_inner(
    stream: &mut TcpStream,
    state: &MeshApi,
) -> anyhow::Result<()> {
    match state.runtime_endpoints().await {
        Ok(endpoints) => {
            let endpoints = endpoints
                .into_iter()
                .map(|endpoint| endpoint.redacted_for_network())
                .collect::<Vec<_>>();
            respond_json(stream, 200, &serde_json::json!({ "endpoints": endpoints })).await
        }
        Err(err) => respond_error(stream, 500, &err.to_string()).await,
    }
}

async fn handle_set_mesh_guardrails(
    stream: &mut TcpStream,
    state: &MeshApi,
    body: &str,
) -> anyhow::Result<()> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }

    let Some(control_tx) = state.inner.lock().await.runtime_control.clone() else {
        return respond_error(stream, 503, "Runtime control unavailable").await;
    };
    let request: OpenAiGuardrailsModeRequest = match serde_json::from_str(body) {
        Ok(request) => request,
        Err(_) => return respond_error(stream, 400, "Invalid JSON body").await,
    };
    let Some(mode) = parse_guardrail_mode(&request.mode) else {
        return respond_error(stream, 400, "Invalid guardrail mode").await;
    };

    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    let _ = control_tx.send(RuntimeControlRequest::SetOpenAiGuardrailMode {
        mode,
        resp: resp_tx,
    });
    match resp_rx.await {
        Ok(Ok(updated)) => respond_json(stream, 200, &updated).await?,
        Ok(Err(e)) => respond_runtime_error(stream, &e.to_string()).await?,
        Err(_) => respond_error(stream, 503, "Runtime control unavailable").await?,
    }
    Ok(())
}

fn parse_guardrail_mode(mode: &str) -> Option<GuardrailMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "disabled" | "disable" | "off" => Some(GuardrailMode::Disabled),
        "metrics" | "metrics_only" | "metrics-only" => Some(GuardrailMode::MetricsOnly),
        "enforce" | "enforced" => Some(GuardrailMode::Enforce),
        _ => None,
    }
}

async fn handle_load_model(
    stream: &mut TcpStream,
    state: &MeshApi,
    body: &str,
) -> anyhow::Result<()> {
    let Some(control_tx) = state.inner.lock().await.runtime_control.clone() else {
        return respond_error(stream, 503, "Runtime control unavailable").await;
    };

    let request = match parse_runtime_load_request(body) {
        Ok(request) => request,
        Err(error) => return respond_error(stream, 400, error.message()).await,
    };

    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    let _ = control_tx.send(RuntimeControlRequest::Load {
        spec: request.spec,
        config_model_id: None,
        profile: request.profile,
        sizing: request.sizing,
        resp: resp_tx,
    });
    match resp_rx.await {
        Ok(Ok(loaded)) => {
            respond_json(
                stream,
                201,
                &serde_json::json!({
                    "loaded": loaded.model,
                    "instance_id": loaded.instance_id,
                }),
            )
            .await?;
        }
        Ok(Err(e)) => {
            respond_runtime_error(stream, &format!("{e:#}")).await?;
        }
        Err(_) => {
            respond_error(stream, 503, "Runtime control unavailable").await?;
        }
    }

    Ok(())
}

async fn handle_unload_model(
    stream: &mut TcpStream,
    state: &MeshApi,
    path: &str,
) -> anyhow::Result<()> {
    let Some(control_tx) = state.inner.lock().await.runtime_control.clone() else {
        return respond_error(stream, 503, "Runtime control unavailable").await;
    };
    let Some(model_name) = decode_runtime_model_path(path, "/api/runtime/models/") else {
        return respond_error(stream, 400, "Missing model path").await;
    };

    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    let _ = control_tx.send(RuntimeControlRequest::Unload {
        target: UnloadTarget::Model(model_name.clone()),
        options: UnloadOptions::default(),
        resp: resp_tx,
    });
    match resp_rx.await {
        Ok(Ok(dropped)) => {
            respond_json(
                stream,
                200,
                &serde_json::json!({
                    "dropped": dropped.model,
                    "instance_id": dropped.instance_id,
                }),
            )
            .await?;
        }
        Ok(Err(e)) => {
            respond_runtime_error(stream, &e.to_string()).await?;
        }
        Err(_) => {
            respond_error(stream, 503, "Runtime control unavailable").await?;
        }
    }
    Ok(())
}

async fn handle_unload_instance(
    stream: &mut TcpStream,
    state: &MeshApi,
    path: &str,
) -> anyhow::Result<()> {
    let Some(control_tx) = state.inner.lock().await.runtime_control.clone() else {
        return respond_error(stream, 503, "Runtime control unavailable").await;
    };
    let Some(instance_id) = decode_runtime_model_path(path, "/api/runtime/instances/") else {
        return respond_error(stream, 400, "Missing runtime instance path").await;
    };

    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    let _ = control_tx.send(RuntimeControlRequest::Unload {
        target: UnloadTarget::Instance(instance_id.clone()),
        options: UnloadOptions::default(),
        resp: resp_tx,
    });
    match resp_rx.await {
        Ok(Ok(dropped)) => {
            respond_json(
                stream,
                200,
                &serde_json::json!({
                    "dropped": dropped.model,
                    "instance_id": dropped.instance_id,
                }),
            )
            .await?;
        }
        Ok(Err(e)) => {
            respond_runtime_error(stream, &e.to_string()).await?;
        }
        Err(_) => {
            respond_error(stream, 503, "Runtime control unavailable").await?;
        }
    }
    Ok(())
}

fn handle_events<'a>(stream: &'a mut TcpStream, state: &'a MeshApi) -> BoxedRouteFuture<'a> {
    Box::pin(handle_events_inner(stream, state))
}

async fn handle_events_inner(stream: &mut TcpStream, state: &MeshApi) -> anyhow::Result<()> {
    let request_id = super::super::management_lifecycle::response_request_id_header()
        .map(|request_id| format!("x-request-id: {request_id}\r\n"))
        .unwrap_or_default();
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n{request_id}\r\n"
    );
    stream.write_all(header.as_bytes()).await?;
    super::super::management_lifecycle::record_response_status(200);

    let status = state.status().await;
    let mut last_sent_json = None;
    if let Ok(json) = serde_json::to_string(&status) {
        stream
            .write_all(format!("data: {json}\n\n").as_bytes())
            .await?;
        last_sent_json = Some(json);
    }

    let mut subscription = {
        state
            .inner
            .lock()
            .await
            .runtime_data_collector
            .clone()
            .subscribe()
    };

    loop {
        tokio::select! {
            changed = subscription.changed() => {
                match changed {
                    Ok(()) => {
                        let subscription_state = *subscription.borrow_and_update();
                        let interesting = subscription_state.dirty.contains(crate::runtime_data::RuntimeDataDirty::STATUS)
                            || subscription_state.dirty.contains(crate::runtime_data::RuntimeDataDirty::MODELS)
                            || subscription_state.dirty.contains(crate::runtime_data::RuntimeDataDirty::ROUTING)
                            || subscription_state.dirty.contains(crate::runtime_data::RuntimeDataDirty::PROCESSES)
                            || subscription_state.dirty.contains(crate::runtime_data::RuntimeDataDirty::INVENTORY)
                            || subscription_state.dirty.contains(crate::runtime_data::RuntimeDataDirty::PLUGINS);
                        if !interesting {
                            continue;
                        }
                        let status = state.status().await;
                        let Ok(json) = serde_json::to_string(&status) else {
                            continue;
                        };
                        if last_sent_json.as_deref() == Some(json.as_str()) {
                            continue;
                        }
                        if stream.write_all(format!("data: {json}\n\n").as_bytes()).await.is_err() {
                            break;
                        }
                        last_sent_json = Some(json);
                    }
                    Err(_) => break,
                }
            }
            _ = tokio::time::sleep(std::time::Duration::from_secs(15)) => {
                if stream.write_all(b": keepalive\n\n").await.is_err() {
                    break;
                }
            }
        }
    }

    Ok(())
}

// ─── Intent and Activity API handlers ─────────────────────────────────────────

use crate::api::status::{IntentEntry, IntentListPayload};

/// Maximum number of intent entries returned in a single response.
const INTENT_CAP: usize = 256;

fn handle_get_intents<'a>(stream: &'a mut TcpStream, state: &'a MeshApi) -> BoxedRouteFuture<'a> {
    Box::pin(handle_get_intents_inner(stream, state))
}

async fn handle_get_intents_inner(stream: &mut TcpStream, state: &MeshApi) -> anyhow::Result<()> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }

    let intent_history = {
        let inner = state.inner.lock().await;
        inner
            .node
            .runtime_intents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    };

    let total_count = intent_history.len();
    let truncated = total_count > INTENT_CAP;
    let entries = intent_history
        .into_iter()
        .rev()
        .take(INTENT_CAP)
        .map(|intent| IntentEntry {
            intent_id: intent.intent_id,
            model_ref: intent.canonical_model_ref,
            profile: intent.profile,
            source: intent.source.into(),
            desired_state: intent.desired_state.as_str().to_string(),
            instance_target: intent.instance_target,
            persistence: match intent.persistence {
                crate::runtime::IntentPersistence::Process => "process",
                crate::runtime::IntentPersistence::Session => "session",
                crate::runtime::IntentPersistence::Ephemeral => "ephemeral",
            }
            .to_string(),
            created_at_secs: intent.created_at_secs,
            updated_at_secs: intent.updated_at_secs,
            last_error: intent.last_error,
        })
        .collect();

    respond_json(
        stream,
        200,
        &IntentListPayload {
            intents: entries,
            total_count,
            truncated,
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::{GuardrailMode, is_loopback_control_caller, parse_guardrail_mode};

    #[test]
    fn loopback_control_caller_accepts_localhost_only() {
        assert!(is_loopback_control_caller(
            "127.0.0.1:3131".parse().unwrap()
        ));
        assert!(is_loopback_control_caller("[::1]:3131".parse().unwrap()));
        assert!(!is_loopback_control_caller(
            "192.0.2.10:3131".parse().unwrap()
        ));
        assert!(!is_loopback_control_caller(
            "[2001:db8::1]:3131".parse().unwrap()
        ));
    }

    #[test]
    fn parse_guardrail_mode_accepts_operator_labels() {
        assert_eq!(
            parse_guardrail_mode("disabled"),
            Some(GuardrailMode::Disabled)
        );
        assert_eq!(parse_guardrail_mode("off"), Some(GuardrailMode::Disabled));
        assert_eq!(
            parse_guardrail_mode("metrics-only"),
            Some(GuardrailMode::MetricsOnly)
        );
        assert_eq!(
            parse_guardrail_mode("enforce"),
            Some(GuardrailMode::Enforce)
        );
    }

    #[test]
    fn parse_guardrail_mode_rejects_unknown_labels() {
        assert_eq!(parse_guardrail_mode(""), None);
        assert_eq!(parse_guardrail_mode("strict"), None);
    }
}
