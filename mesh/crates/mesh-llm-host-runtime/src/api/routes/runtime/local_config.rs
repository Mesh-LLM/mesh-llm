use super::{
    LocalControlApplyPayload, LocalControlSnapshotPayload, MeshApi, PluginCommandApproval,
    local_control_apply_diagnostic_payload_from_local, respond_error, respond_json,
};
use crate::protocol::config_redaction::restore_redacted_telemetry_headers;
use crate::runtime::config_state::{ApplyResult, ConfigApplyMode};
use mesh_llm_config::{ConfigDiagnostic, MeshConfig};
use serde::Deserialize;
use tokio::net::TcpStream;

pub(super) async fn get(stream: &mut TcpStream, state: &MeshApi) -> anyhow::Result<()> {
    let node = state.node().await;
    let snapshot = {
        let state = node.config_state.lock().await;
        let mut config = state.config().clone();
        crate::protocol::config_redaction::redact_telemetry_headers(&mut config);
        LocalControlSnapshotPayload {
            node_id: hex::encode(node.id().as_bytes()),
            revision: state.revision(),
            config_hash: hex::encode(state.config_hash()),
            hostname: node.hostname.clone(),
            config,
        }
    };
    respond_json(stream, 200, &snapshot).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ApplyRequest {
    expected_revision: u64,
    config: serde_json::Value,
    #[serde(default)]
    plugin_command_approvals: Vec<PluginCommandApproval>,
}

pub(super) async fn apply(
    stream: &mut TcpStream,
    state: &MeshApi,
    body: &str,
) -> anyhow::Result<()> {
    let request: ApplyRequest = match serde_json::from_str(body) {
        Ok(request) => request,
        Err(_) => return respond_error(stream, 400, "Invalid runtime configuration request").await,
    };
    let raw_toml = toml::to_string(&request.config).ok();
    let mut config: MeshConfig = match serde_json::from_value(request.config) {
        Ok(config) => config,
        Err(_) => return respond_error(stream, 400, "Invalid runtime configuration").await,
    };
    let node = state.node().await;
    {
        let current = node.config_state.lock().await;
        if current.revision() != request.expected_revision {
            let revision = current.revision();
            drop(current);
            return respond_conflict(stream, revision).await;
        }
        restore_redacted_telemetry_headers(&mut config, &current.config().telemetry.headers);
        if let Some(error) =
            crate::mesh::runtime_config::plugin_command_approval::plugin_command_approval_error(
                &current.config().plugins,
                &config,
                &request.plugin_command_approvals,
            )
        {
            drop(current);
            return respond_error(stream, 400, &error).await;
        }
    }
    match node
        .apply_runtime_config(config, raw_toml, request.expected_revision)
        .await
    {
        Ok((result, current_revision, current_hash)) => {
            respond_result(stream, result, current_revision, current_hash).await
        }
        Err(error) => respond_error(stream, 400, &error.to_string()).await,
    }
}

async fn respond_result(
    stream: &mut TcpStream,
    result: ApplyResult,
    current_revision: u64,
    current_hash: [u8; 32],
) -> anyhow::Result<()> {
    match result {
        ApplyResult::RevisionConflict { current_revision } => {
            respond_conflict(stream, current_revision).await
        }
        ApplyResult::Applied {
            revision,
            hash,
            apply_mode,
            diagnostics,
        } => {
            respond_apply(
                stream,
                200,
                revision,
                hash,
                Some(apply_mode),
                None,
                diagnostics,
            )
            .await
        }
        ApplyResult::AppliedWithRestartRequired {
            revision,
            hash,
            diagnostics,
        } => {
            respond_apply(
                stream,
                200,
                revision,
                hash,
                Some(ConfigApplyMode::Staged),
                None,
                diagnostics,
            )
            .await
        }
        ApplyResult::PersistedWithRevisionTrackingError {
            revision,
            hash,
            error,
            diagnostics,
        } => {
            respond_apply(
                stream,
                500,
                revision,
                hash,
                Some(ConfigApplyMode::Staged),
                Some(error),
                diagnostics,
            )
            .await
        }
        ApplyResult::ValidationError { error, diagnostics } => {
            respond_apply(
                stream,
                422,
                current_revision,
                current_hash,
                None,
                Some(error),
                diagnostics,
            )
            .await
        }
        ApplyResult::PersistError(error) => respond_error(stream, 500, &error).await,
    }
}

async fn respond_conflict(stream: &mut TcpStream, revision: u64) -> anyhow::Result<()> {
    respond_json(
        stream,
        409,
        &serde_json::json!({
            "error": "runtime configuration revision changed",
            "current_revision": revision,
        }),
    )
    .await
}

async fn respond_apply(
    stream: &mut TcpStream,
    status: u16,
    revision: u64,
    hash: [u8; 32],
    mode: Option<ConfigApplyMode>,
    error: Option<String>,
    diagnostics: Vec<ConfigDiagnostic>,
) -> anyhow::Result<()> {
    let apply_mode = match mode {
        Some(ConfigApplyMode::Staged) => "staged",
        Some(ConfigApplyMode::Live) => "live",
        Some(ConfigApplyMode::Noop) => "noop",
        None => "unspecified",
    };
    respond_json(
        stream,
        status,
        &LocalControlApplyPayload {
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
    .await
}
