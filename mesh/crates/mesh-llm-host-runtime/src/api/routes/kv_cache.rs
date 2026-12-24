//! Loopback HTTP adapter for `mesh-llm kv-cache`.
//!
//! The operations themselves live in [`crate::runtime::kv_cache`]; this module
//! only turns the CLI's request bodies into them and renders the reply. The
//! plugin-facing runtime control RPC is the other adapter for the same
//! mechanism, so neither surface owns the eviction policy.

use serde::Deserialize;
use tokio::net::TcpStream;

use super::runtime::ensure_loopback_control_caller;
use crate::api::http::{respond_error, respond_json};
use crate::runtime::kv_cache::{
    KvCacheOperation, KvCacheOperationResult, execute_operation, normalize_model_identity,
    status_payload,
};
use crate::runtime::kv_disk_config::node_kv_disk_manager;

#[derive(Debug, Default, Deserialize)]
struct KvCachePruneRequest {
    target_bytes: Option<u64>,
    model_identity: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct KvCacheClearRequest {
    model_identity: Option<String>,
}

pub(super) async fn handle_status(stream: &mut TcpStream) -> anyhow::Result<()> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }
    match status_payload() {
        Ok(status) => respond_json(stream, 200, &status).await,
        Err(error) => respond_error(stream, 500, &error.to_string()).await,
    }
}

pub(super) async fn handle_prune(stream: &mut TcpStream, body: &str) -> anyhow::Result<()> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }
    let request = if body.trim().is_empty() {
        KvCachePruneRequest::default()
    } else {
        match serde_json::from_str::<KvCachePruneRequest>(body) {
            Ok(request) => request,
            Err(error) => return respond_error(stream, 400, &error.to_string()).await,
        }
    };
    let Some(manager) = node_kv_disk_manager() else {
        return respond_error(stream, 409, "disk prompt cache is not active").await;
    };
    let model_identity = match normalize_model_identity(request.model_identity) {
        Ok(identity) => identity,
        Err(error) => return respond_error(stream, 400, &error).await,
    };
    // budget_bytes == 0 means "no cap", so the 85%-of-budget default target
    // computes to 0 and a prune would remove every unpinned manifest. That is
    // a clear, which the CLI gates behind explicit confirmation.
    if request.target_bytes.is_none() && manager.limits().budget_bytes == 0 {
        return respond_error(
            stream,
            400,
            "prune requires target_bytes when the disk cache has no budget; \
             use the clear endpoint to remove every entry",
        )
        .await;
    }
    match execute_operation(KvCacheOperation::Prune {
        target_bytes: request.target_bytes,
        model_identity,
    })
    .await
    {
        Ok(result) => respond_operation(stream, result).await,
        Err(error) => respond_error(stream, 500, &error.to_string()).await,
    }
}

pub(super) async fn handle_clear(stream: &mut TcpStream, body: &str) -> anyhow::Result<()> {
    if !ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }
    let request = if body.trim().is_empty() {
        KvCacheClearRequest::default()
    } else {
        match serde_json::from_str::<KvCacheClearRequest>(body) {
            Ok(request) => request,
            Err(error) => return respond_error(stream, 400, &error.to_string()).await,
        }
    };
    if node_kv_disk_manager().is_none() {
        return respond_error(stream, 409, "disk prompt cache is not active").await;
    }
    let model_identity = match normalize_model_identity(request.model_identity) {
        Ok(identity) => identity,
        Err(error) => return respond_error(stream, 400, &error).await,
    };
    match execute_operation(KvCacheOperation::Clear { model_identity }).await {
        Ok(result) => respond_operation(stream, result).await,
        Err(error) => respond_error(stream, 500, &error.to_string()).await,
    }
}

async fn respond_operation(
    stream: &mut TcpStream,
    result: KvCacheOperationResult,
) -> anyhow::Result<()> {
    let status = serde_json::from_slice::<serde_json::Value>(&result.status_json)?;
    respond_json(
        stream,
        200,
        &serde_json::json!({
            "freed_bytes": result.freed_bytes.unwrap_or(0),
            "status": status,
        }),
    )
    .await
}
