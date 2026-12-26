//! HTTP handlers and JSON mapping for node-status routes (spec #3246-B2+B3).
//!
//! GET  /api/runtime/node-status       — local node snapshot
//! POST /api/runtime/control/fleet-status — remote fleet node via owner-control

use crate::api::MeshApi;
use crate::api::http::{respond_error, respond_json};
use tokio::net::TcpStream;

pub(super) async fn handle_node_status(
    stream: &mut TcpStream,
    state: &MeshApi,
) -> anyhow::Result<()> {
    if !super::ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }
    let node = state.node().await;
    match node.collect_status(1).await {
        Ok(status) => respond_json(stream, 200, &node_status_payload(status)).await,
        Err(error) => {
            super::respond_control_error(stream, super::control_error_from_anyhow(error)).await
        }
    }
}

pub(super) async fn handle_fleet_status(
    stream: &mut TcpStream,
    state: &MeshApi,
    body: &str,
) -> anyhow::Result<()> {
    if !super::ensure_loopback_control_caller(stream).await? {
        return Ok(());
    }
    let request: super::ControlEndpointRequest = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(_) => return respond_error(stream, 400, "Invalid JSON body").await,
    };
    let endpoint = match super::required_control_endpoint(request.endpoint) {
        Ok(ep) => ep,
        Err(error) => return super::respond_control_error(stream, error).await,
    };
    match super::connect_owner_control_client(state, &endpoint).await {
        Ok(client) => {
            let result = client.get_status().await;
            client.close().await;
            match result {
                Ok(status) => respond_json(stream, 200, &node_status_payload(status)).await,
                Err(error) => {
                    super::respond_control_error(stream, super::control_error_from_client(error))
                        .await
                }
            }
        }
        Err(error) => super::respond_control_error(stream, error).await,
    }
}

pub(super) fn node_status_payload(s: crate::proto::node::NodeStatus) -> serde_json::Value {
    let host = s.host.map(|h| {
        serde_json::json!({
            "cpu_logical_count": h.cpu_logical_count,
            "cpu_utilization": h.cpu_utilization,
            "memory_limit_bytes": h.memory_limit_bytes,
            "memory_used_bytes": h.memory_used_bytes,
            "filesystems": h.filesystems.into_iter().map(|fs| serde_json::json!({
                "role": fs.role,
                "limit_bytes": fs.limit_bytes,
                "used_bytes": fs.used_bytes,
            })).collect::<Vec<_>>(),
        })
    });
    let gpus: Vec<serde_json::Value> = s
        .gpus
        .into_iter()
        .map(|g| {
            serde_json::json!({
                "index": g.index,
                "name": g.name,
                "vendor": g.vendor,
                "memory_limit_bytes": g.memory_limit_bytes,
                "memory_used_bytes": g.memory_used_bytes,
                "utilization": g.utilization,
                "power_watts": g.power_watts,
                "temperature_celsius": g.temperature_celsius,
            })
        })
        .collect();
    let runtime = s.runtime.map(|r| {
        serde_json::json!({
            "serving_models": r.serving_models,
            "inflight_requests": r.inflight_requests,
            "activity_state": r.activity_state,
            "role": r.role,
        })
    });
    let usage = s.usage.map(|u| {
        serde_json::json!({
            "requests": u.requests,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
        })
    });
    serde_json::json!({
        "node_id": hex::encode(&s.node_id),
        "sequence": s.sequence,
        "observed_at_unix_ms": s.observed_at_unix_ms,
        "process_start_unix_ms": s.process_start_unix_ms,
        "interval_ms": s.interval_ms,
        "ownership": s.ownership.as_ref().map(crate::crypto::proto_signed_node_ownership_to_local),
        "hostname": s.hostname,
        "version": s.version,
        "host": host,
        "gpus": gpus,
        "runtime": runtime,
        "usage": usage,
    })
}
