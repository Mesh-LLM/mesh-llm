use crate::mesh::Node;
use crate::proto::node::{
    FilesystemMetrics, GpuMetrics, HostMetrics, NodeStatus, OwnerControlEnvelope,
    OwnerControlGetStatusRequest, OwnerControlGetStatusResponse, OwnerControlResponse,
    OwnerControlWatchAccepted, OwnerControlWatchStatusRequest, OwnerControlWatchStatusResponse,
    RuntimeSummary,
};
use crate::protocol::{NODE_PROTOCOL_GENERATION, read_len_prefixed};
use std::sync::atomic::Ordering;

const DEFAULT_STATUS_INTERVAL_MS: u32 = 10_000;
const MIN_STATUS_INTERVAL_MS: u32 = 2_000;
const MAX_STATUS_INTERVAL_MS: u32 = 60_000;

pub(crate) async fn execute_get_status(
    node: &Node,
    request_id: u64,
    _request: OwnerControlGetStatusRequest,
) -> OwnerControlEnvelope {
    let status = collect_node_status(node, 1, 0).await.unwrap_or_else(|_| {
        // Return a minimal status on probe failure rather than dropping the frame.
        NodeStatus {
            node_id: node.endpoint.id().as_bytes().to_vec(),
            sequence: 1,
            observed_at_unix_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
            process_start_unix_ms: crate::mesh::node::process_start_unix_ms(),
            interval_ms: 0,
            ownership: None,
            hostname: node.hostname.clone(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            host: None,
            gpus: Vec::new(),
            runtime: None,
            usage: None,
        }
    });
    OwnerControlEnvelope {
        r#gen: NODE_PROTOCOL_GENERATION,
        handshake: None,
        request: None,
        response: Some(OwnerControlResponse {
            request_id,
            get_status: Some(OwnerControlGetStatusResponse {
                status: Some(status),
            }),
            ..Default::default()
        }),
        error: None,
    }
}

pub(crate) async fn execute_watch_status(
    node: &Node,
    send: &mut iroh::endpoint::SendStream,
    recv: &mut iroh::endpoint::RecvStream,
    request_id: u64,
    request: OwnerControlWatchStatusRequest,
) -> anyhow::Result<()> {
    let interval_ms = if request.interval_ms == 0 {
        DEFAULT_STATUS_INTERVAL_MS
    } else {
        request
            .interval_ms
            .clamp(MIN_STATUS_INTERVAL_MS, MAX_STATUS_INTERVAL_MS)
    };
    let interval = std::time::Duration::from_millis(u64::from(interval_ms));

    let accepted_envelope = OwnerControlEnvelope {
        r#gen: NODE_PROTOCOL_GENERATION,
        handshake: None,
        request: None,
        response: Some(OwnerControlResponse {
            request_id,
            watch_status: Some(OwnerControlWatchStatusResponse {
                accepted: Some(OwnerControlWatchAccepted {
                    target_node_id: node.endpoint.id().as_bytes().to_vec(),
                }),
                update: None,
            }),
            ..Default::default()
        }),
        error: None,
    };
    node.send_owner_control_envelope(send, accepted_envelope)
        .await?;

    let mut sequence: u64 = 1;
    // Use a fixed-cadence interval timer to avoid wall-clock drift.
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume the first immediate tick.
    ticker.tick().await;

    loop {
        // Collect status; on blocking-task failure propagate via the existing error path.
        let status = collect_node_status(node, sequence, interval_ms).await?;
        sequence += 1;
        let update_envelope = OwnerControlEnvelope {
            r#gen: NODE_PROTOCOL_GENERATION,
            handshake: None,
            request: None,
            response: Some(OwnerControlResponse {
                request_id,
                watch_status: Some(OwnerControlWatchStatusResponse {
                    accepted: None,
                    update: Some(status),
                }),
                ..Default::default()
            }),
            error: None,
        };
        node.send_owner_control_envelope(send, update_envelope)
            .await?;

        tokio::select! {
            _ = ticker.tick() => {}
            result = read_len_prefixed(recv) => {
                let _ = result;
                break;
            }
        }
    }
    Ok(())
}

pub(crate) async fn collect_node_status(
    node: &Node,
    sequence: u64,
    interval_ms: u32,
) -> anyhow::Result<NodeStatus> {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;

    let role = node.role.lock().await.clone();
    let role_str = match role {
        crate::mesh::NodeRole::Worker => Some("Worker".to_string()),
        crate::mesh::NodeRole::Host { .. } => Some("Host".to_string()),
        crate::mesh::NodeRole::Client => Some("Client".to_string()),
    };

    let serving = node.serving_models.lock().await.clone();
    let inflight = node.inflight_requests.load(Ordering::Relaxed) as u32;
    // Include the signed ownership certificate so the caller can verify the
    // reported owner and node identity without a separate round trip.
    let ownership = node
        .owner_attestation
        .lock()
        .await
        .clone()
        .and_then(|id| identity_ownership_to_proto(&id));

    let (host_metrics, gpu_metrics) = tokio::task::spawn_blocking(collect_host_and_gpu_metrics)
        .await
        .map_err(|e| anyhow::anyhow!("host metrics blocking task failed: {e}"))?;

    Ok(NodeStatus {
        node_id: node.endpoint.id().as_bytes().to_vec(),
        sequence,
        observed_at_unix_ms: now_ms,
        process_start_unix_ms: crate::mesh::node::process_start_unix_ms(),
        interval_ms,
        ownership,
        hostname: node.hostname.clone(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        host: Some(host_metrics),
        gpus: gpu_metrics,
        runtime: Some(RuntimeSummary {
            serving_models: serving,
            inflight_requests: inflight,
            activity_state: None,
            role: role_str,
        }),
        // Report None until inference accounting is wired to real counters.
        usage: None,
    })
}

/// Convert an identity-crate `SignedNodeOwnership` (with hex-encoded binary
/// fields) into the equivalent proto message used on the wire.  Returns `None`
/// if any hex field is malformed so that a decode failure degrades gracefully
/// instead of panicking.
fn identity_ownership_to_proto(
    id: &mesh_llm_identity::SignedNodeOwnership,
) -> Option<crate::proto::node::SignedNodeOwnership> {
    let owner_sign_public_key = hex::decode(&id.claim.owner_sign_public_key).ok()?;
    let node_endpoint_id = hex::decode(&id.claim.node_endpoint_id).ok()?;
    let signature = hex::decode(&id.signature).ok()?;
    Some(crate::proto::node::SignedNodeOwnership {
        version: id.claim.version,
        cert_id: id.claim.cert_id.clone(),
        owner_id: id.claim.owner_id.clone(),
        owner_sign_public_key,
        node_endpoint_id,
        issued_at_unix_ms: id.claim.issued_at_unix_ms,
        expires_at_unix_ms: id.claim.expires_at_unix_ms,
        node_label: id.claim.node_label.clone(),
        hostname_hint: id.claim.hostname_hint.clone(),
        signature,
    })
}

fn collect_host_and_gpu_metrics() -> (HostMetrics, Vec<GpuMetrics>) {
    let host_sample = mesh_llm_system::host_metrics::sample_host_metrics();
    let gpu_samples = mesh_llm_system::host_metrics::sample_gpu_metrics();

    let host = HostMetrics {
        cpu_logical_count: host_sample.cpu_logical_count,
        cpu_utilization: host_sample.cpu_utilization,
        memory_limit_bytes: host_sample.memory_limit_bytes,
        memory_used_bytes: host_sample.memory_used_bytes,
        filesystems: host_sample
            .filesystems
            .into_iter()
            .map(|fs| FilesystemMetrics {
                role: fs.role,
                limit_bytes: fs.limit_bytes,
                used_bytes: fs.used_bytes,
            })
            .collect(),
    };

    let gpus = gpu_samples
        .into_iter()
        .map(|g| GpuMetrics {
            index: g.index,
            name: g.name,
            vendor: g.vendor,
            memory_limit_bytes: g.memory_limit_bytes,
            memory_used_bytes: g.memory_used_bytes,
            utilization: g.utilization,
            power_watts: g.power_watts,
            temperature_celsius: g.temperature_celsius,
        })
        .collect();

    (host, gpus)
}
