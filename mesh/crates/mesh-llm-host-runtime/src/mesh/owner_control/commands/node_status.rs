use crate::mesh::Node;
use crate::proto::node::{
    FilesystemMetrics, GpuMetrics, HostMetrics, NodeStatus, OwnerControlEnvelope,
    OwnerControlGetStatusRequest, OwnerControlGetStatusResponse, OwnerControlResponse,
    OwnerControlWatchAccepted, OwnerControlWatchStatusRequest, OwnerControlWatchStatusResponse,
    RuntimeSummary, UsageCounters,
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
    let status = collect_node_status(node, 1).await;
    OwnerControlEnvelope {
        r#gen: NODE_PROTOCOL_GENERATION,
        handshake: None,
        request: None,
        response: Some(OwnerControlResponse {
            request_id,
            get_status: Some(OwnerControlGetStatusResponse { status: Some(status) }),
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
        request.interval_ms.clamp(MIN_STATUS_INTERVAL_MS, MAX_STATUS_INTERVAL_MS)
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
    node.send_owner_control_envelope(send, accepted_envelope).await?;

    let mut sequence: u64 = 1;
    loop {
        let status = collect_node_status(node, sequence).await;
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
        node.send_owner_control_envelope(send, update_envelope).await?;

        let sleep = tokio::time::sleep(interval);
        tokio::pin!(sleep);
        tokio::select! {
            _ = &mut sleep => {}
            result = read_len_prefixed(recv) => {
                let _ = result;
                break;
            }
        }
    }
    Ok(())
}

pub(crate) async fn collect_node_status(node: &Node, sequence: u64) -> NodeStatus {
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

    let usage = UsageCounters {
        requests: node.usage_requests.load(Ordering::Relaxed),
        input_tokens: node.usage_input_tokens.load(Ordering::Relaxed),
        output_tokens: node.usage_output_tokens.load(Ordering::Relaxed),
    };

    let (host_metrics, gpu_metrics) = collect_host_and_gpu_metrics();

    // ownership is an identity type; leave None for now — future PR can wire the conversion
    NodeStatus {
        node_id: node.endpoint.id().as_bytes().to_vec(),
        sequence,
        observed_at_unix_ms: now_ms,
        process_start_unix_ms: crate::mesh::node::process_start_unix_ms(),
        interval_ms: 0,
        ownership: None,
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
        usage: Some(usage),
    }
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
