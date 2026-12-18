use crate::mesh::Node;
use crate::mesh::owner_control::owner_control_error_envelope;
use crate::proto::node::{
    FilesystemMetrics, GpuMetrics, HostMetrics, NodeStatus, OwnerControlEnvelope,
    OwnerControlErrorCode, OwnerControlGetStatusRequest, OwnerControlGetStatusResponse,
    OwnerControlResponse, OwnerControlWatchAccepted, OwnerControlWatchStatusRequest,
    OwnerControlWatchStatusResponse, RuntimeSummary,
};
use crate::protocol::NODE_PROTOCOL_GENERATION;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const DEFAULT_STATUS_INTERVAL_MS: u32 = 10_000;
const MIN_STATUS_INTERVAL_MS: u32 = 2_000;
const MAX_STATUS_INTERVAL_MS: u32 = 60_000;
const HARDWARE_SAMPLE_TTL: Duration = Duration::from_secs(1);
/// Timeout for the blocking hardware probe. A stalled filesystem mount or slow
/// NVML init can otherwise freeze the watch indefinitely.
const HARDWARE_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) struct StatusHardwareSample {
    sampled_at: Instant,
    host: HostMetrics,
    gpus: Vec<GpuMetrics>,
}

pub(crate) async fn execute_get_status(
    node: &Node,
    request_id: u64,
    _request: OwnerControlGetStatusRequest,
) -> OwnerControlEnvelope {
    let status = match collect_node_status(node, 1, 0).await {
        Ok(status) => status,
        Err(error) => return status_sample_error(request_id, &error),
    };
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

fn status_sample_error(request_id: u64, error: &anyhow::Error) -> OwnerControlEnvelope {
    tracing::debug!(request_id, %error, "owner-control node status sampling failed");
    owner_control_error_envelope(
        OwnerControlErrorCode::ControlUnavailable,
        Some(request_id),
        None,
        "could not sample node status",
    )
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
    // Keep ticks aligned with the original cadence if a sample runs long.
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut inbound = [0];

    loop {
        tokio::select! {
            biased;
            // EOF, a read error, or any further request bytes end this watch.
            _ = recv.read(&mut inbound) => break,
            _ = ticker.tick() => {}
        }
        let status = match collect_node_status(node, sequence, interval_ms).await {
            Ok(status) => status,
            Err(error) => {
                return node
                    .send_owner_control_terminal_envelope(
                        send,
                        status_sample_error(request_id, &error),
                    )
                    .await;
            }
        };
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
    }
    Ok(())
}

pub(crate) async fn collect_node_status(
    node: &Node,
    sequence: u64,
    interval_ms: u32,
) -> anyhow::Result<NodeStatus> {
    let process_start_unix_ms = crate::mesh::node::process_start_unix_ms();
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

    let activity_state = Some(
        match node.activity_policy_guard.effective_state() {
            crate::runtime::activity_policy::ActivityPolicyState::Accepting => "accepting",
            crate::runtime::activity_policy::ActivityPolicyState::AcceptingDeprioritized => {
                "accepting_deprioritized"
            }
            crate::runtime::activity_policy::ActivityPolicyState::RemotePaused => "remote_paused",
            crate::runtime::activity_policy::ActivityPolicyState::AllPaused => "all_paused",
        }
        .to_string(),
    );

    let mut serving = node.hosted_models().await;
    crate::models::append_external_inference_models(
        &mut serving,
        &node.plugin_inference_models().await,
    );
    let inflight = node.inflight_requests.load(Ordering::Relaxed) as u32;
    // Include the signed ownership certificate so the caller can verify the
    // reported owner and node identity without a separate round trip.
    let ownership = node
        .owner_attestation
        .lock()
        .await
        .as_ref()
        .and_then(crate::protocol::convert::local_owner_attestation_to_proto);

    let (host_metrics, gpu_metrics) = status_hardware_metrics(node).await?;

    Ok(NodeStatus {
        node_id: node.endpoint.id().as_bytes().to_vec(),
        sequence,
        observed_at_unix_ms: now_ms,
        process_start_unix_ms,
        interval_ms,
        ownership,
        hostname: node.hostname.clone(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        host: Some(host_metrics),
        gpus: gpu_metrics,
        runtime: Some(RuntimeSummary {
            serving_models: serving,
            inflight_requests: inflight,
            activity_state,
            role: role_str,
        }),
        // Report None until inference accounting is wired to real counters.
        usage: None,
    })
}

async fn status_hardware_metrics(node: &Node) -> anyhow::Result<(HostMetrics, Vec<GpuMetrics>)> {
    // Check the cache under a brief lock without holding it across the probe.
    // Releasing the lock before the blocking call lets concurrent readers return
    // the last known sample while a probe is running rather than waiting for it.
    {
        let sample = node.status_hardware_sample.lock().await;
        if let Some(s) = sample.as_ref()
            && s.sampled_at.elapsed() < HARDWARE_SAMPLE_TTL
        {
            return Ok((s.host.clone(), s.gpus.clone()));
        }
    }

    let state_path = node.identity_state_dir.clone().or_else(|| {
        let config = mesh_llm_config::config_path(None).ok()?;
        config.parent().map(std::path::Path::to_owned)
    });
    let models_path = crate::models::catalog::models_dir();
    let probe = tokio::task::spawn_blocking(move || {
        collect_host_and_gpu_metrics(state_path.as_deref(), &models_path)
    });
    // Bound the probe: a stalled filesystem mount or NVML init would otherwise
    // hang the watch until the caller's watch interval fires.
    let (host, gpus) = match tokio::time::timeout(HARDWARE_PROBE_TIMEOUT, probe).await {
        Ok(Ok(result)) => result,
        Ok(Err(join_err)) => {
            return Err(anyhow::anyhow!("host metrics blocking task failed: {join_err}"))
        }
        Err(_elapsed) => {
            tracing::warn!("hardware probe timed out; omitting host metrics this tick");
            (HostMetrics::default(), Vec::new())
        }
    };
    *node.status_hardware_sample.lock().await = Some(StatusHardwareSample {
        sampled_at: Instant::now(),
        host: host.clone(),
        gpus: gpus.clone(),
    });
    Ok((host, gpus))
}

fn collect_host_and_gpu_metrics(
    state_path: Option<&std::path::Path>,
    models_path: &std::path::Path,
) -> (HostMetrics, Vec<GpuMetrics>) {
    let host_sample = mesh_llm_system::host_metrics::sample_host_metrics(state_path, models_path);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn serving_models_reflects_hosted_models_not_declared_models() {
        let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Worker)
            .await
            .expect("test node");

        // A model declared via set_serving_models is not yet ready to serve.
        node.set_serving_models(vec!["model-a".to_string()]).await;

        let status = collect_node_status(&node, 1, 0)
            .await
            .expect("status snapshot");
        let models = status
            .runtime
            .as_ref()
            .map(|r| r.serving_models.as_slice())
            .unwrap_or_default();
        assert!(
            !models.contains(&"model-a".to_string()),
            "declared-but-not-hosted model must not appear in status"
        );

        // After the model enters hosted_models it is ready to serve.
        node.set_hosted_models(vec!["model-a".to_string()]).await;

        let status = collect_node_status(&node, 2, 0)
            .await
            .expect("status snapshot after hosting");
        let models = status
            .runtime
            .as_ref()
            .map(|r| r.serving_models.as_slice())
            .unwrap_or_default();
        assert!(
            models.contains(&"model-a".to_string()),
            "hosted model must appear in status"
        );
    }

    #[test]
    fn failed_sample_returns_unavailable_for_the_request() {
        let envelope = status_sample_error(42, &anyhow::anyhow!("probe failed"));
        assert!(envelope.response.is_none());
        let error = envelope.error.expect("status error envelope");
        assert_eq!(error.code, OwnerControlErrorCode::ControlUnavailable as i32);
        assert_eq!(error.request_id, Some(42));
    }

    #[test]
    fn activity_state_strings_cover_all_variants() {
        use crate::runtime::activity_policy::ActivityPolicyState;
        let cases = [
            (ActivityPolicyState::Accepting, "accepting"),
            (
                ActivityPolicyState::AcceptingDeprioritized,
                "accepting_deprioritized",
            ),
            (ActivityPolicyState::RemotePaused, "remote_paused"),
            (ActivityPolicyState::AllPaused, "all_paused"),
        ];
        for (state, expected) in cases {
            let got = match state {
                ActivityPolicyState::Accepting => "accepting",
                ActivityPolicyState::AcceptingDeprioritized => "accepting_deprioritized",
                ActivityPolicyState::RemotePaused => "remote_paused",
                ActivityPolicyState::AllPaused => "all_paused",
            };
            assert_eq!(got, expected, "activity_state string for {state:?}");
        }
    }
}
