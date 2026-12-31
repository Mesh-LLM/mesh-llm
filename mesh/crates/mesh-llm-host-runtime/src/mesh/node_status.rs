//! Local node status for the authenticated management endpoint.
use super::Node;
use mesh_llm_system::host_metrics::{
    GpuMetricsSample as GpuMetrics, HostMetricsSample as HostMetrics,
};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const HARDWARE_SAMPLE_TTL: Duration = Duration::from_secs(1);
/// Timeout for the blocking hardware probe. A stalled filesystem mount or slow
/// NVML initialization must not hold up a status response.
const HARDWARE_PROBE_TIMEOUT: Duration = Duration::from_secs(1);

pub(crate) struct StatusHardwareSample {
    sampled_at: Instant,
    host: HostMetrics,
    gpus: Vec<GpuMetrics>,
}

pub(crate) async fn collect_node_status(node: &Node) -> anyhow::Result<serde_json::Value> {
    let process_start_unix_ms = crate::mesh::node::process_start_unix_ms();
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;

    let role = node.role().await;
    let role_str = match role {
        crate::mesh::NodeRole::Worker => "Worker",
        crate::mesh::NodeRole::Host { .. } => "Host",
        crate::mesh::NodeRole::Client => "Client",
    };

    let activity_state = match node.activity_policy_guard.effective_state() {
        crate::runtime::activity_policy::ActivityPolicyState::Accepting => "accepting",
        crate::runtime::activity_policy::ActivityPolicyState::AcceptingDeprioritized => {
            "accepting_deprioritized"
        }
        crate::runtime::activity_policy::ActivityPolicyState::RemotePaused => "remote_paused",
        crate::runtime::activity_policy::ActivityPolicyState::AllPaused => "all_paused",
    };

    let mut serving = node.hosted_models().await;
    crate::models::append_external_inference_models(
        &mut serving,
        &node.plugin_inference_models().await,
    );
    let inflight = node.inflight_requests.load(Ordering::Relaxed);
    let (host, gpus) = status_hardware_metrics(node).await?;
    let gpu_samples = (!gpus.is_empty()).then_some(gpus);
    Ok(serde_json::json!({
        "node_id": hex::encode(node.endpoint.id().as_bytes()),
        "observed_at_unix_ms": now_ms,
        "process_start_unix_ms": process_start_unix_ms,
        "hostname": node.hostname,
        "version": env!("CARGO_PKG_VERSION"),
        "host": host,
        "gpus": gpu_samples,
        "runtime": {
            "serving_models": serving,
            "inflight_requests": inflight,
            "activity_state": activity_state,
            "role": role_str,
        },
    }))
}

async fn status_hardware_metrics(
    node: &Node,
) -> anyhow::Result<(Option<HostMetrics>, Vec<GpuMetrics>)> {
    let state_dir = node.identity_state_dir.clone();
    sample_hardware(node, HARDWARE_PROBE_TIMEOUT, move || {
        let state_path = state_dir.or_else(|| {
            let config = mesh_llm_config::config_path(None).ok()?;
            config.parent().map(std::path::Path::to_owned)
        });
        collect_host_and_gpu_metrics(state_path.as_deref(), &crate::models::catalog::models_dir())
    })
    .await
}

async fn sample_hardware(
    node: &Node,
    deadline: Duration,
    probe: impl FnOnce() -> (HostMetrics, Vec<GpuMetrics>) + Send + 'static,
) -> anyhow::Result<(Option<HostMetrics>, Vec<GpuMetrics>)> {
    // The deadline includes contention. The probe owns the guard even
    // if every reader times out, so only one probe per node can be in flight.
    let sample = async {
        let mut cache = node.status_hardware_sample.clone().lock_owned().await;
        if let Some(s) = cache.as_ref()
            && s.sampled_at.elapsed() < HARDWARE_SAMPLE_TTL
        {
            return Ok((Some(s.host.clone()), s.gpus.clone()));
        }
        // Tokio waits for started blocking tasks at shutdown. A stalled filesystem
        // or driver must not keep the runtime alive after the last reader leaves.
        let (send, receive) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("node-status-probe".into())
            .spawn(move || {
                // A slow GPU query must not extend the lifetime of earlier host readings.
                let sampled_at = Instant::now();
                let (host, gpus) = probe();
                *cache = Some(StatusHardwareSample {
                    sampled_at,
                    host: host.clone(),
                    gpus: gpus.clone(),
                });
                let _ = send.send((host, gpus));
            })?;
        let (host, gpus) = receive.await?;
        Ok((Some(host), gpus))
    };
    tokio::time::timeout(deadline, sample)
        .await
        .unwrap_or_else(|_| Ok((None, Vec::new())))
}

fn collect_host_and_gpu_metrics(
    state_path: Option<&std::path::Path>,
    models_path: &std::path::Path,
) -> (HostMetrics, Vec<GpuMetrics>) {
    let host_sample = mesh_llm_system::host_metrics::sample_host_metrics(state_path, models_path);
    let gpu_samples = mesh_llm_system::host_metrics::sample_gpu_metrics();

    (host_sample, gpu_samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn status_only_lists_models_ready_to_serve() {
        let node = Node::new_for_tests(crate::mesh::NodeRole::Worker)
            .await
            .unwrap();
        node.set_serving_models(vec!["model-a".to_string()]).await;
        let before = collect_node_status(&node).await.unwrap();
        assert_eq!(before["runtime"]["serving_models"], serde_json::json!([]));
        node.set_hosted_models(vec!["model-a".to_string()]).await;
        let after = collect_node_status(&node).await.unwrap();
        assert_eq!(
            after["runtime"]["serving_models"],
            serde_json::json!(["model-a"])
        );
    }

    #[test]
    fn an_abandoned_probe_does_not_hold_runtime_shutdown_open() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (release, gate) = std::sync::mpsc::channel();
        let (finished, done) = std::sync::mpsc::channel();
        runtime.block_on(async {
            let node = Node::new_for_tests(crate::mesh::NodeRole::Worker)
                .await
                .unwrap();
            let (started, ready) = tokio::sync::oneshot::channel();
            let read = sample_hardware(&node, Duration::from_secs(60), move || {
                started.send(()).unwrap();
                // Bound a regression even if dropping the runtime waits for this thread.
                let released = gate.recv_timeout(Duration::from_secs(15)).is_ok();
                let _ = finished.send(released);
                (HostMetrics::default(), vec![])
            });
            tokio::select! {
                result = read => panic!("probe finished before release: {result:?}"),
                result = ready => result.unwrap(),
            }
        });

        // The reader is gone. The runtime must be able to exit before the probe does.
        drop(runtime);
        release.send(()).expect("runtime waited for the probe");
        assert!(done.recv_timeout(Duration::from_secs(15)).unwrap());
    }

    #[tokio::test]
    async fn timed_out_readers_share_one_stalled_probe() {
        let node = Node::new_for_tests(crate::mesh::NodeRole::Worker)
            .await
            .unwrap();
        let (release, gate) = std::sync::mpsc::channel();
        let (started, ready) = tokio::sync::oneshot::channel();
        let first = sample_hardware(&node, Duration::from_millis(100), move || {
            let _ = started.send(());
            gate.recv_timeout(Duration::from_secs(15)).unwrap();
            (HostMetrics::default(), vec![])
        });
        let second = async {
            ready.await.unwrap();
            sample_hardware(&node, Duration::from_millis(150), || {
                panic!("duplicate probe")
            })
            .await
        };
        let (a, b) = tokio::join!(first, second);
        let before_release = Instant::now();
        release.send(()).unwrap();
        assert!(a.unwrap().0.is_none());
        assert!(b.unwrap().0.is_none());
        // The blocked part of the probe must count against the cache lifetime.
        {
            let cache = node.status_hardware_sample.lock().await;
            assert!(
                cache.as_ref().unwrap().sampled_at <= before_release,
                "probe completion reset the cache lifetime"
            );
        }
        let recovered = sample_hardware(&node, Duration::from_secs(5), || panic!("lost sample"))
            .await
            .unwrap();
        assert!(recovered.0.is_some());
    }
}
