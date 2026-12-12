use super::{
    InferenceEndpointRoute, PluginCapabilityProvider, PluginEndpointSummary, PluginManager,
    PluginSummary, endpoint_kind_name, endpoint_transport_kind_name, plugin_manifest_overview,
    proto,
};
use anyhow::Result;
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use url::Url;

pub(super) const HEALTH_CHECK_INTERVAL_SECS: u64 = 15;
const ENDPOINT_STARTUP_GRACE_SECS: u64 = 30;
const ENDPOINT_FAILURE_THRESHOLD: u32 = 2;

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct EndpointHealthRecord {
    pub(super) state: String,
    pub(super) available: bool,
    pub(super) detail: Option<String>,
    pub(super) models: Vec<String>,
    /// Sizes the endpoint's `/v1/models` entries state as `parameter_count_b`,
    /// by model id; the host has no weights of its own to measure them from.
    pub(super) parameter_counts_b: BTreeMap<String, f64>,
}

#[derive(Clone, Debug)]
pub(super) struct EndpointHealthState {
    record: EndpointHealthRecord,
    first_checked_at: Instant,
    consecutive_failures: u32,
}

impl PluginManager {
    pub(super) async fn refresh_plugin_endpoints(&self, plugin_name: &str) -> Result<()> {
        let (summary, observed_generation) =
            if let Some(plugin) = self.inner.plugins.get(plugin_name) {
                let generation = plugin.current_generation().await;
                (plugin.summary().await, generation)
            } else if let Some(summary) = self.inner.inactive.get(plugin_name) {
                (summary.clone(), None)
            } else {
                self.clear_plugin_endpoint_health(plugin_name).await;
                self.inner.observed_models.clear_plugin(plugin_name);
                return Ok(());
            };
        self.publish_plugin_summary(&summary);

        let manifest = if let Some(plugin) = self.inner.plugins.get(plugin_name) {
            plugin.manifest_snapshot().await
        } else {
            self.manifest(plugin_name).await.ok().flatten()
        };
        let Some(manifest) = manifest else {
            if let Some(plugin) = self.inner.plugins.get(plugin_name) {
                if !plugin
                    .sync_observed_models_if_generation(
                        observed_generation,
                        std::collections::BTreeSet::new(),
                    )
                    .await
                {
                    return Ok(());
                }
            } else {
                self.inner.observed_models.clear_plugin(plugin_name);
            }
            self.clear_plugin_endpoint_health(plugin_name).await;
            self.publish_plugin_summary(&summary);
            self.publish_plugin_providers(plugin_name, Vec::new());
            return Ok(());
        };

        let now = Instant::now();
        let prefix = format!("{plugin_name}:");
        let previous = self
            .inner
            .endpoint_health
            .lock()
            .await
            .iter()
            .filter_map(|(key, value)| {
                key.strip_prefix(&prefix)
                    .map(|endpoint_id| (endpoint_id.to_string(), value.clone()))
            })
            .collect::<BTreeMap<_, _>>();
        let plugin_default = endpoint_record_from_plugin_status(&summary);
        let allowed_models = self
            .inner
            .plugins
            .get(plugin_name)
            .and_then(|plugin| plugin.endpoint_models());
        let mut providers = manifest
            .capabilities
            .iter()
            .map(|capability| PluginCapabilityProvider {
                capability: capability.clone(),
                plugin_name: summary.name.clone(),
                plugin_status: summary.status.clone(),
                endpoint_id: None,
                available: plugin_default.available,
                detail: plugin_default.detail.clone(),
            })
            .collect::<Vec<_>>();
        let mut endpoint_states = BTreeMap::new();
        let mut endpoint_summaries = Vec::new();
        for endpoint in &manifest.endpoints {
            let key = endpoint.endpoint_id.clone();
            let health = endpoint_health_for_summary(
                &summary,
                endpoint,
                allowed_models,
                previous.get(&key),
                now,
            )
            .await;
            for capability in endpoint_declared_capabilities(endpoint) {
                providers.push(PluginCapabilityProvider {
                    capability,
                    plugin_name: summary.name.clone(),
                    plugin_status: summary.status.clone(),
                    endpoint_id: Some(endpoint.endpoint_id.clone()),
                    available: health.record.available,
                    detail: health.record.detail.clone(),
                });
            }
            endpoint_summaries.push(PluginEndpointSummary {
                plugin_name: summary.name.clone(),
                plugin_status: summary.status.clone(),
                endpoint_id: endpoint.endpoint_id.clone(),
                state: health.record.state.clone(),
                available: health.record.available,
                kind: endpoint_kind_name(endpoint.kind).to_string(),
                transport_kind: endpoint_transport_kind_name(endpoint.transport_kind).to_string(),
                protocol: endpoint.protocol.clone(),
                address: endpoint.address.clone(),
                args: endpoint.args.clone(),
                namespace: endpoint.namespace.clone(),
                supports_streaming: endpoint.supports_streaming,
                managed_by_plugin: endpoint.managed_by_plugin,
                detail: health.record.detail.clone(),
                models: health.record.models.clone(),
            });
            endpoint_states.insert(endpoint_key(plugin_name, &key), health);
        }

        let ready_models =
            super::inference_observation::plugin_endpoint::ready_models_for_endpoints(
                &endpoint_summaries,
            );
        if self
            .inner
            .shutting_down
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Ok(());
        }
        if let Some(plugin) = self.inner.plugins.get(plugin_name)
            && plugin.current_generation().await != observed_generation
        {
            return Ok(());
        }
        self.clear_plugin_endpoint_health(plugin_name).await;
        self.publish_plugin_summary(&summary);
        self.publish_plugin_manifest(plugin_name, Some(plugin_manifest_overview(&manifest)));
        self.publish_plugin_providers(plugin_name, providers);
        for endpoint_summary in endpoint_summaries {
            self.plugin_endpoint_producer(plugin_name, &endpoint_summary.endpoint_id)
                .publish_plugin_endpoint(endpoint_summary);
        }

        let mut registry = self.inner.endpoint_health.lock().await;
        registry.extend(endpoint_states);
        drop(registry);
        if let Some(plugin) = self.inner.plugins.get(plugin_name) {
            plugin
                .sync_observed_models_if_generation(observed_generation, ready_models)
                .await;
        } else {
            self.inner
                .observed_models
                .sync_plugin_models(plugin_name, ready_models);
        }
        Ok(())
    }

    async fn clear_plugin_endpoint_health(&self, plugin_name: &str) {
        let mut registry = self.inner.endpoint_health.lock().await;
        registry.retain(|key, _| !key.starts_with(&format!("{plugin_name}:")));
        drop(registry);
        self.plugin_summary_producer(plugin_name)
            .clear_plugin_reports(plugin_name);
    }

    pub async fn inference_endpoints(&self) -> Result<Vec<InferenceEndpointRoute>> {
        #[cfg(test)]
        {
            let mut endpoints = self.inner.test_inference_endpoints.lock().await.clone();
            endpoints.sort_by(|a, b| {
                a.plugin_name
                    .cmp(&b.plugin_name)
                    .then_with(|| a.endpoint_id.cmp(&b.endpoint_id))
            });
            if !endpoints.is_empty() {
                return Ok(endpoints);
            }
        }
        let endpoint_summaries = self.endpoints().await?;
        let mut endpoints = Vec::new();
        for endpoint in endpoint_summaries {
            if endpoint.kind != "inference" || !endpoint.available {
                continue;
            }
            let Some(address) = endpoint.address.clone() else {
                continue;
            };
            let observe_local_inference =
                super::inference_observation::plugin_endpoint::is_observable_inference_protocol(
                    endpoint.protocol.as_deref(),
                ) && super::inference_observation::plugin_endpoint::is_local_inference_endpoint(
                    &address,
                    endpoint.managed_by_plugin,
                );
            endpoints.push(InferenceEndpointRoute {
                plugin_name: endpoint.plugin_name,
                endpoint_id: endpoint.endpoint_id,
                protocol: endpoint.protocol,
                address,
                models: endpoint.models,
                observe_local_inference,
            });
        }
        Ok(endpoints)
    }

    /// The model sizes an endpoint's last probe found, by model id; empty when
    /// it stated none or the endpoint isn't known.
    pub async fn endpoint_parameter_counts_b(
        &self,
        plugin_name: &str,
        endpoint_id: &str,
    ) -> BTreeMap<String, f64> {
        self.inner
            .endpoint_health
            .lock()
            .await
            .get(&endpoint_key(plugin_name, endpoint_id))
            .map(|state| state.record.parameter_counts_b.clone())
            .unwrap_or_default()
    }

    /// Records sizes for an endpoint set with `set_test_inference_endpoints`,
    /// which bypasses the probe that would find them.
    #[cfg(test)]
    pub async fn set_test_endpoint_parameter_counts_b(
        &self,
        plugin_name: &str,
        endpoint_id: &str,
        parameter_counts_b: BTreeMap<String, f64>,
    ) {
        self.inner.endpoint_health.lock().await.insert(
            endpoint_key(plugin_name, endpoint_id),
            EndpointHealthState {
                record: EndpointHealthRecord {
                    state: "healthy".into(),
                    available: true,
                    detail: None,
                    models: parameter_counts_b.keys().cloned().collect(),
                    parameter_counts_b,
                },
                first_checked_at: Instant::now(),
                consecutive_failures: 0,
            },
        );
    }
}

pub(super) fn endpoint_record_from_plugin_status(summary: &PluginSummary) -> EndpointHealthRecord {
    if !summary.enabled || summary.status == "disabled" {
        return EndpointHealthRecord {
            state: "unavailable".into(),
            available: false,
            detail: summary.error.clone(),
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        };
    }

    match summary.status.as_str() {
        "running" => EndpointHealthRecord {
            state: "healthy".into(),
            available: true,
            detail: None,
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        },
        "starting" | "restarting" => EndpointHealthRecord {
            state: "starting".into(),
            available: false,
            detail: summary.error.clone(),
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        },
        "degraded" => EndpointHealthRecord {
            state: "unhealthy".into(),
            available: false,
            detail: summary.error.clone(),
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        },
        _ => EndpointHealthRecord {
            state: "unavailable".into(),
            available: false,
            detail: summary.error.clone(),
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        },
    }
}

fn endpoint_state_from_plugin_status(summary: &PluginSummary, now: Instant) -> EndpointHealthState {
    EndpointHealthState {
        record: endpoint_record_from_plugin_status(summary),
        first_checked_at: now,
        consecutive_failures: 0,
    }
}

fn endpoint_key(plugin_name: &str, endpoint_id: &str) -> String {
    format!("{plugin_name}:{endpoint_id}")
}

pub(super) fn endpoint_declared_capabilities(endpoint: &proto::EndpointManifest) -> Vec<String> {
    match proto::EndpointKind::try_from(endpoint.kind).unwrap_or(proto::EndpointKind::Unspecified) {
        proto::EndpointKind::Inference => {
            let mut capabilities = vec!["endpoint:inference".into()];
            if let Some(protocol) = endpoint.protocol.as_deref() {
                capabilities.push(format!("endpoint:inference/{protocol}"));
            }
            capabilities
        }
        proto::EndpointKind::Mcp => {
            let mut capabilities = vec!["endpoint:mcp".into()];
            if let Some(namespace) = endpoint.namespace.as_deref() {
                capabilities.push(format!("endpoint:mcp/{namespace}"));
            }
            capabilities
        }
        proto::EndpointKind::Unspecified => Vec::new(),
    }
}

async fn endpoint_health_for_summary(
    summary: &PluginSummary,
    endpoint: &proto::EndpointManifest,
    allowed_models: Option<&[String]>,
    previous: Option<&EndpointHealthState>,
    now: Instant,
) -> EndpointHealthState {
    if summary.status != "running" {
        return endpoint_state_from_plugin_status(summary, now);
    }

    let probe = probe_endpoint(endpoint)
        .await
        .unwrap_or(EndpointHealthRecord {
            state: "healthy".into(),
            available: true,
            detail: None,
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        });
    apply_endpoint_probe(
        previous,
        restrict_endpoint_models(probe, allowed_models),
        now,
    )
}

/// Drops the models the operator has not allowed this endpoint to expose, so
/// they are neither advertised nor routed to it.
fn restrict_endpoint_models(
    mut probe: EndpointHealthRecord,
    allowed_models: Option<&[String]>,
) -> EndpointHealthRecord {
    if let Some(allowed_models) = allowed_models {
        probe
            .models
            .retain(|model| allowed_models.iter().any(|allowed| allowed == model));
        probe
            .parameter_counts_b
            .retain(|model, _| allowed_models.iter().any(|allowed| allowed == model));
    }
    probe
}

fn apply_endpoint_probe(
    previous: Option<&EndpointHealthState>,
    probe: EndpointHealthRecord,
    now: Instant,
) -> EndpointHealthState {
    let first_checked_at = previous.map(|state| state.first_checked_at).unwrap_or(now);

    if probe.available {
        return EndpointHealthState {
            record: probe,
            first_checked_at,
            consecutive_failures: 0,
        };
    }

    let failure_streak = previous
        .map(|state| state.consecutive_failures.saturating_add(1))
        .unwrap_or(1);
    let within_startup_grace =
        now.duration_since(first_checked_at) < Duration::from_secs(ENDPOINT_STARTUP_GRACE_SECS);
    let was_available = previous
        .map(|state| state.record.available)
        .unwrap_or(false);

    let record = if !was_available && within_startup_grace {
        EndpointHealthRecord {
            state: "starting".into(),
            available: false,
            detail: probe.detail,
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        }
    } else if was_available && failure_streak < ENDPOINT_FAILURE_THRESHOLD {
        EndpointHealthRecord {
            state: "degraded".into(),
            available: true,
            detail: probe.detail,
            // Keep routable models for the same grace period as availability.
            models: previous
                .map(|state| state.record.models.clone())
                .unwrap_or_default(),
            parameter_counts_b: previous
                .map(|state| state.record.parameter_counts_b.clone())
                .unwrap_or_default(),
        }
    } else {
        EndpointHealthRecord {
            state: "unhealthy".into(),
            available: false,
            detail: probe.detail,
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        }
    };

    EndpointHealthState {
        record,
        first_checked_at,
        consecutive_failures: failure_streak,
    }
}

async fn probe_endpoint(endpoint: &proto::EndpointManifest) -> Option<EndpointHealthRecord> {
    match (
        proto::EndpointKind::try_from(endpoint.kind).unwrap_or(proto::EndpointKind::Unspecified),
        proto::EndpointTransportKind::try_from(endpoint.transport_kind)
            .unwrap_or(proto::EndpointTransportKind::Unspecified),
    ) {
        (proto::EndpointKind::Inference, proto::EndpointTransportKind::EndpointTransportHttp) => {
            let protocol = endpoint.protocol.as_deref().unwrap_or_default();
            if protocol.eq_ignore_ascii_case("openai_compatible")
                || matches!(
                    protocol,
                    "document_ocr_v1"
                        | "transcription_v1"
                        | "image_text_similarity_v1"
                        | "depth_estimation_v1"
                )
            {
                return Some(
                    probe_openai_compatible_http_endpoint_for_protocol(
                        endpoint.address.as_deref()?,
                        Some(protocol),
                    )
                    .await,
                );
            }
            None
        }
        _ => None,
    }
}

#[cfg(test)]
async fn probe_openai_compatible_http_endpoint(address: &str) -> EndpointHealthRecord {
    probe_openai_compatible_http_endpoint_for_protocol(address, None).await
}

fn is_loopback_host(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        Some(url::Host::Domain(host)) => {
            host.trim_end_matches('.').eq_ignore_ascii_case("localhost")
        }
        None => false,
    }
}

/// Build an HTTP client for plugin endpoint health probes.
///
/// Loopback `http://` probes reuse `local_http_client_builder()` (no TLS roots,
/// no proxy, no redirects). Non-loopback `http://` probes try the default
/// builder first so system roots stay available for HTTPS proxies and redirects,
/// falling back to `tls_certs_only([])` when the host has no CA bundle.
fn build_health_probe_client(
    url: &Url,
    timeout: std::time::Duration,
) -> Result<reqwest::Client, reqwest::Error> {
    if url.scheme() == "http" {
        if is_loopback_host(url) {
            return mesh_llm_system::local_http::local_http_client_builder()
                .timeout(timeout)
                .build();
        }
        if let Ok(client) = reqwest::Client::builder().timeout(timeout).build() {
            return Ok(client);
        }
        return reqwest::Client::builder()
            .tls_certs_only([])
            .timeout(timeout)
            .build();
    }
    reqwest::Client::builder().timeout(timeout).build()
}

async fn probe_openai_compatible_http_endpoint_for_protocol(
    address: &str,
    protocol: Option<&str>,
) -> EndpointHealthRecord {
    let models_url = match endpoint_models_url(address) {
        Some(url) => url,
        None => {
            return EndpointHealthRecord {
                state: "unhealthy".into(),
                available: false,
                detail: Some(format!("invalid endpoint address '{address}'")),
                models: Vec::new(),
                parameter_counts_b: BTreeMap::new(),
            };
        }
    };

    let client = match build_health_probe_client(&models_url, std::time::Duration::from_secs(3)) {
        Ok(client) => client,
        Err(err) => {
            return EndpointHealthRecord {
                state: "unhealthy".into(),
                available: false,
                detail: Some(format!("build health probe client: {err}")),
                models: Vec::new(),
                parameter_counts_b: BTreeMap::new(),
            };
        }
    };

    match client.get(models_url.clone()).send().await {
        Ok(response) if response.status().is_success() => {
            let detail = Some(format!("GET {} -> {}", models_url, response.status()));
            let (models, parameter_counts_b) = parse_models_response(response, protocol)
                .await
                .unwrap_or_default();
            EndpointHealthRecord {
                state: "healthy".into(),
                available: true,
                detail,
                models,
                parameter_counts_b,
            }
        }
        Ok(response) => EndpointHealthRecord {
            state: "unhealthy".into(),
            available: false,
            detail: Some(format!("GET {} -> {}", models_url, response.status())),
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        },
        Err(err) => EndpointHealthRecord {
            state: "unhealthy".into(),
            available: false,
            detail: Some(format!("GET {} failed: {}", models_url, err)),
            models: Vec::new(),
            parameter_counts_b: BTreeMap::new(),
        },
    }
}

async fn parse_models_response(
    response: reqwest::Response,
    protocol: Option<&str>,
) -> Result<(Vec<String>, BTreeMap<String, f64>)> {
    let body = response.json::<Value>().await?;
    let mut models = Vec::new();
    let mut parameter_counts_b = BTreeMap::new();
    for entry in body
        .get("data")
        .and_then(|value| value.as_array())
        .into_iter()
        .flatten()
        .filter(|entry| model_matches_protocol(entry, protocol))
    {
        let Some(id) = entry.get("id").and_then(Value::as_str) else {
            continue;
        };
        if let Some(count) = entry_parameter_count_b(entry) {
            parameter_counts_b.insert(id.to_string(), count);
        }
        models.push(id.to_string());
    }
    Ok((models, parameter_counts_b))
}

/// A `/v1/models` entry's `parameter_count_b`, when it is a positive finite
/// number. Anything else counts as unknown, as for a model without the field:
/// `MoA` would read a NaN as large and a non-positive count as no size at all.
fn entry_parameter_count_b(entry: &Value) -> Option<f64> {
    entry
        .get("parameter_count_b")
        .and_then(Value::as_f64)
        .filter(|count| count.is_finite() && *count > 0.0)
}

fn model_matches_protocol(entry: &Value, protocol: Option<&str>) -> bool {
    if entry
        .get("availability")
        .and_then(Value::as_str)
        .is_some_and(|state| !matches!(state, "ready" | "loadable" | "busy"))
    {
        return false;
    }
    let expected = match protocol {
        Some("document_ocr_v1") => "document_ocr",
        Some("transcription_v1") => "speech_recognition",
        Some("image_text_similarity_v1") => "image_text_similarity",
        Some("depth_estimation_v1") => "depth_estimation",
        _ => {
            return entry
                .get("workload_class")
                .and_then(Value::as_str)
                .is_none_or(|class| class == "causal_generation" || class == "encoder_decoder");
        }
    };
    // Single-task legacy OCR endpoints omit class; modern multi-task providers
    // declare every entry, so none can leak onto another endpoint.
    entry
        .get("workload_class")
        .and_then(Value::as_str)
        .map_or(protocol == Some("document_ocr_v1"), |class| {
            class == expected
        })
}

fn endpoint_models_url(address: &str) -> Option<Url> {
    let mut url = Url::parse(address).ok()?;
    let mut path = url.path().trim_end_matches('/').to_string();
    if path.is_empty() {
        path = "/v1".into();
    }
    if !path.ends_with("/models") {
        if path.ends_with("/v1") || path.ends_with("/api/v1") {
            path.push_str("/models");
        } else {
            path.push_str("/v1/models");
        }
    }
    url.set_path(&path);
    url.set_query(None);
    Some(url)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::PluginWebUiState;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn running_summary() -> PluginSummary {
        PluginSummary {
            name: "demo".into(),
            kind: "external".into(),
            enabled: true,
            status: "running".into(),
            pid: None,
            version: None,
            capabilities: Vec::new(),
            command: None,
            args: Vec::new(),
            tools: Vec::new(),
            manifest: None,
            web_ui: PluginWebUiState::default(),
            startup: None,
            error: None,
        }
    }

    async fn spawn_fake_models_server(
        responses: Vec<(&'static str, &'static str)>,
    ) -> (String, tokio::task::JoinHandle<()>, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(AtomicUsize::new(0));
        let requests_seen = requests.clone();
        let handle = tokio::spawn(async move {
            for (status, body) in responses {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let _ = stream.read(&mut buf).await.unwrap();
                requests_seen.fetch_add(1, Ordering::SeqCst);
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len(),
                );
                stream.write_all(response.as_bytes()).await.unwrap();
                let _ = stream.shutdown().await;
            }
        });
        (format!("http://{addr}/api/v1"), handle, requests)
    }

    #[test]
    fn running_plugin_endpoints_are_healthy() {
        let summary = running_summary();
        assert_eq!(
            endpoint_record_from_plugin_status(&summary),
            EndpointHealthRecord {
                state: "healthy".into(),
                available: true,
                detail: None,
                models: Vec::new(),
                parameter_counts_b: BTreeMap::new(),
            }
        );
    }

    #[test]
    fn restarting_plugin_endpoints_are_not_available() {
        let summary = PluginSummary {
            status: "restarting".into(),
            error: Some("timed out".into()),
            ..running_summary()
        };
        assert_eq!(
            endpoint_record_from_plugin_status(&summary),
            EndpointHealthRecord {
                state: "starting".into(),
                available: false,
                detail: Some("timed out".into()),
                models: Vec::new(),
                parameter_counts_b: BTreeMap::new(),
            }
        );
    }

    #[test]
    fn first_probe_failure_stays_in_startup_grace() {
        let now = Instant::now();
        let state = apply_endpoint_probe(
            None,
            EndpointHealthRecord {
                state: "unhealthy".into(),
                available: false,
                detail: Some("GET /models failed".into()),
                models: Vec::new(),
                parameter_counts_b: BTreeMap::new(),
            },
            now,
        );
        assert_eq!(state.record.state, "starting");
        assert!(!state.record.available);
        assert_eq!(state.consecutive_failures, 1);
    }

    #[test]
    fn healthy_endpoint_degrades_before_becoming_unhealthy() {
        let now = Instant::now();
        let healthy = EndpointHealthState {
            record: EndpointHealthRecord {
                state: "healthy".into(),
                available: true,
                detail: None,
                models: vec!["demo".into()],
                parameter_counts_b: BTreeMap::new(),
            },
            first_checked_at: now - Duration::from_secs(ENDPOINT_STARTUP_GRACE_SECS + 1),
            consecutive_failures: 0,
        };

        let degraded = apply_endpoint_probe(
            Some(&healthy),
            EndpointHealthRecord {
                state: "unhealthy".into(),
                available: false,
                detail: Some("503".into()),
                models: Vec::new(),
                parameter_counts_b: BTreeMap::new(),
            },
            now,
        );
        assert_eq!(degraded.record.state, "degraded");
        assert!(degraded.record.available);
        assert_eq!(degraded.consecutive_failures, 1);
        assert_eq!(degraded.record.models, healthy.record.models);

        let unhealthy = apply_endpoint_probe(
            Some(&degraded),
            EndpointHealthRecord {
                state: "unhealthy".into(),
                available: false,
                detail: Some("503".into()),
                models: Vec::new(),
                parameter_counts_b: BTreeMap::new(),
            },
            now + Duration::from_secs(HEALTH_CHECK_INTERVAL_SECS),
        );
        assert_eq!(unhealthy.record.state, "unhealthy");
        assert!(!unhealthy.record.available);
        assert_eq!(unhealthy.consecutive_failures, 2);
        assert!(unhealthy.record.models.is_empty());
    }

    #[test]
    fn unhealthy_endpoint_recovers_immediately_on_success() {
        let now = Instant::now();
        let unhealthy = EndpointHealthState {
            record: EndpointHealthRecord {
                state: "unhealthy".into(),
                available: false,
                detail: Some("503".into()),
                models: Vec::new(),
                parameter_counts_b: BTreeMap::new(),
            },
            first_checked_at: now - Duration::from_secs(ENDPOINT_STARTUP_GRACE_SECS + 1),
            consecutive_failures: ENDPOINT_FAILURE_THRESHOLD,
        };

        let recovered = apply_endpoint_probe(
            Some(&unhealthy),
            EndpointHealthRecord {
                state: "healthy".into(),
                available: true,
                detail: None,
                models: vec!["demo".into()],
                parameter_counts_b: BTreeMap::new(),
            },
            now,
        );
        assert_eq!(recovered.record.state, "healthy");
        assert!(recovered.record.available);
        assert_eq!(recovered.record.models, vec!["demo".to_string()]);
        assert_eq!(recovered.consecutive_failures, 0);
    }

    #[test]
    fn models_probe_url_extends_openai_v1_base() {
        let url = endpoint_models_url("http://localhost:8000/v1").unwrap();
        assert_eq!(url.as_str(), "http://localhost:8000/v1/models");
    }

    #[test]
    fn models_probe_url_extends_api_v1_base() {
        let url = endpoint_models_url("http://localhost:8000/api/v1").unwrap();
        assert_eq!(url.as_str(), "http://localhost:8000/api/v1/models");
    }

    #[tokio::test]
    async fn openai_http_endpoint_probe_extracts_models_from_fake_server() {
        let (address, handle, requests) = spawn_fake_models_server(vec![(
            "200 OK",
            r#"{"data":[{"id":"lemonade-small"},{"id":"lemonade-large"}]}"#,
        )])
        .await;

        let health = probe_openai_compatible_http_endpoint(&address).await;
        assert!(health.available);
        assert_eq!(health.state, "healthy");
        assert_eq!(
            health.models,
            vec!["lemonade-small".to_string(), "lemonade-large".to_string()]
        );
        assert_eq!(requests.load(Ordering::SeqCst), 1);

        handle.await.unwrap();
    }

    #[tokio::test]
    async fn document_ocr_endpoint_probe_discovers_ready_models() {
        let (address, handle, _) =
            spawn_fake_models_server(vec![("200 OK", r#"{"data":[{"id":"datalab/indra-ocr"}]}"#)])
                .await;
        let endpoint = proto::EndpointManifest {
            endpoint_id: "indra".into(),
            kind: proto::EndpointKind::Inference as i32,
            transport_kind: proto::EndpointTransportKind::EndpointTransportHttp as i32,
            protocol: Some("document_ocr_v1".into()),
            address: Some(address),
            ..Default::default()
        };
        let health = probe_endpoint(&endpoint).await.expect("OCR probe");
        assert!(health.available);
        assert_eq!(health.models, ["datalab/indra-ocr"]);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn openai_http_endpoint_probe_marks_503_unavailable() {
        let (address, handle, requests) =
            spawn_fake_models_server(vec![("503 Service Unavailable", r#"{"error":"warming"}"#)])
                .await;

        let health = probe_openai_compatible_http_endpoint(&address).await;
        assert!(!health.available);
        assert_eq!(health.state, "unhealthy");
        assert!(health.models.is_empty());
        assert!(
            health
                .detail
                .as_deref()
                .unwrap_or_default()
                .contains("503 Service Unavailable")
        );
        assert_eq!(requests.load(Ordering::SeqCst), 1);

        handle.await.unwrap();
    }

    #[tokio::test]
    async fn openai_http_endpoint_probe_recovers_when_fake_server_recovers() {
        let (address, handle, requests) = spawn_fake_models_server(vec![
            ("503 Service Unavailable", r#"{"error":"warming"}"#),
            ("200 OK", r#"{"data":[{"id":"lemonade-recovered"}]}"#),
        ])
        .await;

        let first = probe_openai_compatible_http_endpoint(&address).await;
        assert!(!first.available);
        assert_eq!(first.state, "unhealthy");

        let second = probe_openai_compatible_http_endpoint(&address).await;
        assert!(second.available);
        assert_eq!(second.state, "healthy");
        assert_eq!(second.models, vec!["lemonade-recovered".to_string()]);
        assert_eq!(requests.load(Ordering::SeqCst), 2);

        handle.await.unwrap();
    }

    #[tokio::test]
    async fn plugin_endpoint_preserves_models_until_withdrawal_and_refreshes_on_recovery() {
        let (address, handle, requests) = spawn_fake_models_server(vec![
            ("200 OK", r#"{"data":[{"id":"ollama-model"}]}"#),
            ("503 Service Unavailable", r#"{"error":"temporary"}"#),
            ("503 Service Unavailable", r#"{"error":"still down"}"#),
            ("200 OK", r#"{"data":[{"id":"replacement-model"}]}"#),
        ])
        .await;
        let endpoint = proto::EndpointManifest {
            endpoint_id: "ollama".into(),
            kind: proto::EndpointKind::Inference as i32,
            transport_kind: proto::EndpointTransportKind::EndpointTransportHttp as i32,
            protocol: Some("openai_compatible".into()),
            address: Some(address),
            args: Vec::new(),
            namespace: None,
            supports_streaming: true,
            managed_by_plugin: false,
        };
        let summary = running_summary();
        let now = Instant::now();
        let healthy = endpoint_health_for_summary(&summary, &endpoint, None, None, now).await;
        assert!(healthy.record.available);
        assert_eq!(healthy.record.models, ["ollama-model"]);

        let degraded = endpoint_health_for_summary(
            &summary,
            &endpoint,
            None,
            Some(&healthy),
            now + Duration::from_secs(15),
        )
        .await;
        assert_eq!(degraded.record.state, "degraded");
        assert!(degraded.record.available);
        assert_eq!(degraded.record.models, ["ollama-model"]);
        assert_eq!(degraded.consecutive_failures, 1);

        let withdrawn = endpoint_health_for_summary(
            &summary,
            &endpoint,
            None,
            Some(&degraded),
            now + Duration::from_secs(30),
        )
        .await;
        assert!(!withdrawn.record.available);
        assert!(withdrawn.record.models.is_empty());

        let recovered = endpoint_health_for_summary(
            &summary,
            &endpoint,
            None,
            Some(&withdrawn),
            now + Duration::from_secs(45),
        )
        .await;
        assert!(recovered.record.available);
        assert_eq!(recovered.record.models, ["replacement-model"]);
        assert_eq!(recovered.consecutive_failures, 0);
        assert_eq!(requests.load(Ordering::SeqCst), 4);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn plugin_endpoint_exposes_only_allowed_models() {
        let (address, handle, _requests) = spawn_fake_models_server(vec![
            (
                "200 OK",
                r#"{"data":[{"id":"sold"},{"id":"unpriced"},{"id":"also-unpriced"}]}"#,
            ),
            ("503 Service Unavailable", r#"{"error":"temporary"}"#),
            ("200 OK", r#"{"data":[{"id":"sold"}]}"#),
        ])
        .await;
        let endpoint = proto::EndpointManifest {
            endpoint_id: "gateway".into(),
            kind: proto::EndpointKind::Inference as i32,
            transport_kind: proto::EndpointTransportKind::EndpointTransportHttp as i32,
            protocol: Some("openai_compatible".into()),
            address: Some(address),
            args: Vec::new(),
            namespace: None,
            supports_streaming: true,
            managed_by_plugin: false,
        };
        let summary = running_summary();
        // An allowed model the upstream does not list is not invented.
        let allowed = ["sold".to_string(), "not-listed".to_string()];
        let now = Instant::now();

        let healthy =
            endpoint_health_for_summary(&summary, &endpoint, Some(&allowed), None, now).await;
        assert!(healthy.record.available);
        assert_eq!(healthy.record.models, ["sold"]);

        let degraded = endpoint_health_for_summary(
            &summary,
            &endpoint,
            Some(&allowed),
            Some(&healthy),
            now + Duration::from_secs(15),
        )
        .await;
        assert_eq!(degraded.record.state, "degraded");
        assert_eq!(degraded.record.models, ["sold"]);

        let nothing_allowed = endpoint_health_for_summary(
            &summary,
            &endpoint,
            Some(&[]),
            Some(&degraded),
            now + Duration::from_secs(30),
        )
        .await;
        assert!(nothing_allowed.record.available);
        assert!(nothing_allowed.record.models.is_empty());
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn plugin_endpoint_keeps_stated_sizes_of_allowed_models() {
        let (address, handle, _requests) = spawn_fake_models_server(vec![
            (
                "200 OK",
                r#"{"data":[
                    {"id":"large","parameter_count_b":32.5},
                    {"id":"unsized"},
                    {"id":"text","parameter_count_b":"14"},
                    {"id":"zero","parameter_count_b":0},
                    {"id":"negative","parameter_count_b":-3},
                    {"id":"hidden","parameter_count_b":70}
                ]}"#,
            ),
            ("503 Service Unavailable", r#"{"error":"temporary"}"#),
            ("503 Service Unavailable", r#"{"error":"temporary"}"#),
        ])
        .await;
        let endpoint = proto::EndpointManifest {
            endpoint_id: "gateway".into(),
            kind: proto::EndpointKind::Inference as i32,
            transport_kind: proto::EndpointTransportKind::EndpointTransportHttp as i32,
            protocol: Some("openai_compatible".into()),
            address: Some(address),
            args: Vec::new(),
            namespace: None,
            supports_streaming: true,
            managed_by_plugin: false,
        };
        let summary = running_summary();
        let allowed = ["large", "unsized", "text", "zero", "negative"].map(String::from);
        let now = Instant::now();
        let expected = BTreeMap::from([("large".to_string(), 32.5)]);

        // Only a positive number counts; a model the operator hides keeps its size hidden too.
        let healthy =
            endpoint_health_for_summary(&summary, &endpoint, Some(&allowed), None, now).await;
        assert_eq!(healthy.record.models, allowed);
        assert_eq!(healthy.record.parameter_counts_b, expected);

        let degraded = endpoint_health_for_summary(
            &summary,
            &endpoint,
            Some(&allowed),
            Some(&healthy),
            now + Duration::from_secs(15),
        )
        .await;
        assert_eq!(degraded.record.state, "degraded");
        assert_eq!(degraded.record.parameter_counts_b, expected);

        let unhealthy = endpoint_health_for_summary(
            &summary,
            &endpoint,
            Some(&allowed),
            Some(&degraded),
            now + Duration::from_secs(30),
        )
        .await;
        assert!(!unhealthy.record.available);
        assert!(unhealthy.record.parameter_counts_b.is_empty());
        handle.await.unwrap();
    }

    #[test]
    fn endpoint_declares_inference_capabilities() {
        let endpoint = proto::EndpointManifest {
            endpoint_id: "demo".into(),
            kind: proto::EndpointKind::Inference as i32,
            transport_kind: proto::EndpointTransportKind::EndpointTransportHttp as i32,
            protocol: Some("openai_compatible".into()),
            address: Some("http://localhost:8000/api/v1".into()),
            args: Vec::new(),
            namespace: None,
            supports_streaming: true,
            managed_by_plugin: false,
        };
        assert_eq!(
            endpoint_declared_capabilities(&endpoint),
            vec![
                "endpoint:inference".to_string(),
                "endpoint:inference/openai_compatible".to_string()
            ]
        );
    }
}

#[cfg(test)]
mod managed_task_tests {
    use super::model_matches_protocol;
    use serde_json::json;

    #[test]
    fn multi_task_inventory_is_partitioned_before_model_advertisement() {
        let speech = json!({"id":"whisper", "workload_class":"speech_recognition", "availability":"loadable"});
        let depth =
            json!({"id":"depth", "workload_class":"depth_estimation", "availability":"ready"});
        assert!(model_matches_protocol(&speech, Some("transcription_v1")));
        assert!(!model_matches_protocol(&speech, Some("document_ocr_v1")));
        assert!(!model_matches_protocol(&speech, Some("openai_compatible")));
        assert!(model_matches_protocol(&depth, Some("depth_estimation_v1")));
        assert!(!model_matches_protocol(&depth, Some("transcription_v1")));
        assert!(!model_matches_protocol(&depth, Some("openai_compatible")));
    }
}

#[cfg(test)]
#[path = "health_probe_tests.rs"]
mod probe_client_tests;
