//! Probing an HTTP inference endpoint's `/v1/models` inventory: which models
//! it lists for the endpoint's protocol, and the sizes it states for them.

use super::EndpointHealthRecord;
use serde_json::Value;
use url::Url;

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

/// A 2xx answer whose model list couldn't be read: the endpoint is up, but
/// which models it serves is unknown.
#[derive(Debug)]
pub(super) struct UnreadableModels {
    pub(super) detail: String,
}

pub(super) async fn probe_openai_compatible_http_endpoint_for_protocol(
    address: &str,
    protocol: Option<&str>,
) -> std::result::Result<EndpointHealthRecord, UnreadableModels> {
    let models_url = match endpoint_models_url(address) {
        Some(url) => url,
        None => {
            return Ok(EndpointHealthRecord {
                state: "unhealthy".into(),
                available: false,
                detail: Some(format!("invalid endpoint address '{address}'")),
                models: Vec::new(),
                ..Default::default()
            });
        }
    };

    let client = match build_health_probe_client(&models_url, std::time::Duration::from_secs(3)) {
        Ok(client) => client,
        Err(err) => {
            return Ok(EndpointHealthRecord {
                state: "unhealthy".into(),
                available: false,
                detail: Some(format!("build health probe client: {err}")),
                models: Vec::new(),
                ..Default::default()
            });
        }
    };

    match client.get(models_url.clone()).send().await {
        Ok(response) if response.status().is_success() => {
            let status = response.status();
            let body = response
                .json::<Value>()
                .await
                .map_err(|err| UnreadableModels {
                    detail: format!("GET {models_url} -> {status}, unreadable body: {err}"),
                })?;
            let mut record = EndpointHealthRecord {
                state: "healthy".into(),
                available: true,
                detail: Some(format!("GET {models_url} -> {status}")),
                ..Default::default()
            };
            read_model_listing(&mut record, &body, protocol);
            Ok(record)
        }
        Ok(response) => Ok(EndpointHealthRecord {
            state: "unhealthy".into(),
            available: false,
            detail: Some(format!("GET {} -> {}", models_url, response.status())),
            models: Vec::new(),
            ..Default::default()
        }),
        Err(err) => Ok(EndpointHealthRecord {
            state: "unhealthy".into(),
            available: false,
            detail: Some(format!("GET {} failed: {}", models_url, err)),
            models: Vec::new(),
            ..Default::default()
        }),
    }
}

fn read_model_listing(record: &mut EndpointHealthRecord, body: &Value, protocol: Option<&str>) {
    let captured_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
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
        // A listed id's last entry decides its size, as with any repeated key.
        match entry_parameter_count_b(entry) {
            Some(count) => record.parameter_counts_b.insert(id.to_string(), count),
            None => record.parameter_counts_b.remove(id),
        };
        match entry_capacity(entry, captured_at) {
            Some(value) => record.capacities.insert(id.to_string(), value),
            None => record.capacities.remove(id),
        };
        record.models.push(id.to_string());
    }
}

fn entry_capacity(
    entry: &Value,
    captured_at_unix_ms: u64,
) -> Option<crate::sdk::capacity::LaneCapacity> {
    let positive = |keys: &[&str]| {
        keys.iter()
            .find_map(|key| entry[key].as_u64().filter(|n| *n > 0))
    };
    let context = positive(&["context_length", "max_model_len"])?;
    let lanes = positive(&["max_concurrent_requests", "parallel"]).unwrap_or(1);
    Some(crate::sdk::capacity::LaneCapacity {
        execution_lanes: lanes,
        context_tokens_per_lane: context,
        context_pool_tokens: context.checked_mul(lanes)?,
        captured_at_unix_ms,
    })
}

/// The largest size, in billions of parameters, an endpoint may state. Far
/// above any real model, and far below a raw parameter count (such as
/// llama-server's `n_params`) put in the field by mistake.
const MAX_STATED_PARAMETER_COUNT_B: f64 = 10_000.0;

/// A `/v1/models` entry's `parameter_count_b`, when it is a positive number
/// of at most [`MAX_STATED_PARAMETER_COUNT_B`]. Anything else counts as
/// unknown, as for a model without the field: `MoA` would read a NaN as
/// large and a non-positive count as no size at all, and a raw count would
/// outrank every measured model.
fn entry_parameter_count_b(entry: &Value) -> Option<f64> {
    entry
        .get("parameter_count_b")
        .and_then(Value::as_f64)
        .filter(|count| *count > 0.0 && *count <= MAX_STATED_PARAMETER_COUNT_B)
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
    use super::super::tests::spawn_fake_models_server;
    use super::{
        EndpointHealthRecord, endpoint_models_url, entry_parameter_count_b, model_matches_protocol,
        probe_openai_compatible_http_endpoint_for_protocol,
    };
    use serde_json::json;
    use std::sync::atomic::Ordering;

    async fn probe_openai_compatible_http_endpoint(address: &str) -> EndpointHealthRecord {
        probe_openai_compatible_http_endpoint_for_protocol(address, None)
            .await
            .expect("models list readable")
    }

    #[test]
    fn capacity_uses_positive_aliases_and_checked_pool_size() {
        let capacity = super::entry_capacity(
            &json!({
                "context_length":0,"max_model_len":4096,"max_concurrent_requests":0,"parallel":4
            }),
            7,
        )
        .unwrap();
        assert_eq!(capacity.execution_lanes, 4);
        assert_eq!(capacity.context_tokens_per_lane, 4096);
        assert_eq!(capacity.context_pool_tokens, 16384);
        assert_eq!(capacity.captured_at_unix_ms, 7);
        assert!(
            super::entry_capacity(&json!({"context_length":u64::MAX,"parallel":2}), 7).is_none()
        );
        assert!(super::entry_capacity(&json!({}), 7).is_none());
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

    #[test]
    fn task_endpoints_keep_entries_of_their_own_class() {
        let ocr = json!({"id":"ocr", "workload_class":"document_ocr", "availability":"ready"});
        let clip =
            json!({"id":"clip", "workload_class":"image_text_similarity", "availability":"ready"});
        assert!(model_matches_protocol(&ocr, Some("document_ocr_v1")));
        assert!(model_matches_protocol(
            &clip,
            Some("image_text_similarity_v1")
        ));
        assert!(!model_matches_protocol(&clip, Some("document_ocr_v1")));
        assert!(!model_matches_protocol(
            &ocr,
            Some("image_text_similarity_v1")
        ));
    }

    #[test]
    fn a_stated_size_above_the_limit_counts_as_unknown() {
        let stated = |value: serde_json::Value| {
            entry_parameter_count_b(&json!({"id": "m", "parameter_count_b": value}))
        };

        assert_eq!(stated(10_000.0.into()), Some(10_000.0));
        assert_eq!(stated(10_000.5.into()), None);
        // llama-server's raw `n_params` of an 8B model, put in the field by mistake.
        assert_eq!(stated(8_030_261_312_u64.into()), None);
    }

    #[tokio::test]
    async fn a_repeated_model_id_takes_the_size_of_its_last_entry() {
        let (address, handle, _) = spawn_fake_models_server(vec![(
            "200 OK",
            r#"{"data":[
                {"id":"restated","parameter_count_b":8},
                {"id":"restated"},
                {"id":"resized","parameter_count_b":8},
                {"id":"resized","parameter_count_b":32}
            ]}"#,
        )])
        .await;

        let health = probe_openai_compatible_http_endpoint(&address).await;
        assert_eq!(
            health.parameter_counts_b,
            std::collections::BTreeMap::from([("resized".to_string(), 32.0)])
        );
        handle.await.unwrap();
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
    async fn openai_http_endpoint_probe_reports_an_unreadable_body() {
        let (address, handle, _) =
            spawn_fake_models_server(vec![("200 OK", "<html>not json</html>")]).await;

        let unreadable = probe_openai_compatible_http_endpoint_for_protocol(&address, None)
            .await
            .expect_err("an HTML body is no model list");
        assert!(unreadable.detail.contains("unreadable body"));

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
}

#[cfg(test)]
#[path = "health_probe_tests.rs"]
mod probe_client_tests;
