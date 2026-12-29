//! Model discovery and protocol-aware selection of plugin inference endpoints.

use super::{InferenceEndpointRoute, PluginManager};
use crate::mesh::{
    ModelWorkloadClass, ServedModelDescriptor, ServedModelIdentity, ServedModelMetadata,
};
use anyhow::Result;

/// Map a declared task contract to its workload; never classify tasks as chat.
pub(crate) fn endpoint_workload_class(protocol: Option<&str>) -> ModelWorkloadClass {
    match protocol {
        Some("document_ocr_v1") => ModelWorkloadClass::DocumentOcr,
        Some("transcription_v1") => ModelWorkloadClass::SpeechRecognition,
        Some("image_text_similarity_v1") => ModelWorkloadClass::ImageTextSimilarity,
        Some("depth_estimation_v1") => ModelWorkloadClass::DepthEstimation,
        None => ModelWorkloadClass::CausalGeneration,
        Some(protocol) if protocol.eq_ignore_ascii_case("openai_compatible") => {
            ModelWorkloadClass::CausalGeneration
        }
        _ => ModelWorkloadClass::Unknown,
    }
}

pub(super) fn is_chat_protocol(protocol: Option<&str>) -> bool {
    endpoint_workload_class(protocol) == ModelWorkloadClass::CausalGeneration
}

/// Whether a declared protocol serves `path`.
///
/// A dedicated task contract comes from the shared task table, so a provider
/// serves the Mesh mount and the Skippy mount of the same endpoint under the
/// same terms. An uploaded-document task endpoint is served only by the
/// contract that declares it, and never by chat compatibility. A JSON task
/// endpoint is served by the contract that declares it when one is declared,
/// and otherwise by chat compatibility, which is how a chat backend already
/// serves embeddings, rerank, speech, and audio transcription.
fn protocol_serves_path(protocol: Option<&str>, path: &str) -> bool {
    let path_only = path.split('?').next().unwrap_or(path);
    if let Some(task) = crate::network::openai::workload_routing::task_workload_class(path_only) {
        if endpoint_workload_class(protocol) == task {
            return true;
        }
        if crate::network::openai::workload_routing::is_binary_task_class(task) {
            return false;
        }
    }
    match path_only {
        // Both audio-to-text endpoints share one request shape and one
        // advertised class, so the transcription contract serves both.
        "/v1/audio/transcriptions" | "/v1/audio/translations" => {
            protocol == Some("transcription_v1") || is_chat_protocol(protocol)
        }
        _ => is_chat_protocol(protocol),
    }
}

/// The descriptor one plugin inference endpoint advertises for a served model.
///
/// The advertised class and audio capability must describe what
/// [`protocol_serves_path`] dispatches to that endpoint: descriptor-based
/// admission runs before any request reaches the plugin, so an advertisement
/// that outruns dispatch admits a request the provider cannot answer.
/// `parameter_count_b` is the size the endpoint's `/v1/models` stated, if any:
/// there are no weights to measure.
pub(crate) fn plugin_inference_descriptor(
    model_name: &str,
    protocol: Option<&str>,
    parameter_count_b: Option<f64>,
) -> ServedModelDescriptor {
    let workload_class = endpoint_workload_class(protocol);
    let specialties = if workload_class == ModelWorkloadClass::CausalGeneration {
        crate::models::specialties::resolve_model_specialties(model_name, None)
    } else {
        Vec::new()
    };
    ServedModelDescriptor {
        identity: ServedModelIdentity {
            model_name: model_name.to_string(),
            ..Default::default()
        },
        capabilities_known: true,
        capabilities: crate::models::ModelCapabilities {
            audio: if workload_class == ModelWorkloadClass::SpeechRecognition {
                crate::models::CapabilityLevel::Supported
            } else {
                crate::models::CapabilityLevel::None
            },
            ..Default::default()
        },
        metadata: Some(ServedModelMetadata {
            workload_class: Some(workload_class),
            parameter_count_b,
            specialties,
            ..Default::default()
        }),
        ..Default::default()
    }
}

pub(crate) struct ChatWorker {
    pub(crate) generation: u64,
    pub(super) stopped: tokio::sync::watch::Receiver<()>,
}

impl ChatWorker {
    pub(crate) async fn wait_stopped(&mut self) {
        // Nothing is sent. Closure signals that even a concurrent shutdown
        // which already took this runtime has finished with it.
        let _ = self.stopped.changed().await;
    }
}

impl PluginManager {
    pub(crate) async fn chat_worker(&self, route: &InferenceEndpointRoute) -> Option<ChatWorker> {
        self.inner
            .plugins
            .get(&route.plugin_name)?
            .chat_worker(route)
            .await
    }

    #[cfg(test)]
    pub(crate) async fn endpoint_generation(&self, name: &str) -> Option<u64> {
        self.inner.plugins.get(name)?.current_generation().await
    }

    /// An interrupted HTTP response does not tell us whether the plugin
    /// stopped working. Disconnect only the process that handled this chat.
    pub(crate) async fn stop_abandoned_chat(&self, name: &str, generation: u64) {
        if let Some(plugin) = self.inner.plugins.get(name) {
            plugin
                .handle_runtime_failure(
                    Some(generation),
                    "plugin chat ended without a reply".into(),
                )
                .await;
        }
    }

    pub async fn inference_models(&self) -> Result<Vec<String>> {
        let mut models = Vec::new();
        for endpoint in self.inference_endpoints().await? {
            models.extend(endpoint.models);
        }
        models.sort();
        models.dedup();
        Ok(models)
    }

    /// Plugin models exposed by the chat-compatible `/v1/models` listing.
    pub async fn chat_inference_models(&self) -> Result<Vec<String>> {
        let mut models = Vec::new();
        for endpoint in self.inference_endpoints().await? {
            if is_chat_protocol(endpoint.protocol.as_deref()) {
                models.extend(endpoint.models);
            }
        }
        models.sort();
        models.dedup();
        Ok(models)
    }

    pub async fn inference_endpoint_for_model(
        &self,
        model: &str,
    ) -> Result<Option<InferenceEndpointRoute>> {
        let mut endpoints = self.inference_endpoints().await?;
        sort_endpoints(&mut endpoints);
        Ok(endpoints.into_iter().find(|endpoint| {
            is_chat_protocol(endpoint.protocol.as_deref())
                && endpoint.models.iter().any(|candidate| candidate == model)
        }))
    }

    pub async fn inference_endpoint_for_request(
        &self,
        model: &str,
        path: &str,
    ) -> Result<Option<InferenceEndpointRoute>> {
        let mut endpoints = self.inference_endpoints().await?;
        sort_endpoints(&mut endpoints);
        Ok(endpoints.into_iter().find(|endpoint| {
            let serves_model = endpoint.models.iter().any(|candidate| candidate == model);
            serves_model && protocol_serves_path(endpoint.protocol.as_deref(), path)
        }))
    }
}

fn sort_endpoints(endpoints: &mut [InferenceEndpointRoute]) {
    endpoints.sort_by(|a, b| {
        a.plugin_name
            .cmp(&b.plugin_name)
            .then_with(|| a.endpoint_id.cmp(&b.endpoint_id))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::openai::workload_routing::descriptor_supports_audio_upload;

    #[tokio::test]
    async fn chat_models_exclude_ocr_but_discovery_keeps_all_models() {
        let manager = PluginManager::for_test_summaries(Vec::new());
        let endpoints = [
            (Some("document_ocr_v1"), vec!["ocr-only", "shared"]),
            (Some("openai_compatible"), vec!["chat", "shared", "chat"]),
            (None, vec!["legacy"]),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (protocol, models))| InferenceEndpointRoute {
            plugin_name: format!("plugin-{index}"),
            endpoint_id: "inference".into(),
            protocol: protocol.map(str::to_string),
            address: "http://127.0.0.1:1".into(),
            observe_local_inference: false,
            models: models.into_iter().map(str::to_string).collect(),
        })
        .collect();
        manager.set_test_inference_endpoints(endpoints).await;
        assert_eq!(
            manager.inference_models().await.unwrap(),
            ["chat", "legacy", "ocr-only", "shared"]
        );
        assert_eq!(
            manager.chat_inference_models().await.unwrap(),
            ["chat", "legacy", "shared"]
        );
    }

    #[tokio::test]
    async fn request_selects_only_matching_ocr_protocol() {
        let manager = PluginManager::for_test_summaries(Vec::new());
        manager
            .set_test_inference_endpoints(vec![
                InferenceEndpointRoute {
                    plugin_name: "chat".into(),
                    endpoint_id: "chat".into(),
                    protocol: Some("openai_compatible".into()),
                    address: "http://127.0.0.1:1".into(),
                    models: vec!["same-model".into()],
                    observe_local_inference: false,
                },
                InferenceEndpointRoute {
                    plugin_name: "ocr".into(),
                    endpoint_id: "ocr".into(),
                    protocol: Some("document_ocr_v1".into()),
                    address: "http://127.0.0.1:2".into(),
                    models: vec!["same-model".into()],
                    observe_local_inference: false,
                },
            ])
            .await;
        let ocr = manager
            .inference_endpoint_for_request("same-model", "/mesh/v1/documents/ocr")
            .await
            .expect("lookup")
            .expect("OCR endpoint");
        assert_eq!(ocr.plugin_name, "ocr");
        let chat = manager
            .inference_endpoint_for_request("same-model", "/v1/chat/completions")
            .await
            .expect("lookup")
            .expect("chat endpoint");
        assert_eq!(chat.plugin_name, "chat");
        let named_backend = manager
            .inference_endpoint_for_model("same-model")
            .await
            .expect("lookup")
            .expect("chat backend");
        assert_eq!(named_backend.plugin_name, "chat");
    }

    /// Admission is descriptor-based and dispatch is protocol-based, so the
    /// class the advertisement carries has to match what dispatch offers the
    /// endpoint for.
    #[test]
    fn endpoint_workload_class_matches_dispatch_protocols() {
        assert_eq!(
            endpoint_workload_class(Some("OPENAI_COMPATIBLE")),
            ModelWorkloadClass::CausalGeneration
        );
        assert!(protocol_serves_path(
            Some("OpenAI_Compatible"),
            "/v1/chat/completions"
        ));
        assert_eq!(
            endpoint_workload_class(Some("document_ocr_v1")),
            ModelWorkloadClass::DocumentOcr
        );
        assert_eq!(
            endpoint_workload_class(Some("openai_compatible")),
            ModelWorkloadClass::CausalGeneration
        );
        assert_eq!(
            endpoint_workload_class(None),
            ModelWorkloadClass::CausalGeneration,
            "a protocol-less endpoint is a chat-compatible endpoint to the dispatcher"
        );
    }

    /// A task model is listed under `/skippy/v1/models`, so it has to be
    /// dispatchable on the Skippy mount too, and no chat provider may take a
    /// task request that shares its model name.
    #[test]
    fn task_contracts_serve_both_mounts_and_never_chat_paths() {
        for (protocol, mesh_path, skippy_path) in [
            (
                "document_ocr_v1",
                "/mesh/v1/documents/ocr",
                "/skippy/v1/documents/ocr",
            ),
            (
                "image_text_similarity_v1",
                "/mesh/v1/images/similarity",
                "/skippy/v1/images/similarity",
            ),
            (
                "depth_estimation_v1",
                "/mesh/v1/images/depth",
                "/skippy/v1/images/depth",
            ),
        ] {
            assert!(protocol_serves_path(Some(protocol), mesh_path));
            assert!(protocol_serves_path(Some(protocol), skippy_path));
            assert!(!protocol_serves_path(
                Some("openai_compatible"),
                skippy_path
            ));
            assert!(!protocol_serves_path(None, skippy_path));
        }
        // Image classification is published on the Skippy mount alone.
        assert!(!protocol_serves_path(
            Some("openai_compatible"),
            "/skippy/v1/images/classify"
        ));
    }

    /// Widening the shared task table to every task endpoint must not take the
    /// JSON task endpoints away from chat-compatible providers, and a declared
    /// task contract must not reach a JSON endpoint it does not serve.
    #[test]
    fn json_task_endpoints_keep_their_chat_fallback() {
        for path in [
            "/v1/embeddings",
            "/v1/rerank",
            "/v1/audio/speech",
            "/v1/audio/transcriptions",
            "/v1/realtime",
            "/v1/decisions",
        ] {
            assert!(
                protocol_serves_path(Some("openai_compatible"), path),
                "{path} stays reachable through chat compatibility"
            );
            assert!(protocol_serves_path(None, path), "{path}");
            assert!(
                !protocol_serves_path(Some("document_ocr_v1"), path),
                "{path} is not served by an OCR contract"
            );
            assert!(
                !protocol_serves_path(Some("depth_estimation_v1"), path),
                "{path} is not served by a depth contract"
            );
        }
    }

    /// The endpoint a client reaches on the advertised Skippy path is the one
    /// that declared the task contract, not a chat plugin under the same name.
    #[tokio::test]
    async fn skippy_task_path_dispatches_to_the_task_endpoint() {
        let manager = PluginManager::for_test_summaries(Vec::new());
        manager
            .set_test_inference_endpoints(vec![
                InferenceEndpointRoute {
                    plugin_name: "chat".into(),
                    endpoint_id: "chat".into(),
                    protocol: Some("openai_compatible".into()),
                    address: "http://127.0.0.1:1".into(),
                    models: vec!["same-model".into()],
                    observe_local_inference: false,
                },
                InferenceEndpointRoute {
                    plugin_name: "ocr".into(),
                    endpoint_id: "ocr".into(),
                    protocol: Some("document_ocr_v1".into()),
                    address: "http://127.0.0.1:2".into(),
                    models: vec!["same-model".into()],
                    observe_local_inference: false,
                },
            ])
            .await;
        let ocr = manager
            .inference_endpoint_for_request("same-model", "/skippy/v1/documents/ocr")
            .await
            .expect("lookup")
            .expect("OCR endpoint on the Skippy mount");
        assert_eq!(ocr.plugin_name, "ocr");
        let chat = manager
            .inference_endpoint_for_request("same-model", "/skippy/v1/documents/ocr?mode=fast")
            .await
            .expect("lookup");
        assert_eq!(
            chat.map(|endpoint| endpoint.plugin_name),
            Some("ocr".to_string()),
            "a query string must not change dispatch"
        );
    }

    #[test]
    fn typed_model_contracts_do_not_admit_chat_or_other_tasks() {
        for (protocol, path, class) in [
            (
                "transcription_v1",
                "/v1/audio/transcriptions",
                ModelWorkloadClass::SpeechRecognition,
            ),
            (
                "image_text_similarity_v1",
                "/mesh/v1/images/similarity",
                ModelWorkloadClass::ImageTextSimilarity,
            ),
            (
                "depth_estimation_v1",
                "/mesh/v1/images/depth",
                ModelWorkloadClass::DepthEstimation,
            ),
        ] {
            assert_eq!(endpoint_workload_class(Some(protocol)), class);
            assert!(protocol_serves_path(Some(protocol), path));
            assert!(!protocol_serves_path(
                Some(protocol),
                "/v1/chat/completions"
            ));
            assert!(!protocol_serves_path(
                Some(protocol),
                "/mesh/v1/documents/ocr"
            ));
            assert!(!is_chat_protocol(Some(protocol)));
        }
        assert!(protocol_serves_path(
            Some("transcription_v1"),
            "/v1/audio/translations"
        ));
        assert_eq!(
            endpoint_workload_class(Some("future_v1")),
            ModelWorkloadClass::Unknown
        );
    }

    /// Descriptor admission runs before dispatch, so a protocol may never
    /// advertise audio-to-text support for a path its own dispatch refuses:
    /// that admits the request on every node and peer, then fails it at the
    /// provider.
    #[test]
    fn audio_admission_never_outruns_protocol_dispatch() {
        for protocol in [
            None,
            Some("openai_compatible"),
            Some("transcription_v1"),
            Some("document_ocr_v1"),
            Some("image_text_similarity_v1"),
            Some("depth_estimation_v1"),
            Some("future_v1"),
        ] {
            let descriptor = plugin_inference_descriptor("shared-model", protocol, None);
            for path in ["/v1/audio/transcriptions", "/v1/audio/translations"] {
                assert!(
                    !descriptor_supports_audio_upload(&descriptor, path)
                        || protocol_serves_path(protocol, path),
                    "{protocol:?} is admitted for {path} but does not dispatch it"
                );
            }
        }
    }

    /// The transcription contract answers both audio-to-text endpoints, and
    /// its advertisement says so, so admission and dispatch agree on it.
    #[test]
    fn transcription_contract_advertises_both_audio_to_text_endpoints() {
        let descriptor = plugin_inference_descriptor("whisper", Some("transcription_v1"), None);
        assert_eq!(
            descriptor
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.workload_class),
            Some(ModelWorkloadClass::SpeechRecognition)
        );
        assert!(descriptor.capabilities.supports_audio_runtime());
        for path in ["/v1/audio/transcriptions", "/v1/audio/translations"] {
            assert!(
                descriptor_supports_audio_upload(&descriptor, path),
                "{path}"
            );
            assert!(
                protocol_serves_path(Some("transcription_v1"), path),
                "{path}"
            );
        }
        assert!(!protocol_serves_path(
            Some("transcription_v1"),
            "/v1/chat/completions"
        ));
    }
}
