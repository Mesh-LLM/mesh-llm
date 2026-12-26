//! Bounded request-summary metadata captured at trusted lifecycle boundaries.
//!
//! This intentionally retains classifications and selected identifiers only.
//! It never accepts raw paths, query strings, credentials, payloads, or
//! transport targets.

use mesh_llm_events::logging::envelope::{closed_method, closed_source};
use skippy_inference_api::InferenceFrontendRoute;

use super::policy::{RedactMode, apply_redaction};

mod caller_identity;

pub(crate) use caller_identity::{CallerPathType, authenticated_endpoint_id};

const MAX_REQUEST_METADATA_CHARS: usize = 64;

/// The small, privacy-safe metadata projection shared by active summaries,
/// durable summaries, and replay filtering.
#[derive(Clone, Debug, Default, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub(crate) struct RequestSummaryMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    route: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    caller_endpoint_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    caller_addr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    caller_path_type: Option<CallerPathType>,
    /// The host-minted per-exchange join-key other consumers of the
    /// exchange (plugins, the terminal event) can join on (`skippy_inference_api::hooks::ChatExchangeRoute::exchange_id`).
    /// `None` for a request that never dispatched through the
    /// exchange-tracked chat/responses path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exchange_id: Option<String>,
    #[serde(skip)]
    sent_exchange_id: Option<String>,
}

impl RequestSummaryMetadata {
    /// Build one metadata snapshot from bounded classifications or identifiers.
    pub(crate) fn from_parts(
        route: Option<&str>,
        model: Option<&str>,
        provider: Option<&str>,
        engine: Option<&str>,
    ) -> Self {
        Self {
            route: bounded_metadata(route),
            model: bounded_metadata(model),
            provider: bounded_metadata(provider),
            engine: bounded_metadata(engine),
            source: None,
            method: None,
            caller_endpoint_id: None,
            caller_addr: None,
            caller_path_type: None,
            exchange_id: None,
            sent_exchange_id: None,
        }
    }

    /// A metadata snapshot carrying only the exchange join-key — used to
    /// merge it in once known, at the terminal lifecycle event, without
    /// disturbing any other field already recorded for this request.
    pub(crate) fn with_exchange_id_only(exchange_id: &str) -> Self {
        Self {
            exchange_id: bounded_metadata(Some(exchange_id)),
            ..Self::default()
        }
    }

    pub(crate) fn with_source(mut self, source: Option<&str>) -> Self {
        self.source = source.and_then(bounded_source);
        self
    }

    pub(crate) fn with_method(mut self, method: Option<&str>) -> Self {
        self.method = method.and_then(bounded_method);
        self
    }

    /// Capture only the closed frontend route vocabulary. Unknown routes stay
    /// absent rather than retaining an arbitrary path.
    pub(crate) fn from_openai_frontend_route(route: InferenceFrontendRoute) -> Self {
        Self::from_parts(openai_route_label(route), None, None, None)
    }

    /// Classify a raw host ingress path through the same closed vocabulary as
    /// the embedded frontend. Query text is discarded before comparison and
    /// unknown paths are intentionally omitted.
    pub(crate) fn from_openai_ingress_path(client_path: &str) -> Self {
        let path = client_path
            .split_once('?')
            .map_or(client_path, |(path, _)| path);
        let route = match path {
            "/health" => Some("health"),
            "/healthz" => Some("healthz"),
            "/readyz" => Some("readyz"),
            "/v1/models" => Some("models"),
            "/v1/embeddings" => Some("embeddings"),
            "/v1/rerank" => Some("rerank"),
            "/v1/audio/speech" => Some("audio_speech"),
            "/v1/audio/transcriptions" => Some("audio_transcriptions"),
            "/v1/audio/translations" => Some("audio_translations"),
            "/v1/realtime" => Some("realtime"),
            "/v1/chat/completions" => Some("chat_completions"),
            "/v1/completions" => Some("completions"),
            "/v1/responses" => Some("responses"),
            "/v1/messages" => Some("messages"),
            "/v1/messages/count_tokens" => Some("messages_count_tokens"),
            "/v1/systemone" | "/systemone" => Some("system_one"),
            "/v1/decisions" => Some("decisions"),
            // Mesh task contracts live outside `/v1/`, which is reserved for
            // OpenAI-shaped endpoints. An admitted task request that reaches no
            // arm here records no route at all, so it reads in the logs as an
            // unknown path — exactly what an operator cannot afford when the
            // task itself is the thing they are trying to trace.
            "/mesh/v1/documents/ocr" | "/skippy/v1/documents/ocr" => Some("document_ocr"),
            "/mesh/v1/images/similarity" | "/skippy/v1/images/similarity" => {
                Some("image_text_similarity")
            }
            "/mesh/v1/images/depth" | "/skippy/v1/images/depth" => Some("depth_estimation"),
            "/skippy/v1/images/classify" => Some("image_classification"),
            _ => None,
        };
        Self::from_parts(route, None, None, None)
    }

    pub(crate) fn route(&self) -> Option<&str> {
        self.route.as_deref()
    }

    pub(crate) fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    pub(crate) fn provider(&self) -> Option<&str> {
        self.provider.as_deref()
    }

    pub(crate) fn engine(&self) -> Option<&str> {
        self.engine.as_deref()
    }

    pub(crate) fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }

    pub(crate) fn method(&self) -> Option<&str> {
        self.method.as_deref()
    }

    pub(crate) fn exchange_id(&self) -> Option<&str> {
        self.exchange_id.as_deref()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.route.is_none()
            && self.model.is_none()
            && self.provider.is_none()
            && self.engine.is_none()
            && self.source.is_none()
            && self.method.is_none()
            && self.caller_endpoint_id.is_none()
            && self.caller_addr.is_none()
            && self.caller_path_type.is_none()
            && self.exchange_id.is_none()
    }

    /// Preserve the first truthful value for each field. A later source can
    /// fill a missing classification but cannot overwrite an earlier one.
    /// Hold the exchange id the caller was sent until the request ends. A
    /// re-pick replaces it, and nothing else names the request meanwhile.
    pub(crate) fn hold_sent_exchange_id(&mut self, exchange_id: &str) {
        self.sent_exchange_id = bounded_metadata(Some(exchange_id));
    }

    /// The held id becomes the request's exchange id, to be persisted once.
    pub(crate) fn settle_sent_exchange_id(&mut self) {
        if let Some(sent) = self.sent_exchange_id.take() {
            self.exchange_id = Some(sent);
        }
    }

    pub(crate) fn merge_missing(&mut self, update: Self) -> bool {
        let Self {
            route,
            model,
            provider,
            engine,
            source,
            method,
            caller_endpoint_id,
            caller_addr,
            caller_path_type,
            exchange_id,
            sent_exchange_id: _,
        } = update;
        let mut changed = false;
        changed |= merge_field(&mut self.route, route);
        changed |= merge_field(&mut self.model, model);
        changed |= merge_field(&mut self.provider, provider);
        changed |= merge_field(&mut self.engine, engine);
        changed |= merge_field(&mut self.source, source);
        changed |= merge_field(&mut self.method, method);
        if self.sent_exchange_id.is_none() {
            changed |= merge_field(&mut self.exchange_id, exchange_id);
        }
        changed |= self.merge_missing_caller(caller_endpoint_id, caller_addr, caller_path_type);
        changed
    }
}

/// Project known endpoints to fixed log labels; unknown paths contribute no label.
const fn openai_route_label(route: InferenceFrontendRoute) -> Option<&'static str> {
    match route {
        InferenceFrontendRoute::Health => Some("health"),
        InferenceFrontendRoute::Healthz => Some("healthz"),
        InferenceFrontendRoute::Readyz => Some("readyz"),
        InferenceFrontendRoute::Models => Some("models"),
        InferenceFrontendRoute::Embeddings => Some("embeddings"),
        InferenceFrontendRoute::Rerank => Some("rerank"),
        InferenceFrontendRoute::AudioSpeech => Some("audio_speech"),
        InferenceFrontendRoute::AudioTranscriptions => Some("audio_transcriptions"),
        InferenceFrontendRoute::AudioTranslations => Some("audio_translations"),
        InferenceFrontendRoute::ChatCompletions => Some("chat_completions"),
        InferenceFrontendRoute::Completions => Some("completions"),
        InferenceFrontendRoute::Responses => Some("responses"),
        InferenceFrontendRoute::Decisions => Some("decisions"),
        InferenceFrontendRoute::Messages => Some("messages"),
        InferenceFrontendRoute::MessagesCountTokens => Some("messages_count_tokens"),
        InferenceFrontendRoute::SystemOne => Some("system_one"),
        InferenceFrontendRoute::Realtime => Some("realtime"),
        InferenceFrontendRoute::Unknown => None,
    }
}

fn merge_field(current: &mut Option<String>, update: Option<String>) -> bool {
    if current.is_none() && update.is_some() {
        *current = update;
        true
    } else {
        false
    }
}

fn bounded_metadata(value: Option<&str>) -> Option<String> {
    let value = value?.trim();
    let (value, mode) = apply_redaction(value);
    if matches!(mode, RedactMode::FullRedact) || !is_safe_metadata(&value) {
        return None;
    }
    let value = value
        .chars()
        .take(MAX_REQUEST_METADATA_CHARS)
        .collect::<String>();
    (!value.is_empty()).then_some(value)
}

fn bounded_source(value: &str) -> Option<String> {
    closed_source(value)
}

fn bounded_method(value: &str) -> Option<String> {
    // Unrecognized or empty methods classify as OTHER so the method field is
    // never silently missing; recognized methods keep their normalized value.
    closed_method(value).or(Some("OTHER".to_owned()))
}

fn is_safe_metadata(value: &str) -> bool {
    let bytes = value.as_bytes();
    let windows_path = bytes.len() > 1 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic();
    !value.starts_with('/')
        && !value.starts_with("~/")
        && !windows_path
        && !value.contains('\\')
        && !value.contains('?')
        && !value.contains("://")
        && !value.contains("../")
        && value.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(character, '-' | '_' | '.' | '/' | ':' | '@' | '#' | '+')
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_keeps_only_bounded_identifier_vocabulary() {
        let metadata = RequestSummaryMetadata::from_parts(
            Some("/private/operator/path?token=secret"),
            Some("acme/model:Q4_K_M#low-ctx"),
            Some("Bearer credential"),
            Some("raw_ingress"),
        );

        assert!(metadata.route().is_none());
        assert_eq!(metadata.model(), Some("acme/model:Q4_K_M#low-ctx"));
        assert!(metadata.provider().is_none());
        assert_eq!(metadata.engine(), Some("raw_ingress"));
        assert!(metadata.source().is_none());
    }

    #[test]
    fn openai_ingress_classification_never_retains_raw_path_or_query() {
        let metadata =
            RequestSummaryMetadata::from_openai_ingress_path("/v1/responses?token=secret");
        assert_eq!(metadata.route(), Some("responses"));
        assert_eq!(
            RequestSummaryMetadata::from_openai_ingress_path("/systemone").route(),
            Some("system_one")
        );
        assert!(
            RequestSummaryMetadata::from_openai_ingress_path("/private/path?token=secret")
                .is_empty()
        );
    }

    /// Non-chat ingress and embedded frontend use the same bounded route labels.
    #[test]
    fn non_chat_ingress_labels_match_frontend_without_retaining_query() {
        for (path, route) in [
            ("/v1/embeddings", InferenceFrontendRoute::Embeddings),
            ("/v1/rerank", InferenceFrontendRoute::Rerank),
            ("/v1/audio/speech", InferenceFrontendRoute::AudioSpeech),
            (
                "/v1/audio/transcriptions",
                InferenceFrontendRoute::AudioTranscriptions,
            ),
            (
                "/v1/audio/translations",
                InferenceFrontendRoute::AudioTranslations,
            ),
            ("/v1/realtime", InferenceFrontendRoute::Realtime),
        ] {
            for suffix in ["", "?token=secret"] {
                let metadata =
                    RequestSummaryMetadata::from_openai_ingress_path(&format!("{path}{suffix}"));
                assert_eq!(metadata.route(), openai_route_label(route));
                assert!(metadata.route().is_some());
                assert!(metadata.model().is_none());
            }
        }
    }

    /// Mesh task routes are labelled even though they sit outside `/v1/`.
    ///
    /// The retired `/v1/` task paths are asserted as unlabelled on purpose:
    /// Mesh matches the request path to a workload class and then forwards that
    /// same path to the plugin, so a rename that lands on one side only must be
    /// visible here rather than presenting as a silent `404` in production.
    #[test]
    fn mesh_task_routes_are_labelled_beyond_the_openai_surface() {
        for (path, route) in [
            ("/mesh/v1/documents/ocr", "document_ocr"),
            ("/mesh/v1/images/similarity", "image_text_similarity"),
            ("/mesh/v1/images/depth", "depth_estimation"),
            ("/skippy/v1/documents/ocr", "document_ocr"),
            ("/skippy/v1/images/similarity", "image_text_similarity"),
            ("/skippy/v1/images/depth", "depth_estimation"),
            ("/skippy/v1/images/classify", "image_classification"),
        ] {
            for suffix in ["", "?trace=1"] {
                let metadata =
                    RequestSummaryMetadata::from_openai_ingress_path(&format!("{path}{suffix}"));
                assert_eq!(metadata.route(), Some(route));
                assert!(metadata.model().is_none());
            }
        }
        for retired in [
            "/v1/documents/ocr",
            "/v1/images/similarity",
            "/v1/images/depth",
        ] {
            assert!(RequestSummaryMetadata::from_openai_ingress_path(retired).is_empty());
        }
    }

    /// Every label this layer can produce must survive the presentation
    /// envelope's own closed vocabulary.
    ///
    /// The two vocabularies are separate lists, so a route added here without a
    /// matching arm there is silently dropped and the request presents as an
    /// unknown path — the exact failure the task labels exist to prevent.
    #[test]
    fn every_ingress_label_survives_the_presentation_vocabulary() {
        for path in [
            "/health",
            "/healthz",
            "/readyz",
            "/v1/models",
            "/v1/embeddings",
            "/v1/rerank",
            "/v1/audio/speech",
            "/v1/audio/transcriptions",
            "/v1/audio/translations",
            "/v1/realtime",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/systemone",
            "/systemone",
            "/v1/decisions",
            "/mesh/v1/documents/ocr",
            "/mesh/v1/images/similarity",
            "/mesh/v1/images/depth",
            "/skippy/v1/documents/ocr",
            "/skippy/v1/images/similarity",
            "/skippy/v1/images/depth",
            "/skippy/v1/images/classify",
        ] {
            let label = RequestSummaryMetadata::from_openai_ingress_path(path)
                .route()
                .unwrap_or_else(|| panic!("{path} has no label"))
                .to_owned();
            let presented =
                mesh_llm_events::logging::envelope::CanonicalPresentationContext::from_parts(
                    Some(&label),
                    Some("direct_http"),
                    None,
                    None,
                    None,
                    None,
                );
            assert_eq!(
                presented.route(),
                Some(label.as_str()),
                "{path} is labelled '{label}' but the presentation vocabulary drops it"
            );
            assert_ne!(
                presented.request_kind(),
                "unknown",
                "{path} is labelled '{label}' but no request kind claims it"
            );
        }
    }

    #[test]
    fn source_and_method_keep_only_closed_values() {
        let metadata = RequestSummaryMetadata::from_parts(None, None, None, None)
            .with_source(Some("direct_http"))
            .with_method(Some("post"));
        assert_eq!(metadata.source(), Some("direct_http"));
        assert_eq!(metadata.method(), Some("POST"));
        // Unknown source values are discarded entirely.
        assert!(
            RequestSummaryMetadata::from_parts(None, None, None, None)
                .with_source(Some("10.0.0.1"))
                .is_empty()
        );
        assert_eq!(
            RequestSummaryMetadata::from_parts(None, None, None, None)
                .with_method(Some("PATCH"))
                .method(),
            Some("PATCH")
        );
        // Unrecognized or empty methods classify as OTHER rather than being
        // silently dropped, so the method field is never absent.
        assert_eq!(
            RequestSummaryMetadata::from_parts(None, None, None, None)
                .with_method(Some(""))
                .method(),
            Some("OTHER")
        );
    }
}
