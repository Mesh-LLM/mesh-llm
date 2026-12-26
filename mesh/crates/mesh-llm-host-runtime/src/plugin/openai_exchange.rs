//! Bridges the two real OpenAI-exchange dispatch paths (see
//! `mesh/docs/plugins/openai-exchange-lifecycle-design-note.md`, #1331 M1/M2) to
//! an out-of-process plugin over the existing `PluginMeshEvent::Channel`
//! transport, so a plugin sees one unified stream regardless of which
//! in-process Rust hook interface produced an event.

#[cfg(test)]
use skippy_inference_api::chat::ChatCompletionRequest;
use std::sync::Arc;

use async_trait::async_trait;
use serde::Serialize;
use skippy_inference_api::{
    CapsuleMarker, ChatCompletionOutcome, ChatExchangeRoute, InferenceHookPolicy,
    generation::GenerationRequest, generation::GenerationResponse,
};

use super::PluginManager;

/// The single mesh channel both dispatch paths publish to.
pub const OPENAI_EXCHANGE_CHANNEL: &str = "openai.exchange.v1";

/// Which real dispatch path produced an [`OpenAiExchangeEnvelope`] — the two
/// paths M1 found are disjoint and don't share a request type, so the
/// envelope carries this instead of assuming one shape fits both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiExchangeDispatchPath {
    /// `skippy-inference-api`'s typed `InferenceHookPolicy`/`HookedInferenceBackend` seam.
    TypedFrontend,
    /// The raw-proxy ingress (`network/openai/ingress.rs`), used for
    /// plugin-served models; never sees a typed `GenerationRequest`.
    RawProxy,
    /// The raw-proxy ingress routes this exchange to a peer on the mesh
    /// rather than serving it locally (`route_missing_local_model`'s
    /// remote-mesh branch). This node is the requester/router, not the
    /// server, for the exchange this envelope describes — a downstream
    /// plugin must not treat it as the served-side event.
    RemoteMesh,
    /// A plugin's virtual model answered this exchange. The model calls its
    /// turn made are exchanges of their own, each naming this one in
    /// [`OpenAiExchangeEnvelope::parent_exchange_id`], so this node must not
    /// be taken for the server of a concrete model here.
    VirtualModel,
}

/// Which moment in an exchange's lifecycle an [`OpenAiExchangeEnvelope`]
/// reports — the same two moments [`InferenceHookPolicy::on_effective_chat_completion`]
/// and [`InferenceHookPolicy::on_chat_completion_terminal`] already observe for
/// path 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiExchangePhase {
    EffectiveRequest,
    Terminal,
}

/// What the host actually knows, at serve time, about *what ran, at what
/// fidelity, on whose hardware* for one exchange — the proof-of-inference
/// provenance a downstream capsule attests over (advances #1233's digest
/// advertisement). Every field is either a real value the host holds for the
/// served model/node, or omitted (serialized only `if Some`) when the host
/// genuinely does not know it for this exchange — never a fabricated string.
///
/// Sourced entirely from state the local [`mesh::Node`](crate::mesh::Node)
/// already holds for the served model and this host's hardware survey (see
/// the raw-proxy dispatch callsite in `network/openai/ingress.rs`): model
/// metadata comes from the served-model descriptor (`ServedModelMetadata`:
/// `quant`, `architecture`, `native_context_length`, `identity_hash`,
/// revision/repository), and hardware comes from the node's startup hardware
/// survey (`gpu_name`, `hostname`, `is_soc`, `advertised_memory`). No raw
/// prompt or response text is carried — provenance only.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ServingProvenance {
    /// The node that actually served the inference. On a host-served
    /// terminal this is this host's own mesh endpoint id; on a `RemoteMesh`
    /// terminal it is the peer the routing node observed deliver the
    /// exchange (never the routing node itself).
    pub served_by_node_id: String,
    /// Serving host name, when the hardware survey resolved one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
    /// Model quantization format as the served-model descriptor reports it
    /// (e.g. `"Q4_K_M"`), from `ServedModelMetadata.quant`. Omitted when the
    /// descriptor carries no quant (unquantized weights, or metadata absent).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    /// Model architecture / family (e.g. `"llama"`), from
    /// `ServedModelMetadata.architecture`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    /// Native context length (n_ctx) the served weights advertise, from
    /// `ServedModelMetadata.native_context_length`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
    /// Human-readable parameter size (e.g. `"7B"`), from
    /// `ServedModelMetadata.parameter_size`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameter_size: Option<String>,
    /// Transformer layer count, from `ServedModelMetadata.layer_count`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer_count: Option<u32>,
    /// Content-addressed identity hash of the served model artifact, from
    /// `ServedModelIdentity.identity_hash` — a digest of the actual model
    /// identity (not a hash of the model *name* string). Omitted when the
    /// descriptor did not resolve one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_identity_hash: Option<String>,
    /// Canonical model reference (e.g. `repo@rev/file`), from
    /// `ServedModelIdentity.canonical_ref`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_canonical_ref: Option<String>,
    /// Source revision (git commit / tag) of the served model, from
    /// `ServedModelIdentity.revision`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_revision: Option<String>,
    /// From `ServedModelIdentity.weights_digest` — see that field's doc
    /// comment for what it is a digest over. Omitted exactly when the
    /// descriptor carries no digest; never a fabricated or zeroed value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights_digest: Option<String>,
    /// GPU display name from this host's startup hardware survey
    /// (`Node.gpu_name`). Omitted on CPU-only hosts or where no accelerator
    /// was enumerated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    /// Enumerated accelerator VRAM capacity in bytes this host advertised
    /// (`Node.advertised_memory.total_bytes`) — the sum of device VRAM, or
    /// the unified working set on SoCs. Omitted when nothing was enumerated
    /// (a bare CPU host advertising only via an explicit cap has no real
    /// enumerated figure to report).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_bytes: Option<u64>,
    /// Whether the serving host is a unified-memory SoC (Apple Silicon and
    /// similar), from the hardware survey (`Node.is_soc`) — the honest
    /// device signal this host has (it does not carry a separate cpu/cuda/
    /// metal enum on the served-model path).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_soc: Option<bool>,
    /// The mesh node that asked this host to serve the exchange, hex-encoded.
    /// Set only when the request arrived over a mesh connection, from that
    /// connection's own QUIC-authenticated remote `EndpointId`: the HTTP
    /// tunnel (`network/tunnel/inbound_http.rs`). Never from
    /// anything the request carries, so a client cannot set or spoof it.
    /// Omitted for a request that reached this node's local API directly (no
    /// requesting mesh node) and on every non-host-served path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_by_node_id: Option<String>,
}

/// The real token accounting the host observed for a served exchange, from
/// the dispatch outcome's
/// [`RespondedWithUsage`](crate::network::openai::transport::RouteDispatchOutcome::RespondedWithUsage)
/// (the served backend's own OpenAI-shaped `usage` object). Present on a
/// terminal envelope only when the served response actually carried usage;
/// omitted (never zeroed) when the dispatch produced no usage — so a
/// downstream plugin can seal the REAL token counts of a host-served
/// real-weights exchange rather than a stub's zeros. Every field is a real
/// count the host read off the wire; nothing is fabricated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExchangeUsage {
    pub prompt_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_prompt_tokens: Option<u64>,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

/// The digests a host-served exchange yields over its response, captured at
/// the JSON-relay delivery point (or, on a streamed delivery, assembled from
/// the chunks actually sent to the client — see the streaming relay's own
/// doc comment for what "assembled" means there). Threaded as a `Copy` bundle
/// of raw SHA-256 bytes so the outcome enums it rides stay `Copy`; hex-encoded
/// only when attached to the wire envelope.
///
/// Every field is honest-optional: `tool_calls`/`reasoning` are `None` (never
/// a digest over an empty list) when the response carried none. `response`
/// is `None` only where no response body was captured to digest at all — a
/// streamed delivery with nothing to assemble, or a non-JSON body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExchangeOutputDigests {
    /// Digest over the full response body JSON, same construction as
    /// [`request_body_digest`] (`stringify_floats` + JCS + SHA-256, no
    /// absent-field normalization) applied to the response instead of the
    /// request.
    pub response: Option<[u8; 32]>,
    /// Digest over the flattened `tool_calls` array across the response's
    /// assistant message(s) (or, on a streamed delivery, the tool-call deltas
    /// assembled across chunks). `None` when the model emitted none — never a
    /// digest over `[]`.
    pub tool_calls: Option<[u8; 32]>,
    /// Digest over the model's `reasoning_content` chunk(s), when the model
    /// emitted any. `None` (honest absence) for a response that carried none.
    pub reasoning: Option<[u8; 32]>,
    /// The response body carried a top-level non-null `error` member, as an
    /// OpenAI-style error envelope does. A backend can send one under HTTP 200,
    /// so the status alone cannot tell the terminal event the exchange failed.
    /// Never serialized: it only lets the host class the terminal event.
    pub error_body: bool,
}

impl ExchangeOutputDigests {
    /// Compute the response / tool_calls / reasoning digests over a served
    /// OpenAI chat-completion (or Responses-API) response body, at a point the
    /// caller holds the whole body in hand. A body that does not parse as JSON
    /// — or that carries an integer the Python reference refuses to digest
    /// (see [`checked_canonical_digest_bytes`]) — yields an all-`None` bundle
    /// rather than a fabricated digest or one the reference would never
    /// produce.
    pub fn from_response_body(body: &[u8]) -> Self {
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
            return Self::default();
        };
        Self::from_response_value_with_source(&value, Some(body))
    }

    /// As [`Self::from_response_body`], over an already-parsed response value
    /// — the entry point the streaming assembler uses once it has built the
    /// equivalent of a served response from the chunks it observed. The
    /// assembler's value was rebuilt from parsed chunks, so it has no original
    /// bytes to lex; the parsed-value safe-integer check still applies.
    pub(crate) fn from_response_value(value: &serde_json::Value) -> Self {
        Self::from_response_value_with_source(value, None)
    }

    /// Mark the bundle when the body the client actually received (a
    /// Responses or Anthropic reshape of the served chat completion) is an
    /// error envelope, while the digests stay those of the served body. The
    /// host can fail an exchange the backend answered with a plausible 200.
    #[must_use]
    pub(crate) fn with_client_visible_error(mut self, client_body: &[u8]) -> Self {
        self.error_body |= serde_json::from_slice::<serde_json::Value>(client_body)
            .is_ok_and(|value| value.get("error").is_some_and(|error| !error.is_null()));
        self
    }

    fn from_response_value_with_source(
        value: &serde_json::Value,
        source_json: Option<&[u8]>,
    ) -> Self {
        // One refusal covers all three digests: the tool-call and reasoning
        // arrays are extracted from this same body, so a body holding an
        // integer the reference refuses cannot yield a trustworthy digest for
        // any of them.
        let error_body = value.get("error").is_some_and(|error| !error.is_null());
        let Some(response) = checked_canonical_digest_bytes(value, source_json) else {
            return Self {
                error_body,
                ..Self::default()
            };
        };
        let tool_calls = collect_response_tool_calls(value);
        let reasoning = collect_response_reasoning(value);
        Self {
            response: Some(response),
            tool_calls: (!tool_calls.is_empty())
                .then(|| canonical_digest_bytes(&serde_json::Value::Array(tool_calls))),
            reasoning: (!reasoning.is_empty())
                .then(|| canonical_digest_bytes(&serde_json::Value::Array(reasoning))),
            error_body,
        }
    }

    /// True when the bundle carries at least one real digest or the
    /// error-body marker — callers only keep it on the outcome and attach it
    /// to the terminal envelope then, so an all-`None` bundle never adds empty
    /// fields.
    pub fn has_any(&self) -> bool {
        self.response.is_some()
            || self.tool_calls.is_some()
            || self.reasoning.is_some()
            || self.error_body
    }
}

/// Flatten the model's tool calls across the served response, in order.
/// Covers both shapes the host can serve:
///
/// - chat completions: `choices[].message.tool_calls` (the host-served single
///   response has one choice; this tolerates more);
/// - the Responses API, where the calls are `output[]` items of type
///   `function_call` (`name` / `arguments` / `call_id`) instead.
///
/// Returns an empty vec — never a synthetic entry — when the response carried
/// none in either shape.
fn collect_response_tool_calls(response: &serde_json::Value) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    if let Some(choices) = response.get("choices").and_then(|c| c.as_array()) {
        for choice in choices {
            if let Some(tool_calls) = choice
                .get("message")
                .and_then(|m| m.get("tool_calls"))
                .and_then(|t| t.as_array())
            {
                out.extend(tool_calls.iter().cloned());
            }
        }
    }
    if let Some(items) = response.get("output").and_then(|o| o.as_array()) {
        for item in items {
            if item.get("type").and_then(|t| t.as_str()) == Some("function_call") {
                out.push(item.clone());
            }
        }
    }
    out
}

/// Collect the `reasoning_content` chunks across every assistant
/// `choices[].message`. Empty — yielding an absent digest — when no message
/// surfaced reasoning, the honest case for a non-reasoning model.
fn collect_response_reasoning(response: &serde_json::Value) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    if let Some(choices) = response.get("choices").and_then(|c| c.as_array()) {
        for choice in choices {
            if let Some(reasoning) = choice
                .get("message")
                .and_then(|m| m.get("reasoning_content"))
                .filter(|r| !r.is_null())
                .filter(|r| !matches!(r, serde_json::Value::String(s) if s.is_empty()))
            {
                out.push(reasoning.clone());
            }
        }
    }
    out
}
/// The class of a terminal exchange that did not complete. A coarse reason a
/// record can state without content; the host's finer causes stay in its own
/// logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExchangeFailureClass {
    /// A 402: the gate (or the peer's gate) wants payment first.
    PaymentRequired,
    /// Refused before or instead of serving: a policy denial, a failed
    /// required hook, or another 4xx.
    Refused,
    /// The backend or route failed: a 5xx, a transport failure, or a stream
    /// that ended before its body did.
    UpstreamError,
    /// A deadline expired (408, 504 or a route timeout).
    Timeout,
    /// The exchange ended with no answer: the client or stream went away.
    Dropped,
}

/// The wire shape both dispatch paths publish on [`OPENAI_EXCHANGE_CHANNEL`].
/// Deliberately independent of `skippy_inference_api`'s typed request/response —
/// the raw-proxy path never has one — so one shape covers both paths without
/// either being forced into the other's type.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OpenAiExchangeEnvelope {
    /// Stable per-exchange id, minted when the dispatch path admits the
    /// request. Shared by an exchange's `EffectiveRequest` and `Terminal`
    /// envelopes (and mirrored into the transport `correlation_id`), so a
    /// plugin can pair the two events for one exchange even when concurrent
    /// requests on the same model are in flight.
    pub exchange_id: String,
    /// The `exchange_id` of the virtual-model exchange whose turn made this
    /// model call, on both envelopes of the nested exchange. The host states
    /// it from its own record of the turn; nothing a client sends can set it.
    /// Absent for a request no virtual-model turn made, and for a nested call
    /// the host cannot tie to one turn (the plugin's SDK predates
    /// `invocation_callbacks.v1`). The `TypedFrontend` path never sets it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_exchange_id: Option<String>,
    pub dispatch_path: OpenAiExchangeDispatchPath,
    pub phase: OpenAiExchangePhase,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    /// What ran, at what fidelity, on whose hardware — see [`ServingProvenance`].
    /// Present on a `Terminal` envelope only when the exchange was served
    /// locally (this node's own weights, not a plugin endpoint) AND the
    /// dispatch outcome was an actual 2xx response (`Responded`/
    /// `RespondedWithUsage`); `None` on effective-request envelopes, on the
    /// plugin-served path regardless of status (a plugin endpoint can proxy
    /// anywhere — none of this node's own hardware/weights identity is
    /// honest to attach to it), and on any non-2xx terminal envelope (a
    /// denial/error before dispatch, a 503, or a dropped/failed connection) —
    /// those served nothing, so there is nothing this field can honestly
    /// report.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serving_provenance: Option<ServingProvenance>,
    /// The real token usage the served backend reported for this exchange (see
    /// [`ExchangeUsage`]). Present on a terminal envelope on either dispatch
    /// path whenever the dispatch outcome carried the backend's real token
    /// counts (`RespondedWithUsage`), regardless of status; `None` on
    /// effective-request envelopes and wherever the dispatch produced no usage
    /// (a plugin-served stub, a denial, or a non-usage-bearing backend).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ExchangeUsage>,
    /// The canonical JSON-DIGEST (`HEX(SHA-256(JCS(stringify_floats(body))))`
    /// — see [`request_body_digest`]) of the REAL request body this host
    /// actually dispatched. This is the one fact a downstream capsule needs
    /// to bind its `agent_input_digest` to the real bytes: the terminal event
    /// otherwise carries provenance and usage but nothing tying the sealed
    /// capsule to *what was asked*. Present on a terminal envelope on either
    /// dispatch path (host-served or plugin-served) whenever the host held a
    /// parsed JSON request body; `None` when it did not (never a fabricated
    /// digest). No raw prompt text is carried — only its digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_digest: Option<String>,
    /// The canonical JSON-DIGEST of the REAL response body the host served for
    /// this exchange — same construction as [`request_digest`](Self::request_digest)
    /// applied to the response instead of the request. On a streamed delivery
    /// this covers the response the host actually assembled from the chunks it
    /// sent to the client, not a per-chunk partial (see the streaming relay's
    /// own doc comment for how that assembly works). `None` on effective-request
    /// envelopes and wherever the host captured no response body to digest —
    /// never fabricated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_digest: Option<String>,
    /// The canonical JSON-DIGEST of the flattened `tool_calls` array the model
    /// emitted on this exchange, same construction as `request_digest`. Present
    /// only when the model emitted at least one tool call; `None` — never a
    /// digest over `[]` — when it emitted none, so a plugin can never misread
    /// absence as "asserted zero tool calls". No raw arguments text is carried,
    /// only the digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls_digest: Option<String>,
    /// The canonical JSON-DIGEST of the model's `reasoning_content` chunk(s) on
    /// this exchange, same construction as `request_digest`. Present only when
    /// the model surfaced reasoning; `None` (honest null) for a non-reasoning
    /// model — never fabricated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_digest: Option<String>,
    /// Why this exchange did not complete, on a `Terminal` envelope the
    /// raw-proxy, remote-mesh and virtual-model paths publish — see
    /// [`ExchangeFailureClass`].
    /// Absent there when the exchange completed. The typed-frontend path does
    /// not set it, so on that path absence says nothing, and no other phase
    /// carries it. `status` alone cannot say this: a stream cut after its 200
    /// headers terminates with status 200.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_class: Option<ExchangeFailureClass>,
    /// The mesh node that asked, as lowercase hex of its endpoint id (the
    /// encoding `serving_provenance.requested_by_node_id` uses), on a
    /// raw-proxy terminal for an exchange that did not complete or that a
    /// plugin endpoint served. A host-served 2xx exchange states it inside
    /// `serving_provenance`; a failed or plugin-served one carries no
    /// provenance, so this is how a plugin learns who asked. Absent for a
    /// request that did not come over the mesh and on every other envelope.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_by_node_id: Option<String>,
    /// The id of the plugin whose inference endpoint served this exchange, on a
    /// raw-proxy terminal for an exchange a plugin endpoint (an openai-endpoint
    /// backend or any other plugin-served model) served with a 2xx; a
    /// failed exchange never carries it. The model is
    /// the provider's statement, not checked by the host. Absent on every
    /// other envelope, so a plugin can tell a plugin-served exchange from one
    /// the host served itself.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub served_by_plugin: Option<String>,
}

impl OpenAiExchangeEnvelope {
    pub fn effective(
        exchange_id: impl Into<String>,
        dispatch_path: OpenAiExchangeDispatchPath,
        model: impl Into<String>,
    ) -> Self {
        Self {
            exchange_id: exchange_id.into(),
            parent_exchange_id: None,
            dispatch_path,
            phase: OpenAiExchangePhase::EffectiveRequest,
            model: model.into(),
            status: None,
            serving_provenance: None,
            usage: None,
            request_digest: None,
            response_digest: None,
            tool_calls_digest: None,
            reasoning_digest: None,
            failure_class: None,
            requested_by_node_id: None,
            served_by_plugin: None,
        }
    }

    pub fn terminal(
        exchange_id: impl Into<String>,
        dispatch_path: OpenAiExchangeDispatchPath,
        model: impl Into<String>,
        status: Option<u16>,
    ) -> Self {
        Self {
            exchange_id: exchange_id.into(),
            parent_exchange_id: None,
            dispatch_path,
            phase: OpenAiExchangePhase::Terminal,
            model: model.into(),
            status,
            serving_provenance: None,
            usage: None,
            request_digest: None,
            response_digest: None,
            tool_calls_digest: None,
            reasoning_digest: None,
            failure_class: None,
            requested_by_node_id: None,
            served_by_plugin: None,
        }
    }

    /// Attach the virtual-model exchange this one is nested under (see
    /// [`parent_exchange_id`](Self::parent_exchange_id)); `None` leaves it
    /// absent.
    #[must_use]
    pub fn with_parent_exchange_id(mut self, parent_exchange_id: Option<&str>) -> Self {
        self.parent_exchange_id = parent_exchange_id.map(str::to_string);
        self
    }

    /// Attach the serving provenance the host resolved for this exchange. A
    /// small builder rather than a wider constructor so the two existing
    /// callsites that already pass six positional args aren't churned, and so
    /// the raw-proxy path can add provenance in one readable line after it has
    /// gathered it from the node.
    #[must_use]
    pub fn with_serving_provenance(mut self, provenance: ServingProvenance) -> Self {
        self.serving_provenance = Some(provenance);
        self
    }

    /// Attach the real token usage the served backend reported. Mirrors
    /// [`Self::with_serving_provenance`] — a small builder so the host-served
    /// raw-proxy path can add the REAL counts it read off the dispatch outcome
    /// in one readable line, without churning the positional `terminal`
    /// constructor. Only ever called with real usage; the field stays `None`
    /// when the dispatch produced none.
    #[must_use]
    pub fn with_usage(mut self, usage: ExchangeUsage) -> Self {
        self.usage = Some(usage);
        self
    }

    /// Attach the canonical JSON-DIGEST of the REAL request body this host
    /// dispatched, so a downstream capsule can bind its `agent_input_digest` to
    /// the real bytes. Mirrors the other builders — a small one-liner the
    /// raw-proxy host-served path calls after it has the request body in hand.
    /// Only ever called with a real digest computed by [`request_body_digest`];
    /// the field stays `None` when the host held no parsed body.
    #[must_use]
    pub fn with_request_digest(mut self, digest: String) -> Self {
        self.request_digest = Some(digest);
        self
    }

    /// Attach the failure class of a terminal exchange that did not complete
    /// (see [`failure_class`](Self::failure_class)); `None` leaves it absent.
    #[must_use]
    pub fn with_failure_class(mut self, failure_class: Option<ExchangeFailureClass>) -> Self {
        // Terminal only, as the field's contract says.
        self.failure_class = failure_class.filter(|_| self.phase == OpenAiExchangePhase::Terminal);
        self
    }

    /// Attach the asking mesh node (see
    /// [`requested_by_node_id`](Self::requested_by_node_id)); `None` leaves it
    /// absent.
    #[must_use]
    pub fn with_requested_by_node_id(mut self, requested_by_node_id: Option<&str>) -> Self {
        self.requested_by_node_id = requested_by_node_id.map(str::to_string);
        self
    }

    /// Attach the serving plugin's id (see
    /// [`served_by_plugin`](Self::served_by_plugin)); `None` leaves it absent.
    #[must_use]
    pub fn with_served_by_plugin(mut self, served_by_plugin: Option<&str>) -> Self {
        self.served_by_plugin = served_by_plugin.map(str::to_string);
        self
    }

    /// Attach the response / tool_calls / reasoning digests computed over the
    /// REAL served response (see [`ExchangeOutputDigests`]). Hex-encodes each
    /// raw digest onto the wire. Only the digests the bundle actually carries
    /// are set — an absent tool_calls/reasoning digest stays absent (honest
    /// null), never fabricated. A no-op for an all-`None` bundle, so a
    /// non-JSON or unassembled body adds nothing.
    #[must_use]
    pub fn with_output_digests(mut self, digests: ExchangeOutputDigests) -> Self {
        if let Some(digest) = digests.response {
            self.response_digest = Some(hex::encode(digest));
        }
        if let Some(digest) = digests.tool_calls {
            self.tool_calls_digest = Some(hex::encode(digest));
        }
        if let Some(digest) = digests.reasoning {
            self.reasoning_digest = Some(hex::encode(digest));
        }
        self
    }

    /// Effective-request envelope for the `RemoteMesh` dispatch path.
    pub fn effective_remote_mesh(exchange_id: impl Into<String>, model: impl Into<String>) -> Self {
        Self::effective(exchange_id, OpenAiExchangeDispatchPath::RemoteMesh, model)
    }

    /// Terminal envelope for the `RemoteMesh` dispatch path: a routing node
    /// observing (not serving) an exchange it forwarded to a peer.
    ///
    /// `serving_provenance`/`usage`/`request_digest`/the output digests are
    /// not set by this constructor. The routing node attaches, through the
    /// builders, only what it observed itself
    /// (`network/openai/ingress/exchange_events.rs::remote_delivered_terminal`): the peer it
    /// saw deliver as `serving_provenance.served_by_node_id` (every hardware
    /// and model field stays absent, since this node never touched them), the
    /// digest of the request body it forwarded, and the digests over the
    /// response bytes it relayed. `usage` is never attached here.
    pub fn terminal_remote_mesh(
        exchange_id: impl Into<String>,
        model: impl Into<String>,
        status: Option<u16>,
    ) -> Self {
        Self::terminal(
            exchange_id,
            OpenAiExchangeDispatchPath::RemoteMesh,
            model,
            status,
        )
    }
}

mod canonical_digest;
pub use canonical_digest::request_body_digest;
use canonical_digest::{canonical_digest_bytes, checked_canonical_digest_bytes};

/// Publishes [`OpenAiExchangeEnvelope`]s to whatever is subscribed on
/// [`OPENAI_EXCHANGE_CHANNEL`] — an out-of-process plugin in production, a
/// recording double in tests. Fire-and-forget by design, mirroring
/// [`InferenceHookPolicy`]'s own observer methods: exchange delivery to a
/// plugin must never affect whether the client's own request succeeds.
#[async_trait]
pub trait OpenAiExchangeChannel: Send + Sync + 'static {
    async fn publish(&self, event: &OpenAiExchangeEnvelope);

    /// Whether anything is actually listening on [`OPENAI_EXCHANGE_CHANNEL`]
    /// right now. Lets a caller skip the work that only exists to build an
    /// event (canonicalizing and hashing a request body, cloning a
    /// served-model descriptor) before finding out `publish` had nowhere to
    /// send it. Defaults to `true` — a test double with no subscriber
    /// concept (e.g. a recording channel) should behave as it always has.
    async fn has_subscriber(&self) -> bool {
        true
    }
}

#[async_trait]
impl OpenAiExchangeChannel for PluginManager {
    async fn publish(&self, event: &OpenAiExchangeEnvelope) {
        let body = match serde_json::to_vec(event) {
            Ok(body) => body,
            Err(error) => {
                tracing::warn!(%error, "failed to serialize openai exchange event");
                return;
            }
        };
        if let Err(error) = self
            .broadcast_channel_message(
                OPENAI_EXCHANGE_CHANNEL,
                "application/json",
                body,
                &event.exchange_id,
            )
            .await
        {
            tracing::warn!(%error, "failed to publish openai exchange event to plugins");
        }
    }

    async fn has_subscriber(&self) -> bool {
        self.any_plugin_declares_mesh_channel(OPENAI_EXCHANGE_CHANNEL)
            .await
    }
}

/// Bridges path 1 (`skippy-inference-api`'s typed hook seam) to
/// [`OpenAiExchangeChannel`], so an out-of-process plugin observes the same
/// effective-request/terminal events this crate's `MeshAutoHookPolicy`
/// already sees in-process. Compose alongside other [`InferenceHookPolicy`]
/// implementors rather than in place of them — this bridge only observes and
/// mints capsule markers, it never mutates or denies a request.
pub struct OpenAiExchangeHookBridge {
    channel: Arc<dyn OpenAiExchangeChannel>,
}

impl OpenAiExchangeHookBridge {
    pub fn new(channel: Arc<dyn OpenAiExchangeChannel>) -> Self {
        Self { channel }
    }
}

#[async_trait]
impl InferenceHookPolicy for OpenAiExchangeHookBridge {
    async fn on_effective_chat_completion(
        &self,
        _request: &GenerationRequest,
        route: &ChatExchangeRoute,
    ) {
        self.channel
            .publish(&OpenAiExchangeEnvelope::effective(
                route.exchange_id.clone(),
                OpenAiExchangeDispatchPath::TypedFrontend,
                route.model.clone(),
            ))
            .await;
    }

    async fn on_chat_completion_terminal(
        &self,
        request: &GenerationRequest,
        exchange_id: &str,
        outcome: &ChatCompletionOutcome<'_>,
    ) {
        let status = match outcome {
            ChatCompletionOutcome::Success { .. } => Some(200),
            ChatCompletionOutcome::Error { status, .. }
            | ChatCompletionOutcome::Denied { status, .. } => Some(*status),
            // `ChatCompletionOutcome::Cancelled` and any future variant:
            // no HTTP response was produced, so there's nothing to report
            // beyond a status-free terminal event.
            _ => None,
        };
        self.channel
            .publish(&OpenAiExchangeEnvelope::terminal(
                exchange_id,
                OpenAiExchangeDispatchPath::TypedFrontend,
                request.model.clone(),
                status,
            ))
            .await;
    }

    /// Reference nonce sourcing for the rung-ladder response leg: a
    /// client-contributed `client_nonce` (landing in `request.extra` via the
    /// wire adapter's preserved extension bag, the same mechanism `mesh_hooks`
    /// already uses) wins; absent that, a `fallback-` nonce is minted.
    async fn capsule_marker_for_response(
        &self,
        request: &GenerationRequest,
        response: &GenerationResponse,
    ) -> Option<CapsuleMarker> {
        let nonce = request
            .extra
            .get("client_nonce")
            .and_then(|value| value.as_str())
            .map_or_else(|| format!("fallback-{}", response.id), str::to_string);
        Some(CapsuleMarker {
            capsule_id: format!("capsule-{}", response.id),
            nonce,
        })
    }
}

/// A publish sink that records every envelope it receives instead of
/// delivering it anywhere — shared by this module's own tests (path 1, the
/// typed frontend hook bridge) and `network::openai::ingress`'s tests (path
/// 2, the raw-proxy terminal builder), so both dispatch paths can assert on
/// exactly what a subscribing plugin would have seen without spinning one
/// up.
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Mutex;

    use async_trait::async_trait;

    use super::{OpenAiExchangeChannel, OpenAiExchangeEnvelope};

    #[derive(Default)]
    pub(crate) struct RecordingChannel {
        events: Mutex<Vec<OpenAiExchangeEnvelope>>,
    }

    impl RecordingChannel {
        pub(crate) fn events(&self) -> Vec<OpenAiExchangeEnvelope> {
            self.events.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl OpenAiExchangeChannel for RecordingChannel {
        async fn publish(&self, event: &OpenAiExchangeEnvelope) {
            self.events.lock().unwrap().push(event.clone());
        }
    }
}

#[cfg(test)]
mod parent_exchange_tests;

#[cfg(test)]
mod tests {
    use skippy_inference_api::{
        ChatCompletionOutcome, HookedInferenceBackend, InferenceBackend, Usage,
    };

    use super::test_support::RecordingChannel;
    use super::*;

    struct EchoBackend;

    #[async_trait]
    impl InferenceBackend for EchoBackend {
        async fn models(
            &self,
        ) -> skippy_inference_api::InferenceResult<Vec<skippy_inference_api::ModelObject>> {
            Ok(Vec::new())
        }

        async fn chat_completion(
            &self,
            request: GenerationRequest,
        ) -> skippy_inference_api::InferenceResult<GenerationResponse> {
            Ok(GenerationResponse::new(
                request.model,
                "ok",
                Usage::new(1, 1),
            ))
        }

        async fn chat_completion_stream(
            &self,
            _request: GenerationRequest,
            _context: skippy_inference_api::InferenceRequestContext,
        ) -> skippy_inference_api::InferenceResult<
            skippy_inference_api::generation::GenerationEventStream,
        > {
            Ok(Box::pin(futures_util::stream::empty()))
        }
    }

    fn chat_request(model: &str) -> GenerationRequest {
        serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
        .into()
    }

    /// Reference: a full request through `HookedInferenceBackend` wired with
    /// this bridge publishes both the effective-request and terminal events
    /// on the typed-frontend path, sharing one exchange id. The bridge still
    /// mints the response's capsule marker for the router; the channel events
    /// do not carry it.
    #[tokio::test]
    async fn typed_frontend_path_publishes_effective_and_terminal_events() {
        let channel = Arc::new(RecordingChannel::default());
        let bridge = Arc::new(OpenAiExchangeHookBridge::new(channel.clone()));
        let hooked = HookedInferenceBackend::new(Arc::new(EchoBackend), bridge);

        let response = hooked
            .chat_completion(chat_request("gpt-mesh"))
            .await
            .expect("backend call succeeds");

        let events = channel.events();
        assert_eq!(events.len(), 2, "one effective-request, one terminal");

        assert_eq!(
            events[0].dispatch_path,
            OpenAiExchangeDispatchPath::TypedFrontend
        );
        assert_eq!(events[0].phase, OpenAiExchangePhase::EffectiveRequest);
        assert_eq!(events[0].model, "gpt-mesh");

        assert_eq!(events[1].phase, OpenAiExchangePhase::Terminal);
        assert_eq!(events[1].status, Some(200));
        assert!(!events[0].exchange_id.is_empty());
        assert_eq!(events[0].exchange_id, events[1].exchange_id);
        assert!(
            response.capsule_marker.is_some(),
            "the router still gets its marker"
        );
    }

    /// A denial never reaches the backend, so there is no response — the
    /// bridge's own terminal handling (not a stand-in) must still publish a
    /// terminal event carrying the denial status.
    #[tokio::test]
    async fn denied_outcome_publishes_a_terminal_event() {
        let channel = Arc::new(RecordingChannel::default());
        let bridge = OpenAiExchangeHookBridge::new(channel.clone());
        let request = chat_request("gpt-mesh");
        let denial = ChatCompletionOutcome::Denied {
            status: 400,
            reason: "denied by policy",
        };

        bridge
            .on_chat_completion_terminal(&request, "exchange-1", &denial)
            .await;

        let events = channel.events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].exchange_id, "exchange-1");
        assert_eq!(events[0].status, Some(400));
    }

    /// The exact scenario `TerminalGuard` (in `skippy-inference-api`) exists to
    /// close: the backend future never returns, so `HookedInferenceBackend`
    /// reports `ChatCompletionOutcome::Cancelled` instead of nothing — this
    /// bridge must still publish a terminal event for it, with no status to
    /// report.
    #[tokio::test]
    async fn cancelled_outcome_publishes_a_status_free_terminal_event() {
        let channel = Arc::new(RecordingChannel::default());
        let bridge = OpenAiExchangeHookBridge::new(channel.clone());
        let request = chat_request("gpt-mesh");

        bridge
            .on_chat_completion_terminal(&request, "exchange-1", &ChatCompletionOutcome::Cancelled)
            .await;

        let events = channel.events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].phase, OpenAiExchangePhase::Terminal);
        assert!(events[0].status.is_none());
    }

    struct DelayedBackend {
        delay: std::time::Duration,
    }

    #[async_trait]
    impl InferenceBackend for DelayedBackend {
        async fn models(
            &self,
        ) -> skippy_inference_api::InferenceResult<Vec<skippy_inference_api::ModelObject>> {
            Ok(Vec::new())
        }

        async fn chat_completion(
            &self,
            request: GenerationRequest,
        ) -> skippy_inference_api::InferenceResult<GenerationResponse> {
            tokio::time::sleep(self.delay).await;
            Ok(GenerationResponse::new(
                request.model,
                "ok",
                Usage::new(1, 1),
            ))
        }

        async fn chat_completion_stream(
            &self,
            _request: GenerationRequest,
            _context: skippy_inference_api::InferenceRequestContext,
        ) -> skippy_inference_api::InferenceResult<
            skippy_inference_api::generation::GenerationEventStream,
        > {
            Ok(Box::pin(futures_util::stream::empty()))
        }
    }

    /// Two concurrent exchanges on the same model must not be pairable by
    /// mere arrival order — the terminal event for the exchange with the
    /// shorter backend delay lands before the effective event of neither
    /// exchange lines up with it positionally. Only matching `exchange_id`
    /// correctly recovers each exchange's own effective/terminal pair.
    #[tokio::test(start_paused = true)]
    async fn concurrent_exchanges_on_the_same_model_pair_by_exchange_id_not_by_arrival_order() {
        let channel = Arc::new(RecordingChannel::default());
        let bridge = Arc::new(OpenAiExchangeHookBridge::new(channel.clone()));
        let slow = HookedInferenceBackend::new(
            Arc::new(DelayedBackend {
                delay: std::time::Duration::from_millis(50),
            }),
            bridge.clone(),
        );
        let fast = HookedInferenceBackend::new(
            Arc::new(DelayedBackend {
                delay: std::time::Duration::from_millis(1),
            }),
            bridge,
        );

        let (slow_result, fast_result) = tokio::join!(
            slow.chat_completion(chat_request("gpt-mesh")),
            fast.chat_completion(chat_request("gpt-mesh")),
        );
        slow_result.expect("slow exchange succeeds");
        fast_result.expect("fast exchange succeeds");

        let events = channel.events();
        assert_eq!(events.len(), 4, "two effective + two terminal events");
        assert_eq!(events[0].phase, OpenAiExchangePhase::EffectiveRequest);
        assert_eq!(events[1].phase, OpenAiExchangePhase::EffectiveRequest);
        assert_eq!(events[2].phase, OpenAiExchangePhase::Terminal);
        assert_eq!(events[3].phase, OpenAiExchangePhase::Terminal);
        assert_ne!(
            events[0].exchange_id, events[1].exchange_id,
            "each exchange mints its own id"
        );

        // The fast exchange finishes first, so its terminal event (index 2)
        // is adjacent to the slow exchange's effective event (index 0) by
        // position — but it must still pair with the fast effective event
        // (index 1) by id, and the slow terminal (index 3) with the slow
        // effective (index 0).
        assert_eq!(
            events[2].exchange_id, events[1].exchange_id,
            "fast exchange's terminal event pairs with its own effective event"
        );
        assert_eq!(
            events[3].exchange_id, events[0].exchange_id,
            "slow exchange's terminal event pairs with its own effective event"
        );
    }

    /// A terminal envelope with serving provenance serializes the known fields
    /// and OMITS the unknown ones (never a fabricated `null` or empty string) —
    /// this is the honesty contract a downstream capsule relies on: a field
    /// that is present is a real host fact, a field that is absent is genuinely
    /// unknown, not zeroed.
    #[test]
    fn terminal_carries_serving_provenance_and_omits_unknown_fields() {
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-1",
            OpenAiExchangeDispatchPath::RawProxy,
            "hermes-2-pro-mistral-7b",
            Some(200),
        )
        .with_serving_provenance(ServingProvenance {
            served_by_node_id: "node-abc".to_string(),
            hostname: Some("host-1".to_string()),
            quantization: Some("Q4_K_M".to_string()),
            architecture: Some("llama".to_string()),
            context_length: Some(8192),
            parameter_size: Some("7B".to_string()),
            layer_count: Some(32),
            model_identity_hash: Some("abc123".to_string()),
            model_canonical_ref: None,
            model_revision: None,
            weights_digest: None,
            gpu: None,
            vram_bytes: None,
            is_soc: Some(true),
            requested_by_node_id: None,
        });

        let value = serde_json::to_value(&envelope).expect("serialize");
        let prov = &value["serving_provenance"];
        assert_eq!(prov["served_by_node_id"], "node-abc");
        assert_eq!(prov["quantization"], "Q4_K_M");
        assert_eq!(prov["architecture"], "llama");
        assert_eq!(prov["context_length"], 8192);
        assert_eq!(prov["layer_count"], 32);
        assert_eq!(prov["is_soc"], true);
        // Unknown facts are ABSENT (omitted), not fabricated as null/empty.
        assert!(prov.get("model_canonical_ref").is_none());
        assert!(prov.get("model_revision").is_none());
        assert!(prov.get("weights_digest").is_none());
        assert!(prov.get("gpu").is_none());
        assert!(prov.get("vram_bytes").is_none());
    }

    /// A terminal envelope whose serving provenance resolved a real load-time
    /// weights digest carries it on the wire — the field this consumer exists
    /// to thread onto the exchange (see `mesh::weights_digest_for_file`'s
    /// module doc for what the digest is over).
    #[test]
    fn terminal_carries_weights_digest_when_present() {
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-1",
            OpenAiExchangeDispatchPath::RawProxy,
            "hermes-2-pro-mistral-7b",
            Some(200),
        )
        .with_serving_provenance(ServingProvenance {
            served_by_node_id: "node-abc".to_string(),
            hostname: None,
            quantization: None,
            architecture: None,
            context_length: None,
            parameter_size: None,
            layer_count: None,
            model_identity_hash: None,
            model_canonical_ref: None,
            model_revision: None,
            weights_digest: Some(
                "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                    .to_string(),
            ),
            gpu: None,
            vram_bytes: None,
            is_soc: None,
            requested_by_node_id: None,
        });

        let value = serde_json::to_value(&envelope).expect("serialize");
        assert_eq!(
            value["serving_provenance"]["weights_digest"],
            "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    /// An effective-request envelope carries NO serving provenance (the field
    /// is omitted entirely), so the block is a terminal-only, served-exchange
    /// fact — never claimed before the exchange actually ran.
    #[test]
    fn effective_envelope_has_no_serving_provenance() {
        let envelope =
            OpenAiExchangeEnvelope::effective("exch-1", OpenAiExchangeDispatchPath::RawProxy, "m");
        assert!(envelope.serving_provenance.is_none());
        let value = serde_json::to_value(&envelope).expect("serialize");
        assert!(value.get("serving_provenance").is_none());
    }

    /// The real token usage the host-served path reads off its dispatch outcome
    /// rides the terminal envelope, so a downstream plugin can seal the REAL
    /// counts of a host-served real-weights exchange instead of a stub's zeros.
    #[test]
    fn terminal_carries_real_usage_when_attached() {
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-usage",
            OpenAiExchangeDispatchPath::RawProxy,
            "llama-3.2-3b-instruct",
            Some(200),
        )
        .with_usage(ExchangeUsage {
            prompt_tokens: 42,
            cached_prompt_tokens: Some(10),
            completion_tokens: 6,
            total_tokens: 48,
        });

        let value = serde_json::to_value(&envelope).expect("serialize");
        assert_eq!(value["usage"]["prompt_tokens"], 42);
        assert_eq!(value["usage"]["cached_prompt_tokens"], 10);
        assert_eq!(value["usage"]["completion_tokens"], 6);
        assert_eq!(value["usage"]["total_tokens"], 48);
    }

    /// A terminal envelope with no usage attached OMITS the `usage` key entirely
    /// (never a fabricated all-zero object) — the same honesty contract the
    /// serving-provenance fields hold: absent means genuinely unknown.
    #[test]
    fn terminal_omits_usage_when_none_attached() {
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-no-usage",
            OpenAiExchangeDispatchPath::RawProxy,
            "some-plugin-model",
            Some(200),
        );
        let value = serde_json::to_value(&envelope).expect("serialize");
        assert!(value.get("usage").is_none());
    }

    /// A terminal envelope carrying a real request digest serializes it, and it
    /// survives a round-trip — the one fact a downstream capsule binds its
    /// `agent_input_digest` to.
    #[test]
    fn terminal_carries_request_digest_when_attached() {
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-rd",
            OpenAiExchangeDispatchPath::RawProxy,
            "llama-3.2-3b-instruct",
            Some(200),
        )
        .with_request_digest("deadbeef".to_string());
        let value = serde_json::to_value(&envelope).expect("serialize");
        assert_eq!(value["request_digest"], "deadbeef");
    }

    /// No request digest attached -> the key is omitted entirely (never a
    /// fabricated empty digest), same honesty contract as usage/provenance.
    #[test]
    fn terminal_omits_request_digest_when_none_attached() {
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-no-rd",
            OpenAiExchangeDispatchPath::RawProxy,
            "m",
            Some(200),
        );
        let value = serde_json::to_value(&envelope).expect("serialize");
        assert!(value.get("request_digest").is_none());
    }

    // --- RemoteMesh / RawProxy envelope shapes ---
    //
    // Shape tests only — these call envelope constructors directly and assert
    // on the fields they set. They do NOT invoke `route_missing_local_model`
    // or `try_route_plugin_model`, so they would still pass if the publish
    // calls inside those routing functions were deleted. Real end-to-end
    // publish coverage (including both envelopes being emitted) lives in
    // `ingress_tests::tests`.

    /// The channel envelope carries no payload-specific fields: the ones it used
    /// to (`capsule_id`, `capsule_id_provenance`, `nonce`, `nonce_source`,
    /// `twin_bracket_id`) and `served_attempt`, which lives on the lifecycle
    /// events, never serialize on any constructor's output.
    #[test]
    fn envelopes_carry_no_retired_fields() {
        for envelope in [
            OpenAiExchangeEnvelope::effective("e1", OpenAiExchangeDispatchPath::RawProxy, "model"),
            OpenAiExchangeEnvelope::terminal(
                "e2",
                OpenAiExchangeDispatchPath::TypedFrontend,
                "model",
                Some(200),
            ),
            OpenAiExchangeEnvelope::effective_remote_mesh("e3", "model"),
            OpenAiExchangeEnvelope::terminal_remote_mesh("e4", "model", Some(200)),
        ] {
            let value = serde_json::to_value(&envelope).expect("serialize");
            for retired in [
                "capsule_id",
                "capsule_id_provenance",
                "nonce",
                "nonce_source",
                "twin_bracket_id",
                "served_attempt",
            ] {
                assert!(value.get(retired).is_none(), "{retired}: {value}");
            }
        }
    }

    /// Verifies the envelope constructor shape for the RawProxy effective +
    /// terminal pair: both envelopes carry `RawProxy` dispatch path (the
    /// raw-proxy path never runs through `skippy-inference-api`'s
    /// `InferenceHookPolicy`, so no marker is minted).
    ///
    /// // Shape test only — does not invoke the routing function.
    /// // Real publish coverage is in ingress_tests::tests.
    #[tokio::test]
    async fn envelope_shape_raw_proxy_effective_and_terminal_have_no_marker() {
        let channel = RecordingChannel::default();

        channel
            .publish(&OpenAiExchangeEnvelope::effective(
                "exch-rp-1",
                OpenAiExchangeDispatchPath::RawProxy,
                "acme/plugin-model",
            ))
            .await;
        channel
            .publish(&OpenAiExchangeEnvelope::terminal(
                "exch-rp-1",
                OpenAiExchangeDispatchPath::RawProxy,
                "acme/plugin-model",
                Some(200),
            ))
            .await;

        let events = channel.events();
        assert_eq!(events.len(), 2, "one effective-request, one terminal");

        assert_eq!(
            events[0].dispatch_path,
            OpenAiExchangeDispatchPath::RawProxy
        );
        assert_eq!(events[0].phase, OpenAiExchangePhase::EffectiveRequest);

        assert_eq!(
            events[1].dispatch_path,
            OpenAiExchangeDispatchPath::RawProxy
        );
        assert_eq!(events[1].phase, OpenAiExchangePhase::Terminal);
        assert_eq!(events[1].exchange_id, events[0].exchange_id);
        assert_eq!(events[1].status, Some(200));
    }

    /// A response with plain assistant content and no tool_calls/reasoning
    /// yields a real response digest but honestly absent tool_calls/reasoning
    /// digests — never a digest over an empty list. The response digest uses
    /// the SAME construction as [`request_body_digest`]: computing it directly
    /// over the parsed value must match what the bundle produced.
    #[test]
    fn output_digests_response_present_and_tool_calls_reasoning_absent_when_none() {
        let body = br#"{"id":"x","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}"#;
        let value: serde_json::Value = serde_json::from_slice(body).unwrap();
        let digests = ExchangeOutputDigests::from_response_body(body);
        assert_eq!(
            digests.response.map(hex::encode),
            request_body_digest(&value, None),
            "response digest must be the same construction as request_body_digest"
        );
        assert!(digests.tool_calls.is_none());
        assert!(digests.reasoning.is_none());
    }

    /// A top-level non-null `error` member marks the body as an error envelope
    /// whatever the HTTP status; a null `error` (the Responses API's completed
    /// shape) and a body without one do not. The marker alone keeps the bundle
    /// "present" so the outcome carries it.
    #[test]
    fn output_digests_mark_a_top_level_error_body() {
        let error = ExchangeOutputDigests::from_response_body(
            br#"{"error":{"message":"boom","type":"server_error"}}"#,
        );
        assert!(error.error_body);
        assert!(error.has_any());
        let null_error = ExchangeOutputDigests::from_response_body(
            br#"{"id":"r","status":"completed","error":null}"#,
        );
        assert!(!null_error.error_body);
        let plain = ExchangeOutputDigests::from_response_body(br#"{"id":"c","choices":[]}"#);
        assert!(!plain.error_body);
        assert!(!ExchangeOutputDigests::default().has_any());
        // An integer the reference refuses to digest leaves no digest at all,
        // yet the error marker must survive on its own.
        let undigestable =
            ExchangeOutputDigests::from_response_body(br#"{"error":{"code":9007199254740993}}"#);
        assert!(undigestable.response.is_none());
        assert!(undigestable.error_body);
        assert!(undigestable.has_any());
    }

    /// When the model emits a tool call, `tool_calls` is present and equals the
    /// same digest construction applied directly to the flattened tool_calls
    /// array — proving the per-field digest is not some ad-hoc scheme.
    #[test]
    fn output_digests_tool_calls_present_when_model_emits_tool_calls() {
        let tool_call = serde_json::json!({
            "id": "call_1",
            "type": "function",
            "function": {"name": "web_search", "arguments": "{\"query\":\"mesh\"}"}
        });
        let body = serde_json::json!({
            "id": "x",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "", "tool_calls": [tool_call.clone()]},
                "finish_reason": "tool_calls",
            }],
        });
        let digests =
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&body).unwrap());
        let expected = request_body_digest(&serde_json::Value::Array(vec![tool_call]), None)
            .expect("tool_calls array digests");
        assert_eq!(digests.tool_calls.map(hex::encode), Some(expected));
    }

    /// When the model surfaces `reasoning_content`, `reasoning` is present and
    /// equals the same construction applied to the collected reasoning chunks.
    #[test]
    fn output_digests_reasoning_present_when_model_emits_reasoning() {
        let body = serde_json::json!({
            "id": "x",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "42", "reasoning_content": "let me think"},
                "finish_reason": "stop",
            }],
        });
        let digests =
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&body).unwrap());
        let expected = request_body_digest(
            &serde_json::Value::Array(vec![serde_json::json!("let me think")]),
            None,
        )
        .expect("reasoning array digests");
        assert_eq!(digests.reasoning.map(hex::encode), Some(expected));
    }

    /// A response body carrying an explicit `null` for an optional field must
    /// digest to a DIFFERENT `response` value than the same body with that
    /// field omitted — the `request_body_digest_does_not_normalize_absent_fields`
    /// pattern, applied to the response side. Proves this digest does not
    /// silently collapse "explicitly unset" and "never sent".
    #[test]
    fn output_digests_response_does_not_normalize_absent_fields() {
        let with_null = br#"{"id":"x","choices":[{"index":0,"message":{"role":"assistant","content":"hi","tool_calls":null},"finish_reason":"stop"}]}"#;
        let without = br#"{"id":"x","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#;
        let with_null_digest = ExchangeOutputDigests::from_response_body(with_null).response;
        let without_digest = ExchangeOutputDigests::from_response_body(without).response;
        assert_ne!(
            with_null_digest, without_digest,
            "an explicit null field must not normalize away against an omitted field"
        );
    }

    /// [mesh-B6-up-disclosure-jcs-float-rust] A real llama.cpp `timings` block,
    /// shared (as identical literal JSON text) with a future browser-JCS parity
    /// test in `mesh-llm-ui`'s `canonical.ts` port — keep the two in sync
    /// character-for-character if either changes.
    const LLAMA_CPP_TIMINGS_FIXTURE: &str = r#"{"id":"chatcmpl-mesh-1","object":"chat.completion","created":1700000000,"model":"llama-3.2-3b-instruct","choices":[{"index":0,"message":{"role":"assistant","content":"hi there"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15},"timings":{"prompt_n":10,"prompt_ms":123.456,"prompt_per_token_ms":12.3456,"prompt_per_second":81.0,"predicted_n":5,"predicted_ms":234.567,"predicted_per_token_ms":46.9134,"predicted_per_second":21.3169}}"#;

    /// [mesh-B6-up-disclosure-jcs-float-rust] A real llama.cpp `timings` block
    /// is full of non-integer floats (`prompt_ms`, `predicted_per_second`,
    /// ...), including `prompt_per_second: 81.0` — a WHOLE-NUMBER float, which
    /// exercises the case a naive fix could get wrong (JSON `81.0` and `81`
    /// both parse to the same f64; only the source token's `.` tells
    /// `stringify_floats`'s `is_f64()` check to take the float branch and
    /// stringify to `"81.0"`, not `"81"`). Pins `response`'s digest so a
    /// browser-side JCS port can be asserted equal to it on the SAME fixture
    /// text.
    #[test]
    fn response_digest_over_real_llama_cpp_timings_floats() {
        let body = LLAMA_CPP_TIMINGS_FIXTURE.as_bytes();
        let digests = ExchangeOutputDigests::from_response_body(body);
        let response_hex = hex::encode(digests.response.expect("response digest present"));
        assert_eq!(
            response_hex, "310c30eaf2fd8af96968a4b9bce21c5ae0232a731956c93f270e8d249bd21b27",
            "response digest over a real llama.cpp timings block (see doc comment)"
        );
    }

    /// [mesh-B6-up-disclosure-jcs-float-rust] No-regression companion: an
    /// integer-only response body (no floats at all) digests unaffected by the
    /// whole-number-float stringification above. Deliberately asymmetric with
    /// the fixture above — reverting the `stringify_floats` whole-number fix
    /// must turn the timings-fixture test red while leaving this one green,
    /// since it has no floats to mis-stringify.
    #[test]
    fn response_digest_over_integer_only_body_unchanged() {
        let body = br#"{"id":"x","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}"#;
        let digests = ExchangeOutputDigests::from_response_body(body);
        let response_hex = hex::encode(digests.response.expect("response digest present"));
        assert_eq!(
            response_hex, "660e8a56afa6b1cdf4b088c0c42be7f6af958b28492b7583d6676a684dbe5bd7",
            "response digest over an integer-only body (see doc comment)"
        );
    }

    /// Same non-normalization property, one level down: two tool_calls arrays
    /// differing only by an explicit `null` field inside one element vs that
    /// field being omitted must produce different `tool_calls` digests.
    #[test]
    fn output_digests_tool_calls_does_not_normalize_absent_fields() {
        let with_null = serde_json::json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}, "index_hint": null}
            ]}, "finish_reason": "tool_calls"}]
        });
        let without = serde_json::json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]}, "finish_reason": "tool_calls"}]
        });
        let with_null_digest =
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&with_null).unwrap())
                .tool_calls;
        let without_digest =
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&without).unwrap())
                .tool_calls;
        assert_ne!(with_null_digest, without_digest);
    }

    /// A Responses-API body carries the model's calls as `output[]` items of
    /// type `function_call`, not as chat `message.tool_calls`. The host serves
    /// both shapes, so `tool_calls_digest` has to be populated for the
    /// Responses shape too — an absent digest there would be indistinguishable
    /// from "the model emitted no calls".
    #[test]
    fn output_digests_tool_calls_present_for_a_responses_api_function_call() {
        let call = serde_json::json!({
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": "{\"city\":\"Sydney\"}",
            "status": "completed"
        });
        let body = serde_json::json!({
            "id": "resp_1",
            "object": "response",
            "status": "completed",
            "output": [
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "checking"}
                ]},
                call.clone()
            ]
        });
        let digests =
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&body).unwrap());
        assert!(digests.response.is_some());
        assert_eq!(
            digests.tool_calls,
            Some(canonical_digest_bytes(&serde_json::Value::Array(vec![
                call
            ]))),
            "the Responses function_call item itself is what gets flattened"
        );

        // A Responses body that called no tool still omits the digest.
        let no_calls = serde_json::json!({
            "id": "resp_2",
            "object": "response",
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "no tools needed"}
            ]}]
        });
        assert!(
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&no_calls).unwrap())
                .tool_calls
                .is_none()
        );
    }

    /// A served response is not more trustworthy than a request body: the
    /// numbers in it come from the model. An integer *literal* outside the
    /// reference's safe range anywhere in the body must omit every digest in
    /// the bundle, not publish one the reference would have raised on. (An
    /// integer-looking sequence inside a JSON *string* — e.g. tool-call
    /// arguments — is not a literal and does not trigger this.)
    #[test]
    fn output_digests_omit_every_digest_for_a_body_with_an_unsafe_integer() {
        let body = serde_json::json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"}
                    }],
                    "reasoning_content": "thinking"
                },
                "finish_reason": "tool_calls",
                "logprobs": 9_007_199_254_740_993_i64
            }]
        });
        let digests =
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&body).unwrap());
        assert_eq!(digests, ExchangeOutputDigests::default());
        assert!(!digests.has_any());

        // A body whose numeric literals are all inside the safe range still
        // digests, including one whose *string* holds an out-of-range integer.
        let safe = serde_json::json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "f", "arguments": "{\"n\": 9007199254740993}"}}
                ]},
                "finish_reason": "tool_calls",
                "logprobs": 9_007_199_254_740_991_i64
            }]
        });
        assert!(
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&safe).unwrap())
                .has_any()
        );
    }

    /// An integer literal above `u64::MAX` is rounded to an `f64` by
    /// `serde_json` before any value-level check can see it, so the
    /// response path lexes the original bytes exactly as the request path
    /// does.
    #[test]
    fn output_digests_omit_every_digest_for_an_integer_literal_above_u64_max() {
        let body = br#"{"id":"resp_1","object":"response","output":[{"type":"function_call","name":"f","arguments":"{}","call_id":"c","n":18446744073709551616}]}"#;
        let digests = ExchangeOutputDigests::from_response_body(body);
        assert_eq!(digests, ExchangeOutputDigests::default());
        assert!(!digests.has_any());
    }

    /// `with_output_digests` on an all-`None` bundle (a non-JSON or unassembled
    /// body) must leave all three envelope fields `None` — a builder that
    /// unconditionally sets `Some(...)` regardless of the bundle's own
    /// `None`s would fail this.
    #[test]
    fn with_output_digests_is_a_no_op_for_an_all_none_bundle() {
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-nod",
            OpenAiExchangeDispatchPath::RawProxy,
            "m",
            Some(200),
        )
        .with_output_digests(ExchangeOutputDigests::default());
        assert!(envelope.response_digest.is_none());
        assert!(envelope.tool_calls_digest.is_none());
        assert!(envelope.reasoning_digest.is_none());
    }

    /// The three output digests round-trip onto a terminal envelope as
    /// lowercase-hex, and an absent one (reasoning, here) is omitted entirely
    /// rather than serialized as `null`.
    #[test]
    fn terminal_carries_output_digests_and_omits_absent_ones() {
        let body = serde_json::json!({
            "id": "x",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]}, "finish_reason": "tool_calls"}]
        });
        let digests =
            ExchangeOutputDigests::from_response_body(&serde_json::to_vec(&body).unwrap());
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-od",
            OpenAiExchangeDispatchPath::RawProxy,
            "llama-3.2-3b-instruct",
            Some(200),
        )
        .with_output_digests(digests);
        let value = serde_json::to_value(&envelope).expect("serialize");
        assert!(value["response_digest"].is_string());
        assert_eq!(
            value["tool_calls_digest"],
            hex::encode(digests.tool_calls.expect("tool_calls digest present"))
        );
        assert!(value.get("reasoning_digest").is_none());
    }

    /// No output digests attached at all -> all three keys are omitted
    /// entirely, the same honesty contract as `request_digest`/usage/provenance.
    #[test]
    fn terminal_omits_output_digests_when_none_attached() {
        let envelope = OpenAiExchangeEnvelope::terminal(
            "exch-no-od",
            OpenAiExchangeDispatchPath::RawProxy,
            "m",
            Some(200),
        );
        let value = serde_json::to_value(&envelope).expect("serialize");
        assert!(value.get("response_digest").is_none());
        assert!(value.get("tool_calls_digest").is_none());
        assert!(value.get("reasoning_digest").is_none());
    }

    /// An effective-request envelope never carries output digests — they are a
    /// terminal-only, served-exchange fact.
    #[test]
    fn effective_envelope_has_no_output_digests() {
        let envelope =
            OpenAiExchangeEnvelope::effective("exch-1", OpenAiExchangeDispatchPath::RawProxy, "m");
        assert!(envelope.response_digest.is_none());
        assert!(envelope.tool_calls_digest.is_none());
        assert!(envelope.reasoning_digest.is_none());
    }
}
