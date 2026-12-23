pub(super) use super::model_names::public_model_id;
use crate::mesh;
use crate::plugin;
use anyhow::{Context, Result, bail};
use mesh_llm_events::logging::identifiers::RequestId;
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use super::request_normalize::{
    ResponseAdapter, inline_responses_input_objects, normalize_openai_compat_request,
    normalize_prepared_responses_request, release_request_objects_with,
    resolve_request_object_references,
};
use super::routing_rank::descriptor_for_model;
use super::workload_routing::is_audio_upload_path;

mod audio_multipart;
use audio_multipart::multipart_model_field;
mod body_rewrite;
mod buffered_headers;
mod effective_entity;
mod metadata;
use metadata::{RequestMetadata, completion_tokens_from_metadata, recover_request_metadata};
mod plugin_transform;
use crate::network::http_framing::chunked::{ChunkedDecoder, try_decode_chunked_body};
use crate::network::http_framing::{CRLF, CRLF_HEADER_TERMINATOR, http_header_terminator};
mod responses_websocket;
pub use body_rewrite::{inject_skippy_hooks_flag, rewrite_model_field};
pub(super) use buffered_headers::buffered_head_header_capacity;
use buffered_headers::untrimmed_header_values_from_raw;
pub(crate) use buffered_headers::{header_values_from_parsed_raw, header_values_from_raw};
pub(crate) use plugin_transform::RequestTransforms;
pub(super) use responses_websocket::{
    buffer_prepared_responses_turn, inline_responses_turn_objects, release_turn_objects,
};

pub(crate) const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Private lifecycle ownership assertion used only on trusted mesh forwarding.
///
/// This header is removed from every parsed inbound request before the request
/// is forwarded. Raw mesh ingress adds it only after claiming the matching
/// lifecycle parent, so ordinary API clients cannot opt into target-owner
/// suppression by sending it themselves.
pub(crate) const RAW_LIFECYCLE_OWNER_HEADER: &str = "x-mesh-llm-raw-lifecycle";
/// Force remote-mesh dispatch to exactly one peer (fail closed if it doesn't
/// serve the requested model). See `ingress.rs`'s remote-mesh routing.
pub(crate) const MESH_TARGET_HEADER: &str = "x-mesh-target";
/// Remove one or more peers from the remote-mesh candidate set before
/// selection. Comma-separated within one header value.
pub(crate) const MESH_EXCLUDE_HEADER: &str = "x-mesh-exclude";
/// A client-chosen id marking requests it sent to different nodes as one
/// pair; copied unread onto the routing node's exchange events, never
/// forwarded to a peer.
pub(crate) const MESH_TWIN_BRACKET_HEADER: &str = "x-mesh-twin-bracket";
pub(super) const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_OBJECT_UPLOAD_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_AUDIO_UPLOAD_BODY_BYTES: usize = 64 * 1024 * 1024 + 64 * 1024;
const MAX_DOCUMENT_UPLOAD_BODY_BYTES: usize = 64 * 1024 * 1024 + 64 * 1024;
const MAX_CHUNKED_WIRE_BYTES: usize = MAX_BODY_BYTES * 6 + 64 * 1024;
const MAX_OBJECT_UPLOAD_CHUNKED_WIRE_BYTES: usize = MAX_OBJECT_UPLOAD_BODY_BYTES * 6 + 64 * 1024;
const MAX_AUDIO_UPLOAD_CHUNKED_WIRE_BYTES: usize = MAX_AUDIO_UPLOAD_BODY_BYTES * 6 + 64 * 1024;
const MAX_DOCUMENT_UPLOAD_CHUNKED_WIRE_BYTES: usize =
    MAX_DOCUMENT_UPLOAD_BODY_BYTES * 6 + 64 * 1024;
pub(super) const MAX_HEADERS: usize = 64;

#[derive(Debug, Clone, Copy)]
pub(super) struct HttpReadLimits {
    pub(super) max_header_bytes: usize,
    pub(super) max_body_bytes: usize,
    pub(super) max_chunked_wire_bytes: usize,
}

/// How long a client may take to send its complete request headers. Slow
/// clients that never finish them would otherwise hold a connection and its
/// task open forever. Matches the mesh tunnel's header read timeout.
pub(super) const HTTP_HEADER_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Time a request body gets before it must keep up a minimum rate. A body that
/// stalls is dropped after the grace period; one that trickles below
/// [`HTTP_BODY_MIN_BYTES_PER_SEC`] is dropped once it falls behind.
pub(super) const HTTP_BODY_READ_GRACE: std::time::Duration = std::time::Duration::from_secs(10);
/// Slowest average body rate a client may sustain after the grace period.
pub(super) const HTTP_BODY_MIN_BYTES_PER_SEC: usize = 64 * 1024;

/// Deadline for reading a request body: the grace period plus one second for
/// every [`HTTP_BODY_MIN_BYTES_PER_SEC`] bytes already received.
pub(super) struct BodyReadDeadline {
    started: tokio::time::Instant,
}

impl BodyReadDeadline {
    pub(super) fn new(started: tokio::time::Instant) -> Self {
        Self { started }
    }

    pub(super) fn at(&self, received_bytes: usize) -> tokio::time::Instant {
        let earned = std::time::Duration::from_secs_f64(
            received_bytes as f64 / HTTP_BODY_MIN_BYTES_PER_SEC as f64,
        );
        self.started + HTTP_BODY_READ_GRACE + earned
    }
}

const HTTP_READ_LIMITS: HttpReadLimits = HttpReadLimits {
    max_header_bytes: MAX_HEADER_BYTES,
    max_body_bytes: MAX_BODY_BYTES,
    max_chunked_wire_bytes: MAX_CHUNKED_WIRE_BYTES,
};

/// Parsed header metadata extracted via httparse.
struct ParsedHeaders {
    header_end: usize,
    method: String,
    path: String,
    request_id: RequestId,
    /// What a refusal of this request repeats. The nonce in it is only used
    /// then: a request that goes on gets its own when its head is rebuilt.
    response_headers: String,
    content_length: Option<usize>,
    content_type: Option<String>,
    is_chunked: bool,
    expects_continue: bool,
    /// A supported WebSocket handshake: bytes after the head are its first
    /// frames, not an HTTP body, and are kept for the owning adapter.
    is_websocket_upgrade: bool,
    correlation_id: Option<String>,
    /// The client used the `/private/v1` base URL; `path` has it removed.
    private_base: bool,
}

/// The bounded metadata available after HTTP headers parse, even if consuming
/// or normalizing the body later fails. It is deliberately free of the body and
/// of unvalidated header values so an error response can be attached to the real
/// ingress lifecycle without retaining raw request data.
#[derive(Clone, Debug)]
pub(crate) struct ParsedOpenAiRequestContext {
    pub(crate) request_id: RequestId,
    pub(crate) client_path: String,
    response_headers: String,
}

/// A request-reader failure with optional safe lifecycle context.
///
/// `context` exists only after complete bounded headers were parsed. Callers
/// must not manufacture a logging request for failures before that boundary.
#[derive(Debug)]
pub(crate) struct OpenAiRequestReadError {
    error: anyhow::Error,
    context: Option<ParsedOpenAiRequestContext>,
}

impl OpenAiRequestReadError {
    fn before_headers(error: anyhow::Error) -> Self {
        Self {
            error,
            context: None,
        }
    }

    fn after_headers(error: anyhow::Error, parsed: &ParsedHeaders) -> Self {
        Self {
            error,
            context: Some(ParsedOpenAiRequestContext {
                request_id: parsed.request_id,
                client_path: parsed.path.clone(),
                response_headers: parsed.response_headers.clone(),
            }),
        }
    }

    pub(crate) fn context(&self) -> Option<&ParsedOpenAiRequestContext> {
        self.context.as_ref()
    }

    pub(crate) fn inference_error(&self) -> Option<&skippy_inference_api::InferenceError> {
        self.error.downcast_ref()
    }

    fn into_error(self) -> anyhow::Error {
        self.error
    }
}

impl std::fmt::Display for OpenAiRequestReadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(formatter)
    }
}

#[derive(Debug)]
pub struct BufferedHttpRequest {
    pub raw: Vec<u8>,
    pub method: String,
    pub path: String,
    pub client_path: String,
    /// One canonical UUID selected before any host OpenAI forwarding.
    ///
    /// The raw request is rebuilt with exactly this header, so local, remote,
    /// and plugin routes receive the same metadata without retaining payloads.
    pub request_id: RequestId,
    pub body_json: Option<serde_json::Value>,
    pub(super) body_json_attempted: bool,
    pub(super) body_bytes: Option<Vec<u8>>,
    pub body_len_bytes: usize,
    pub completion_tokens: Option<u32>,
    pub stream: Option<bool>,
    pub model_name: Option<String>,
    pub request_object_request_ids: Vec<String>,
    pub response_adapter: ResponseAdapter,
    /// The caller-ingress Responses turn. It never crosses to a worker: its
    /// expanded chat history does, while this state builds and stores the
    /// client-facing terminal response after any worker returns.
    pub responses_turn: Option<Arc<skippy_inference_api::responses::ResponsesTurn>>,
    pub correlation_id: Option<String>,
    /// Host-only observation join key; never accepted from an HTTP header.
    pub exchange_observation_id: Option<String>,
    /// Node-local sequence number assigned when the request was parsed; the
    /// host-only root of [`Self::exchange_id`].
    pub exchange_seq: u64,
    /// The virtual-model exchange whose turn made this nested call. Set by
    /// the ingress from host state; never read from an HTTP header.
    pub parent_exchange_id: Option<String>,
    /// How many times an automatic route has re-picked a model for this
    /// request; 0 for the first dispatch. See [`Self::exchange_id`].
    pub automatic_repick: u32,
    /// Set once automatic routing (`mesh`/`auto` or no model) resolved this
    /// request. The resolved model is written back into the body, so the model
    /// name alone can no longer tell an automatic request from a named one;
    /// host selection reads this flag instead (lab, 2026-11-08: inferring it
    /// from the rewritten name sent every automatic request down the
    /// named-model local-first path).
    pub automatic_route: bool,
    /// The trust policy the request runs under. Reading a request decides
    /// nothing; the ingress that read it does, once
    /// (`network::openai::trust_policy::decide`), and until then nothing
    /// may serve the request.
    pub(crate) trust: crate::network::request_trust::RequestTrust,
}

/// Random per process: keeps exchange ids unique across restarts and nodes.
fn process_boot_id() -> uuid::Uuid {
    static BOOT_ID: std::sync::OnceLock<uuid::Uuid> = std::sync::OnceLock::new();
    *BOOT_ID.get_or_init(uuid::Uuid::new_v4)
}

fn next_exchange_seq() -> u64 {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A node-made exchange id for a request that has no [`BufferedHttpRequest`]
/// (the typed frontend): the id of its first dispatch, from the same
/// per-process state as [`BufferedHttpRequest::exchange_id`].
pub(crate) fn new_node_exchange_id() -> String {
    exchange_id_for(next_exchange_seq(), 0)
}

fn exchange_id_for(seq: u64, dispatch: u32) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"mesh-llm.openai.exchange-id.v1");
    hasher.update(process_boot_id().as_bytes());
    hasher.update(seq.to_be_bytes());
    hasher.update(dispatch.to_be_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    uuid::Builder::from_custom_bytes(bytes)
        .into_uuid()
        .to_string()
}

impl BufferedHttpRequest {
    /// This request as a continuation forwards it: the same identity and
    /// routing state over `raw`, the rewritten request that resumes a broken
    /// stream. Admission and dispatch then see the same body, and the body
    /// and its output cap are read again from `raw`.
    pub(crate) fn forwarded_as(&self, raw: Vec<u8>) -> Self {
        let body = http_header_terminator(&raw).and_then(|(body_start, _)| {
            serde_json::from_slice::<serde_json::Value>(&raw[body_start..]).ok()
        });
        let cap = |key: &str| {
            body.as_ref()
                .and_then(|body| body.get(key))
                .and_then(serde_json::Value::as_u64)
                .and_then(|cap| u32::try_from(cap).ok())
        };
        let completion_tokens = cap("max_completion_tokens")
            .or_else(|| cap("max_tokens"))
            .or(self.completion_tokens);
        let body_len_bytes = http_header_terminator(&raw)
            .map(|(body_start, _)| raw.len() - body_start)
            .unwrap_or(self.body_len_bytes);
        Self {
            raw,
            method: self.method.clone(),
            path: self.path.clone(),
            client_path: self.client_path.clone(),
            request_id: self.request_id,
            parent_exchange_id: self.parent_exchange_id.clone(),
            body_json: None,
            body_json_attempted: false,
            body_bytes: None,
            body_len_bytes,
            completion_tokens,
            stream: self.stream,
            model_name: self.model_name.clone(),
            request_object_request_ids: self.request_object_request_ids.clone(),
            response_adapter: self.response_adapter,
            responses_turn: self.responses_turn.clone(),
            correlation_id: self.correlation_id.clone(),
            exchange_observation_id: self.exchange_observation_id.clone(),
            exchange_seq: self.exchange_seq,
            automatic_repick: self.automatic_repick,
            automatic_route: self.automatic_route,
            trust: self.trust,
        }
    }

    /// The exchange id of this dispatch on the raw-proxy / remote-mesh paths.
    ///
    /// Internal to the serving node and deterministic there:
    /// `hash(boot_id, seq, dispatch)` over a per-process random boot id, the
    /// request's node-local sequence number and its re-pick count. Nothing a
    /// client sends (`x-request-id` included) goes into it, and `request_id`
    /// stays a separate field. Every event of one dispatch computes the same
    /// id from the request; a model re-pick re-dispatches the same request and
    /// gets its own.
    pub(crate) fn exchange_id(&self) -> String {
        exchange_id_for(self.exchange_seq, self.automatic_repick)
    }

    /// Whether this request asks for a streamed response (via JSON `"stream": true`
    /// or a streaming response adapter).
    pub(crate) fn is_streaming_request(&self) -> bool {
        self.stream.unwrap_or(false)
            || matches!(
                self.response_adapter,
                ResponseAdapter::OpenAiChatCompletionsStream
                    | ResponseAdapter::AnthropicMessagesStream
                    | ResponseAdapter::OpenAiResponsesStream
            )
    }

    /// Whether this is the product tokenizer capability route.
    ///
    /// This deliberately requires the exact method and path. Tokenization is
    /// not a generation request and must never inherit chat routing behavior.
    pub fn is_tokenize_request(&self) -> bool {
        is_tokenize_request(&self.method, &self.path)
    }

    /// Token counting is a capability request, not generation, so its wire
    /// size must not be treated as model context admission.
    pub fn is_anthropic_count_tokens_request(&self) -> bool {
        self.method == "POST"
            && self.client_path.split('?').next() == Some("/v1/messages/count_tokens")
    }

    /// Multipart audio bytes are encoded media, not prompt text. The proxy
    /// cannot infer their eventual model context size from the wire length.
    pub fn is_audio_upload_request(&self) -> bool {
        self.method == "POST" && is_audio_upload_path(&self.client_path)
    }

    /// Document and typed image uploads are media, not model context.
    pub fn is_document_ocr_request(&self) -> bool {
        self.method == "POST" && is_media_upload_path(&self.client_path)
    }

    /// A System One read renders `state` into every question's own bounded
    /// sequence, so its body size does not describe the context it needs.
    pub fn is_system_one_request(&self) -> bool {
        self.method == "POST"
            && matches!(
                self.client_path.split('?').next(),
                Some("/v1/systemone" | "/systemone" | "/v1/decisions")
            )
    }

    pub fn ensure_body_json(&mut self) {
        if self.body_json.is_none() && !self.body_json_attempted {
            self.body_json = self
                .body_bytes
                .as_deref()
                .and_then(|body| serde_json::from_slice(body).ok())
                .or_else(|| parse_json_body_from_http_request(&self.raw));
            self.body_json_attempted = true;
        }
    }

    /// Raw (unparsed) values of the `x-mesh-target` / `x-mesh-exclude` mesh
    /// routing headers, read back off the already-buffered raw request.
    ///
    /// Every occurrence of each header name is returned verbatim, including
    /// duplicates — the router (not this parser) decides whether more than
    /// one `x-mesh-target` value is an error. These headers are opaque to
    /// this layer: no endpoint-id parsing happens here. A header value with
    /// non-UTF-8 bytes is rejected outright rather than silently dropped, so
    /// an attacker can't smuggle a routing decision past invalid bytes.
    pub fn mesh_routing_header_values(&self) -> Result<(Vec<String>, Vec<String>), String> {
        let target = header_values_from_raw(&self.raw, MESH_TARGET_HEADER)
            .map_err(|error| error.describe(MESH_TARGET_HEADER))?;
        let exclude = header_values_from_raw(&self.raw, MESH_EXCLUDE_HEADER)
            .map_err(|error| error.describe(MESH_EXCLUDE_HEADER))?;
        Ok((target, exclude))
    }

    /// Raw `x-mesh-twin-bracket` header values, in order and untrimmed, so
    /// the parser can trim HTTP whitespace (SP/HTAB) only and reject any other
    /// whitespace as malformed.
    pub fn twin_bracket_header_values(&self) -> Result<Vec<String>, String> {
        untrimmed_header_values_from_raw(&self.raw, MESH_TWIN_BRACKET_HEADER)
            .map_err(|error| error.describe(MESH_TWIN_BRACKET_HEADER))
    }

    /// The only semantic request media kind trusted by artifact capture.
    ///
    /// This derives from the closed OpenAI ingress route vocabulary and a
    /// successfully parsed JSON body. It intentionally never consults raw
    /// client headers, whose arbitrary values are not a logging contract.
    pub(crate) fn artifact_request_media_kind(&self) -> Option<&'static str> {
        let path = self
            .client_path
            .split('?')
            .next()
            .unwrap_or(&self.client_path);
        matches!(
            path,
            "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/responses/compact"
                | "/v1/messages"
        )
        .then_some(())
        .filter(|()| {
            self.body_bytes
                .as_deref()
                .is_some_and(|body| serde_json::from_slice::<serde_json::Value>(body).is_ok())
        })
        .map(|()| "application/json")
    }

    /// Assert that this request is owned by the raw mesh lifecycle parent.
    ///
    /// The assertion is added after parsing and lifecycle registration, never
    /// copied from client input. It is deliberately kept in the forwarded
    /// bytes so the authenticated target tunnel can avoid creating a second
    /// parent for this one-hop request.
    pub(crate) fn mark_raw_lifecycle_owned(&mut self) {
        let Some(header_end) = self.raw.windows(4).position(|window| window == b"\r\n\r\n") else {
            return;
        };
        if self.raw[..header_end]
            .split(|byte| *byte == b'\r' || *byte == b'\n')
            .any(|line| {
                line.split(|byte| *byte == b':').next().is_some_and(|name| {
                    name.eq_ignore_ascii_case(RAW_LIFECYCLE_OWNER_HEADER.as_bytes())
                })
            })
        {
            return;
        }
        let marker = format!(
            "{RAW_LIFECYCLE_OWNER_HEADER}: {}\r\n",
            self.request_id.as_uuid()
        );
        // Keep the forwarded request within the same bounded header contract
        // as ordinary client input. If there is no room for the assertion,
        // leave it absent so the target safely retains frontend ownership.
        if header_end.saturating_add(4).saturating_add(marker.len()) > MAX_HEADER_BYTES {
            return;
        }
        self.raw
            .splice(header_end + 2..header_end + 2, marker.into_bytes());
    }
}

struct RequestRewriteOutcome {
    body_json: Option<serde_json::Value>,
    request_object_request_ids: Vec<String>,
    request_path: String,
    response_adapter: ResponseAdapter,
    responses_turn: Option<Arc<skippy_inference_api::responses::ResponsesTurn>>,
    rewritten_body: Option<Vec<u8>>,
    /// A plugin request transform replaced the body.
    transformed: bool,
}

// ── Request parsing ──

/// Read and buffer one HTTP request for routing decisions.
///
/// This reads complete headers plus the full request body when body framing is
/// known via `Content-Length` or `Transfer-Encoding: chunked`. The raw request
/// bytes are preserved so the chosen upstream sees the original payload.
pub async fn read_http_request<S>(stream: &mut S) -> Result<BufferedHttpRequest>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    read_http_request_with_limits(stream, HTTP_READ_LIMITS, None).await
}

/// Variant for host ingress boundaries that need to bind locally generated
/// error responses to a safely established request lifecycle.
///
/// `transforms` says whether plugin request transforms run here: only where
/// the client sent the request, never on a request another node forwarded.
pub(crate) async fn read_http_request_with_plugin_manager_with_context(
    stream: &mut super::client_stream::ClientStream,
    plugin_manager: Option<&plugin::PluginManager>,
    transforms: RequestTransforms,
    response_store: Option<Arc<skippy_inference_api::responses::ResponseStore>>,
) -> std::result::Result<BufferedHttpRequest, OpenAiRequestReadError> {
    let response_peer = stream.peer_addr().ok().map(|address| address.ip());
    let mesh_peer = stream.is_mesh_peer();
    let result = read_http_request_with_limits_with_context(
        stream,
        HTTP_READ_LIMITS,
        plugin_manager,
        transforms,
        response_store,
        response_peer,
        mesh_peer,
    )
    .await;
    match &result {
        Ok(request) => {
            let headers = stamped_headers_from_raw(&request.raw);
            stream.set_client_request(&request.client_path, headers);
        }
        Err(error) => {
            if let Some(context) = error.context() {
                stream.set_client_request(&context.client_path, context.response_headers.clone());
            }
        }
    }
    result
}

pub(super) async fn read_http_request_with_limits<S>(
    stream: &mut S,
    limits: HttpReadLimits,
    plugin_manager: Option<&plugin::PluginManager>,
) -> Result<BufferedHttpRequest>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    read_http_request_with_limits_with_context(
        stream,
        limits,
        plugin_manager,
        RequestTransforms::Skip,
        None,
        None,
        false,
    )
    .await
    .map_err(OpenAiRequestReadError::into_error)
}

async fn read_http_request_with_limits_with_context<S>(
    stream: &mut S,
    limits: HttpReadLimits,
    plugin_manager: Option<&plugin::PluginManager>,
    transforms: RequestTransforms,
    response_store: Option<Arc<skippy_inference_api::responses::ResponseStore>>,
    response_peer: Option<std::net::IpAddr>,
    mesh_peer: bool,
) -> std::result::Result<BufferedHttpRequest, OpenAiRequestReadError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut raw = Vec::with_capacity(8192);
    let parsed = tokio::time::timeout(
        HTTP_HEADER_READ_TIMEOUT,
        read_until_headers_parsed(stream, &mut raw, limits.max_header_bytes),
    )
    .await
    .unwrap_or_else(|_| Err(anyhow::anyhow!("timed out reading request headers")))
    .map_err(OpenAiRequestReadError::before_headers)?;
    let body_limits = body_limits_for_path(&parsed.path, limits);
    let header_end = parsed.header_end;
    let body = read_buffered_request_body(stream, &mut raw, &parsed, header_end, body_limits)
        .await
        .map_err(|error| OpenAiRequestReadError::after_headers(error, &parsed))?;

    let tokenize_request = is_tokenize_request(&parsed.method, &parsed.path);
    let metadata = if body.is_empty() {
        None
    } else if tokenize_request {
        Some(
            serde_json::from_slice::<RequestMetadata>(&body)
                .context("parse /v1/tokenize request metadata")
                .map_err(|error| OpenAiRequestReadError::after_headers(error, &parsed))?,
        )
    } else {
        serde_json::from_slice::<RequestMetadata>(&body).ok()
    };
    let transformer = plugin_transform::request_transformer(plugin_manager, transforms).await;
    let requires_json_transform =
        request_requires_json_transform(&parsed.path, &body, plugin_manager.is_some())
            || (transformer.is_some() && plugin_transform::is_transformable_path(&parsed.path));
    // A forwarding header that is present but unreadable (malformed bytes)
    // still means a proxy relayed the request, so it denies the local scope.
    let forwarded = skippy_inference_api::responses::FORWARDING_HEADERS
        .iter()
        .any(|name| {
            !matches!(header_values_from_raw(&raw[..header_end], name), Ok(values) if values.is_empty())
        });
    let continuation = (transforms == RequestTransforms::Apply).then(|| {
        skippy_inference_api::responses::ResponseContinuation::new(
            response_store,
            skippy_inference_api::responses::caller_scope_for_http_peer(response_peer, forwarded),
        )
    });
    // Transforms run before the request's tier is scoped (only a client of
    // this node gets them, whose tier is the one its head claims), so scope
    // them to it here.
    let tier = crate::mesh::request_tier::current_request_tier()
        .min(crate::mesh::request_tier::claimed_request_tier(&raw));
    let rewrite = crate::mesh::request_tier::with_request_tier(
        tier,
        rewrite_request_body_for_forwarding(
            &parsed.path,
            &body,
            plugin_manager,
            Transformer {
                plugins: transformer,
                private_hint: parsed.private_base
                    || super::routing_scope::head_requests_private_scope(&raw),
                node_limit: super::routing_scope::head_node_limit(&raw),
            },
            requires_json_transform,
            continuation,
        ),
    )
    .await
    .map_err(|error| OpenAiRequestReadError::after_headers(error, &parsed))?;
    // A Responses request crosses the mesh as normalized Chat JSON. Preserve
    // ordinary Chat parsing, but if a losing extension made the typed metadata
    // parse fail, recover routing fields from the documented Responses backend
    // marker instead of discarding the already selected concrete model.
    let fallback_routing_body = if metadata.is_none()
        && rewrite.body_json.is_none()
        && parsed.path.split('?').next() == Some("/v1/chat/completions")
        && body
            .windows(skippy_inference_api::MESH_COMPACT_FIELD.len())
            .any(|window| window == skippy_inference_api::MESH_COMPACT_FIELD.as_bytes())
    {
        serde_json::from_slice(&body).ok()
    } else {
        None
    };
    let responses_routing = responses_routing_metadata(
        &parsed.path,
        rewrite
            .body_json
            .as_ref()
            .or(fallback_routing_body.as_ref()),
    );
    let metadata = metadata.or_else(|| recover_request_metadata(&body));
    let stream = responses_routing
        .as_ref()
        .map(|routing| routing.stream)
        .unwrap_or_else(|| metadata.as_ref().and_then(|value| value.stream));
    let mut response_adapter = rewrite.response_adapter;
    if response_adapter == ResponseAdapter::None
        && parsed.path.split('?').next().unwrap_or(&parsed.path) == "/v1/chat/completions"
    {
        response_adapter = if stream == Some(true) {
            ResponseAdapter::OpenAiChatCompletionsStream
        } else {
            ResponseAdapter::OpenAiChatCompletionsJson
        };
    }
    let model_name = if tokenize_request {
        Some(
            metadata
                .as_ref()
                .and_then(|value| value.expected_identity.as_ref())
                .and_then(|identity| identity.model_id.as_deref())
                .filter(|model_id| !model_id.is_empty())
                .context("/v1/tokenize requires non-empty expected_identity.model_id")
                .map_err(|error| OpenAiRequestReadError::after_headers(error, &parsed))?
                .to_owned(),
        )
    } else if is_audio_upload_path(&parsed.path) || is_media_upload_path(&parsed.path) {
        match parsed.content_type.as_deref() {
            Some(content_type) => multipart_model_field(content_type, &body)
                .map_err(|error| OpenAiRequestReadError::after_headers(error, &parsed))?,
            None => None,
        }
    } else if let Some(routing) = responses_routing.as_ref() {
        routing.model_name.clone()
    } else {
        metadata.as_ref().and_then(|value| value.model.clone())
    };
    let completion_tokens = responses_routing
        .as_ref()
        .map(|routing| routing.completion_tokens)
        .unwrap_or_else(|| completion_tokens_from_metadata(metadata.as_ref()));
    let raw = finalize_forwarded_request(
        raw,
        header_end,
        ForwardedRequestRewrite {
            strip_expect: parsed.expects_continue,
            rewritten_method: None,
            rewritten_path: Some(&rewrite.request_path),
            rewritten_body: rewrite.rewritten_body.as_deref(),
            request_id: parsed.request_id,
            private_base: parsed.private_base,
            websocket_upgrade: parsed.is_websocket_upgrade,
            strip_websocket_headers: false,
            ensure_json_content_type: false,
            mesh_peer,
        },
    )
    .map_err(|error| OpenAiRequestReadError::after_headers(error, &parsed))?;
    // Context budgets follow what reaches the model: a transform may replace
    // a large attachment with a little text, or the reverse.
    let body_len_bytes = match rewrite.rewritten_body.as_deref() {
        Some(forwarded) => forwarded.len(),
        _ => body.len(),
    };
    let body_bytes = if body.is_empty() { None } else { Some(body) };

    Ok(BufferedHttpRequest {
        raw,
        method: parsed.method,
        client_path: parsed.path,
        path: rewrite.request_path,
        body_json: rewrite.body_json,
        body_json_attempted: requires_json_transform,
        body_bytes,
        body_len_bytes,
        completion_tokens,
        stream,
        model_name,
        request_object_request_ids: rewrite.request_object_request_ids,
        response_adapter,
        responses_turn: rewrite.responses_turn,
        request_id: parsed.request_id,
        correlation_id: parsed.correlation_id,
        exchange_observation_id: None,
        exchange_seq: next_exchange_seq(),
        parent_exchange_id: None,
        automatic_repick: 0,
        automatic_route: false,
        trust: Default::default(),
    })
}

struct ResponsesRoutingMetadata {
    model_name: Option<String>,
    completion_tokens: Option<u32>,
    stream: Option<bool>,
}

fn responses_routing_metadata(
    client_path: &str,
    normalized_body: Option<&serde_json::Value>,
) -> Option<ResponsesRoutingMetadata> {
    let path = client_path.split('?').next();
    let normalized_responses = path == Some("/v1/chat/completions")
        && normalized_body.and_then(|body| body.get(skippy_inference_api::MESH_COMPACT_FIELD))
            == Some(&serde_json::Value::Bool(false));
    if path != Some("/v1/responses") && !normalized_responses {
        return None;
    }

    Some(ResponsesRoutingMetadata {
        model_name: normalized_body
            .and_then(|body| body.get("model"))
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned),
        completion_tokens: normalized_body
            .and_then(|body| body.get("max_tokens"))
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| u32::try_from(value).ok()),
        stream: normalized_body
            .and_then(|body| body.get("stream"))
            .and_then(serde_json::Value::as_bool),
    })
}

async fn read_buffered_request_body<S>(
    stream: &mut S,
    raw: &mut Vec<u8>,
    parsed: &ParsedHeaders,
    header_end: usize,
    body_limits: HttpReadLimits,
) -> Result<Vec<u8>>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let deadline = BodyReadDeadline::new(tokio::time::Instant::now());
    if parsed.is_chunked {
        return read_chunked_request_body(stream, raw, parsed, header_end, body_limits, &deadline)
            .await;
    }
    // An upgrade declaring an empty body keeps its early frames too.
    let content_length = parsed
        .content_length
        .filter(|&length| !(parsed.is_websocket_upgrade && length == 0));
    if let Some(content_length) = content_length {
        return read_fixed_length_request_body(
            stream,
            raw,
            parsed,
            header_end,
            content_length,
            body_limits,
            &deadline,
        )
        .await;
    }
    // A client may send its first websocket frames together with the
    // handshake; they stay in `raw` behind the head for the relay.
    if !parsed.is_websocket_upgrade {
        raw.truncate(header_end);
    }
    Ok(Vec::new())
}

async fn read_chunked_request_body<S>(
    stream: &mut S,
    raw: &mut Vec<u8>,
    parsed: &ParsedHeaders,
    header_end: usize,
    body_limits: HttpReadLimits,
    deadline: &BodyReadDeadline,
) -> Result<Vec<u8>>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut sent_continue = false;
    let mut decoder = ChunkedDecoder::new(body_limits.max_body_bytes);
    loop {
        if let Some(consumed) = decoder.decode(&raw[header_end..])? {
            raw.truncate(header_end + consumed);
            return Ok(decoder.into_body());
        }
        if !sent_continue && parsed.expects_continue {
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
            sent_continue = true;
        }
        read_body_more(stream, raw, deadline.at(raw.len() - header_end)).await?;
        if raw.len().saturating_sub(header_end) > body_limits.max_chunked_wire_bytes {
            bail!(
                "HTTP chunked wire body exceeds {} bytes",
                body_limits.max_chunked_wire_bytes
            );
        }
    }
}

async fn read_fixed_length_request_body<S>(
    stream: &mut S,
    raw: &mut Vec<u8>,
    parsed: &ParsedHeaders,
    header_end: usize,
    content_length: usize,
    body_limits: HttpReadLimits,
    deadline: &BodyReadDeadline,
) -> Result<Vec<u8>>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    if content_length > body_limits.max_body_bytes {
        bail!("HTTP body exceeds {} bytes", body_limits.max_body_bytes);
    }
    let body_end = header_end + content_length;
    let mut sent_continue = false;
    while raw.len() < body_end {
        if !sent_continue && parsed.expects_continue && content_length > 0 {
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
            sent_continue = true;
        }
        read_body_more(stream, raw, deadline.at(raw.len() - header_end)).await?;
    }
    raw.truncate(body_end);
    Ok(raw[header_end..body_end].to_vec())
}

/// Forward canonical `/v1/systemone` requests on the legacy `/systemone`
/// mount. Every System One-capable peer serves the legacy mount, while the
/// canonical mount only exists on newer frontends; normalizing here keeps
/// older peers reachable without per-peer negotiation. The client's
/// original path is preserved on `client_path` for routing, capability
/// checks, and telemetry.
fn system_one_forward_path(path: &str) -> String {
    match path.split_once('?') {
        Some(("/v1/systemone", query)) => format!("/systemone?{query}"),
        _ if path == "/v1/systemone" => "/systemone".to_string(),
        _ => path.to_string(),
    }
}

/// The plugins that transform a request, whether its head already asks for
/// private scope (the model suffix is read from the body), and the nodes it
/// is limited to when it is a plugin's nested call.
struct Transformer<'a> {
    plugins: Option<&'a plugin::PluginManager>,
    private_hint: bool,
    node_limit: Option<crate::mesh::PrivateScope>,
}

async fn rewrite_request_body_for_forwarding(
    path: &str,
    body: &[u8],
    plugin_manager: Option<&plugin::PluginManager>,
    transformer: Transformer<'_>,
    requires_json_transform: bool,
    response_continuation: Option<skippy_inference_api::responses::ResponseContinuation>,
) -> Result<RequestRewriteOutcome> {
    let mut outcome = RequestRewriteOutcome {
        body_json: None,
        request_object_request_ids: Vec::new(),
        request_path: system_one_forward_path(path),
        response_adapter: ResponseAdapter::None,
        responses_turn: None,
        rewritten_body: None,
        transformed: false,
    };
    if !requires_json_transform {
        return Ok(outcome);
    }

    outcome.body_json = serde_json::from_slice(body).ok();
    let Some(body_json) = outcome.body_json.as_mut() else {
        if path.split('?').next() == Some("/v1/messages") {
            bail!("invalid Messages JSON body");
        }
        return Ok(outcome);
    };

    let responses_path = matches!(
        path.split('?').next(),
        Some("/v1/responses" | "/v1/responses/compact")
    );
    if let (true, Some(plugin_manager)) = (responses_path, plugin_manager) {
        outcome.request_object_request_ids =
            inline_responses_input_objects(body_json, plugin_manager).await?;
    }
    let prepared = (|| -> Result<()> {
        let continuation = response_continuation
            .unwrap_or_else(skippy_inference_api::responses::ResponseContinuation::disabled);
        outcome.responses_turn = match path.split('?').next() {
            Some("/v1/responses") => Some(Arc::new(
                skippy_inference_api::responses::ResponsesTurn::prepare(body_json, continuation)?,
            )),
            Some("/v1/responses/compact") => Some(Arc::new(
                skippy_inference_api::responses::ResponsesTurn::prepare_compact(
                    body_json,
                    continuation,
                )?,
            )),
            _ => None,
        };
        Ok(())
    })();
    let normalization = prepared.and_then(|()| match outcome.responses_turn.as_deref() {
        Some(turn) => normalize_prepared_responses_request(turn, path, body_json),
        None => normalize_openai_compat_request(path, body_json),
    });
    let normalization = match normalization {
        Ok(normalization) => normalization,
        Err(error) => {
            if let Some(plugin_manager) = plugin_manager {
                release_request_objects_with(plugin_manager, &outcome.request_object_request_ids)
                    .await;
            }
            return Err(error);
        }
    };
    let mut changed = normalization.changed;
    if let Some(rewritten_path) = normalization.rewritten_path {
        outcome.request_path = rewritten_path;
    }
    outcome.response_adapter = normalization.response_adapter;
    if let Some(plugin_manager) = plugin_manager {
        let resolved_request_ids = match resolve_request_object_references(
            &outcome.request_path,
            body_json,
            plugin_manager,
        )
        .await
        {
            Ok(ids) => ids,
            Err(error) => {
                release_request_objects_with(plugin_manager, &outcome.request_object_request_ids)
                    .await;
                return Err(error);
            }
        };
        if !resolved_request_ids.is_empty() {
            for id in resolved_request_ids {
                if !outcome.request_object_request_ids.contains(&id) {
                    outcome.request_object_request_ids.push(id);
                }
            }
            changed = true;
        }
    }
    // Inlining the Responses input changed the body even when nothing was
    // left to resolve after normalization.
    changed |= !outcome.request_object_request_ids.is_empty();
    let transformed = async {
        let transformed = plugin_transform::apply_request_transforms(
            transformer.plugins,
            (transformer.private_hint, transformer.node_limit),
            &outcome.request_path,
            path,
            body_json,
        )
        .await?;
        plugin_transform::reject_parts_needing_transform(body_json)?;
        if !(changed || transformed) {
            return Ok((transformed, None));
        }
        let rewritten = serde_json::to_vec(body_json)
            .context("serialize normalized OpenAI-compatible request body")?;
        // A peer reading the forwarded request enforces the same limit. This
        // applies to protocol normalization and continuation expansion too,
        // not only bodies changed by a plugin.
        if rewritten.len() > MAX_BODY_BYTES {
            if transformed {
                bail!("transformed request body exceeds {MAX_BODY_BYTES} bytes");
            }
            bail!("rewritten request body exceeds {MAX_BODY_BYTES} bytes");
        }
        Ok((transformed, Some(rewritten)))
    }
    .await;
    match transformed {
        Ok((transformed, rewritten_body)) => {
            outcome.transformed = transformed;
            outcome.rewritten_body = rewritten_body;
            Ok(outcome)
        }
        Err(error) => {
            // The request never starts, so nothing else releases these.
            if let Some(plugin_manager) = plugin_manager {
                release_request_objects_with(plugin_manager, &outcome.request_object_request_ids)
                    .await;
            }
            Err(error)
        }
    }
}

fn body_limits_for_path(path: &str, default: HttpReadLimits) -> HttpReadLimits {
    let path_only = path.split('?').next().unwrap_or(path);
    if path_only == "/api/objects" {
        HttpReadLimits {
            max_header_bytes: default.max_header_bytes,
            max_body_bytes: MAX_OBJECT_UPLOAD_BODY_BYTES,
            max_chunked_wire_bytes: MAX_OBJECT_UPLOAD_CHUNKED_WIRE_BYTES,
        }
    } else if is_audio_upload_path(path_only) {
        HttpReadLimits {
            max_header_bytes: default.max_header_bytes,
            max_body_bytes: MAX_AUDIO_UPLOAD_BODY_BYTES,
            max_chunked_wire_bytes: MAX_AUDIO_UPLOAD_CHUNKED_WIRE_BYTES,
        }
    } else if is_media_upload_path(path_only) {
        HttpReadLimits {
            max_header_bytes: default.max_header_bytes,
            max_body_bytes: MAX_DOCUMENT_UPLOAD_BODY_BYTES,
            max_chunked_wire_bytes: MAX_DOCUMENT_UPLOAD_CHUNKED_WIRE_BYTES,
        }
    } else {
        default
    }
}

/// Identify binary document and image upload endpoints (a superset of the
/// document OCR path in `workload_routing`) before attempting JSON parsing.
fn is_media_upload_path(path: &str) -> bool {
    matches!(
        path.split('?').next().unwrap_or(path),
        "/mesh/v1/documents/ocr"
            | "/mesh/v1/images/similarity"
            | "/mesh/v1/images/depth"
            | "/skippy/v1/documents/ocr"
            | "/skippy/v1/images/similarity"
            | "/skippy/v1/images/depth"
            | "/skippy/v1/images/classify"
    )
}

struct ForwardedRequestRewrite<'a> {
    strip_expect: bool,
    rewritten_method: Option<&'a str>,
    rewritten_path: Option<&'a str>,
    rewritten_body: Option<&'a [u8]>,
    request_id: RequestId,
    private_base: bool,
    websocket_upgrade: bool,
    strip_websocket_headers: bool,
    ensure_json_content_type: bool,
    /// A mesh peer sent this request: mark it so ([`super::routing_scope::MESH_PEER_CALLER_HEADER`]).
    mesh_peer: bool,
}

fn finalize_forwarded_request(
    mut raw: Vec<u8>,
    header_end: usize,
    rewrite: ForwardedRequestRewrite<'_>,
) -> Result<Vec<u8>> {
    let ForwardedRequestRewrite {
        strip_expect,
        rewritten_method,
        rewritten_path,
        rewritten_body,
        request_id,
        private_base,
        websocket_upgrade,
        strip_websocket_headers,
        ensure_json_content_type,
        mesh_peer,
    } = rewrite;
    let original_body = raw.split_off(header_end);
    // Re-parse with httparse so we iterate over validated header structs.
    let mut headers_buf = vec![httparse::EMPTY_HEADER; buffered_head_header_capacity(&raw)];
    let mut req = httparse::Request::new(&mut headers_buf);
    let _ = req.parse(&raw).context("re-parse headers for forwarding")?;

    let method = rewritten_method.unwrap_or_else(|| req.method.unwrap_or("GET"));
    let path = rewritten_path.unwrap_or_else(|| req.path.unwrap_or("/"));
    let version = req.version.unwrap_or(1);

    // Resolve the capsule client nonce once here, at the single point every
    // forwarded request is rebuilt — so local, remote, plugin-endpoint, and
    // every retry/hop path receives the identical, stabilized value regardless
    // of which downstream code forwards `request.raw`. Mirrors how the
    // canonical `x-request-id` is resolved and re-stamped below.
    let stamped_headers = stamped_header_lines(request_id, req.headers);

    let mut rebuilt = Vec::with_capacity(raw.len() + 256);
    rebuilt.extend_from_slice(format!("{method} {path} HTTP/1.{version}\r\n").as_bytes());

    for header in req.headers.iter() {
        let name = header.name;
        if name.eq_ignore_ascii_case("connection") {
            continue;
        }
        if strip_websocket_headers
            && (name.eq_ignore_ascii_case("upgrade")
                || name.to_ascii_lowercase().starts_with("sec-websocket-"))
        {
            continue;
        }
        if ensure_json_content_type && name.eq_ignore_ascii_case("content-type") {
            continue;
        }
        if name.eq_ignore_ascii_case("x-request-id") {
            continue;
        }
        // The node's own mark replaces any a peer sent.
        if mesh_peer && name.eq_ignore_ascii_case(super::routing_scope::MESH_PEER_CALLER_HEADER) {
            continue;
        }
        // Strip every inbound capsule nonce header on every ingress path. A
        // caller must never be able to smuggle a forged `x-capsule-nonce-origin`
        // marker (which asserts *this* frontend minted the value) or a duplicate
        // nonce through the raw proxy; both are re-stamped from the resolved,
        // validated value below.
        if name.eq_ignore_ascii_case(skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str())
            || name.eq_ignore_ascii_case(
                skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_HEADER.as_str(),
            )
        {
            continue;
        }
        if name.eq_ignore_ascii_case(RAW_LIFECYCLE_OWNER_HEADER) {
            continue;
        }
        // Only this node names a request's class to its own Skippy server
        // (`mesh::request_tier`); a client's or peer's naming is dropped.
        if name.eq_ignore_ascii_case(crate::mesh::request_tier::SKIPPY_REQUEST_TIER_HEADER)
            || name.eq_ignore_ascii_case(crate::mesh::request_tier::CACHE_PARTITION_HEADER)
        {
            continue;
        }
        if strip_expect && name.eq_ignore_ascii_case("expect") {
            continue;
        }
        // The `/private/v1` base URL is the scope: it replaces any header.
        if private_base && name.eq_ignore_ascii_case(super::routing_scope::MESH_SCOPE_HEADER) {
            continue;
        }
        if rewritten_body.is_some()
            && (name.eq_ignore_ascii_case("content-length")
                || name.eq_ignore_ascii_case("transfer-encoding"))
        {
            continue;
        }
        // Preserve raw header value octets verbatim so downstream header
        // parsers can detect and reject invalid UTF-8 rather than silently
        // coercing it to an empty string.
        rebuilt.extend_from_slice(name.as_bytes());
        rebuilt.extend_from_slice(b": ");
        rebuilt.extend_from_slice(header.value);
        rebuilt.extend_from_slice(b"\r\n");
    }
    if let Some(body) = rewritten_body {
        rebuilt.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    if ensure_json_content_type {
        rebuilt.extend_from_slice(b"Content-Type: application/json\r\n");
    }
    rebuilt.extend_from_slice(stamped_headers.as_bytes());
    if mesh_peer {
        rebuilt.extend_from_slice(
            format!("{}: 1\r\n", super::routing_scope::MESH_PEER_CALLER_HEADER).as_bytes(),
        );
    }
    if private_base {
        rebuilt.extend_from_slice(super::routing_scope::private_scope_header_line().as_bytes());
    }

    // The proxy buffers exactly one request for routing, so force a single-request
    // connection contract upstream instead of reusing the client connection blindly.
    if websocket_upgrade {
        rebuilt.extend_from_slice(b"Connection: Upgrade\r\n\r\n");
    } else {
        rebuilt.extend_from_slice(b"Connection: close\r\n\r\n");
    }

    rebuilt.extend_from_slice(rewritten_body.unwrap_or(&original_body));
    Ok(rebuilt)
}

/// Read from the stream until httparse can fully parse the request headers.
/// Returns parsed metadata; `buf` contains all bytes read so far (headers +
/// any trailing body bytes that arrived in the same read).
async fn read_until_headers_parsed<S>(
    stream: &mut S,
    buf: &mut Vec<u8>,
    max_header_bytes: usize,
) -> Result<ParsedHeaders>
where
    S: AsyncRead + Unpin,
{
    loop {
        let mut headers_buf = [httparse::EMPTY_HEADER; MAX_HEADERS];
        let mut req = httparse::Request::new(&mut headers_buf);
        match req.parse(buf) {
            Ok(httparse::Status::Complete(header_end)) => {
                let method = req.method.unwrap_or("GET").to_string();
                let (path, private_base) =
                    super::routing_scope::split_private_base(req.path.unwrap_or("/"));

                let mut content_length = None;
                let mut is_chunked = false;
                let mut expects_continue = false;
                let mut upgrade_requested = false;
                let mut connection_upgrade = false;
                let mut correlation_id = None;
                let mut content_type = None;

                for header in req.headers.iter() {
                    if header.name.eq_ignore_ascii_case("content-length") {
                        let val = std::str::from_utf8(header.value)
                            .context("invalid Content-Length encoding")?;
                        content_length = Some(
                            val.trim()
                                .parse::<usize>()
                                .with_context(|| format!("invalid Content-Length: {val}"))?,
                        );
                    } else if header.name.eq_ignore_ascii_case("transfer-encoding") {
                        let val = std::str::from_utf8(header.value).unwrap_or("");
                        is_chunked = val
                            .split(',')
                            .any(|part| part.trim().eq_ignore_ascii_case("chunked"));
                    } else if header.name.eq_ignore_ascii_case("upgrade") {
                        upgrade_requested = !header.value.trim_ascii().is_empty();
                    } else if header.name.eq_ignore_ascii_case("connection") {
                        let val = std::str::from_utf8(header.value).unwrap_or("");
                        connection_upgrade |= val
                            .split(',')
                            .any(|token| token.trim().eq_ignore_ascii_case("upgrade"));
                    } else if header.name.eq_ignore_ascii_case("expect") {
                        let val = std::str::from_utf8(header.value).unwrap_or("");
                        expects_continue = val
                            .split(',')
                            .any(|part| part.trim().eq_ignore_ascii_case("100-continue"));
                    } else if header.name.eq_ignore_ascii_case("content-type") {
                        if content_type.is_some() {
                            bail!("duplicate Content-Type header");
                        }
                        content_type = Some(
                            std::str::from_utf8(header.value)
                                .context("invalid Content-Type header")?
                                .to_string(),
                        );
                    } else if header.name.eq_ignore_ascii_case("x-correlation-id")
                        || header.name.eq_ignore_ascii_case("x-request-id")
                        || header.name.eq_ignore_ascii_case("correlation-id")
                    {
                        correlation_id =
                            Some(std::str::from_utf8(header.value).unwrap_or("").to_string());
                    }
                }

                // RFC 7230 §3.3.3: if both Transfer-Encoding and Content-Length
                // are present, Transfer-Encoding wins and Content-Length is ignored.
                if is_chunked {
                    content_length = None;
                }

                let request_id = request_id_from_headers(req.headers);
                let is_websocket_upgrade = upgrade_requested
                    && connection_upgrade
                    && method.eq_ignore_ascii_case("GET")
                    && matches!(
                        path.split('?').next(),
                        Some("/v1/realtime" | "/v1/responses")
                    );
                return Ok(ParsedHeaders {
                    header_end,
                    method,
                    path,
                    request_id,
                    response_headers: stamped_header_lines(request_id, req.headers),
                    content_length,
                    content_type,
                    is_chunked,
                    expects_continue,
                    is_websocket_upgrade,
                    correlation_id,
                    private_base,
                });
            }
            Ok(httparse::Status::Partial) => {
                if buf.len() >= max_header_bytes {
                    bail!("HTTP headers exceed {max_header_bytes} bytes");
                }
                read_more(stream, buf).await?;
            }
            Err(e) => bail!("HTTP parse error: {e}"),
        }
    }
}

/// Parse the canonical request ID from a complete, bounded HTTP header prefix.
///
/// This never generates an identifier: tunnel ingress must fail open when the
/// trusted forwarded header is absent, malformed, or duplicated.
pub(crate) fn canonical_request_id_from_header_prefix(prefix: &[u8]) -> Option<RequestId> {
    let mut headers_buf = vec![httparse::EMPTY_HEADER; buffered_head_header_capacity(prefix)];
    let mut request = httparse::Request::new(&mut headers_buf);
    match request.parse(prefix) {
        Ok(httparse::Status::Complete(_)) => canonical_request_id_from_headers(request.headers),
        Ok(httparse::Status::Partial) | Err(_) => None,
    }
}

pub(crate) fn ensure_canonical_request_id_in_header_prefix(
    mut prefix: Vec<u8>,
) -> (Vec<u8>, Option<RequestId>) {
    let mut headers_buf = vec![httparse::EMPTY_HEADER; buffered_head_header_capacity(&prefix)];
    let mut request = httparse::Request::new(&mut headers_buf);
    let Ok(httparse::Status::Complete(header_end)) = request.parse(&prefix) else {
        return (prefix, None);
    };
    if header_end > MAX_HEADER_BYTES {
        return (prefix, None);
    }

    let request_id_header_count = request
        .headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case("x-request-id"))
        .count();
    if let Some(request_id) = canonical_request_id_from_headers(request.headers) {
        return (prefix, Some(request_id));
    }
    if request_id_header_count != 0 || request.headers.len() >= MAX_HEADERS {
        return (prefix, None);
    }

    let Some((terminator_end, line_ending)) = http_header_terminator(&prefix[..header_end]) else {
        return (prefix, None);
    };
    if terminator_end != header_end {
        return (prefix, None);
    }

    let request_id = RequestId::new();
    let mut header = format!("x-request-id: {}", request_id.as_uuid()).into_bytes();
    header.extend_from_slice(line_ending);
    if header_end.saturating_add(header.len()) > MAX_HEADER_BYTES {
        return (prefix, None);
    }
    let insertion_offset = header_end - line_ending.len();
    prefix.splice(insertion_offset..insertion_offset, header);
    (prefix, Some(request_id))
}

/// Parse the private raw-lifecycle assertion from a complete, bounded HTTP
/// header prefix. The marker is accepted only once and only when its UUID
/// exactly matches the one canonical `x-request-id` header.
pub(crate) fn raw_lifecycle_owner_from_header_prefix(prefix: &[u8]) -> Option<RequestId> {
    let parsed = canonical_request_id_from_header_prefix(prefix)?;
    let mut headers_buf = vec![httparse::EMPTY_HEADER; buffered_head_header_capacity(prefix)];
    let mut request = httparse::Request::new(&mut headers_buf);
    let httparse::Status::Complete(_) = request.parse(prefix).ok()? else {
        return None;
    };
    let mut markers = request
        .headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case(RAW_LIFECYCLE_OWNER_HEADER));
    let marker = markers.next()?;
    if markers.next().is_some() {
        return None;
    }
    let marker_id = std::str::from_utf8(marker.value)
        .ok()
        .and_then(skippy_inference_api::parse_request_id)?;
    (marker_id == parsed).then_some(parsed)
}

fn request_id_from_headers(headers: &[httparse::Header<'_>]) -> RequestId {
    canonical_request_id_from_headers(headers).unwrap_or_default()
}

fn canonical_request_id_from_headers(headers: &[httparse::Header<'_>]) -> Option<RequestId> {
    let request_id_values = headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case("x-request-id"))
        .map(|header| std::str::from_utf8(header.value).ok());
    skippy_inference_api::parse_single_request_id(request_id_values)
}

/// The request id and capsule client nonce this node settles on for a request,
/// as header lines: stamped on the request it forwards, and repeated on every
/// response it builds itself.
fn stamped_header_lines(request_id: RequestId, headers: &[httparse::Header<'_>]) -> String {
    let (nonce, origin) = client_nonce_from_headers(headers);
    let mut lines = format!(
        "x-request-id: {}\r\n{}: {nonce}\r\n",
        request_id.as_uuid(),
        skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str(),
    );
    if let Some(origin) = origin {
        lines.push_str(&format!(
            "{}: {origin}\r\n",
            skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_HEADER.as_str(),
        ));
    }
    lines
}

/// [`stamped_header_lines`], read back off the head they were stamped on.
fn stamped_headers_from_raw(raw: &[u8]) -> String {
    let mut lines = String::new();
    for name in [
        "x-request-id",
        skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str(),
        skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_HEADER.as_str(),
    ] {
        for value in header_values_from_raw(raw, name).unwrap_or_default() {
            super::response::append_safe_header(&mut lines, name, &value);
        }
    }
    lines
}

/// Resolve the capsule client nonce for a forwarded request, using the same
/// single-valid-UUIDv4 acceptance rule as the axum frontend ingress.
///
/// Returns the nonce value to stamp and, only when this ingress minted it, the
/// trusted origin marker to stamp alongside it. A forwarded (client-supplied)
/// nonce is returned with no origin marker, so a caller can never make a value
/// it chose look as though this frontend minted it.
fn client_nonce_from_headers(headers: &[httparse::Header<'_>]) -> (String, Option<&'static str>) {
    let nonce_header = skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str();
    let inbound = headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case(nonce_header))
        .map(|header| std::str::from_utf8(header.value).ok());
    match skippy_inference_api::parse_single_client_nonce(inbound) {
        Some(value) => (
            value
                .to_str()
                .expect("a parsed UUIDv4 nonce is always ASCII")
                .to_string(),
            None,
        ),
        None => (
            skippy_inference_api::lifecycle::generate_client_nonce()
                .to_str()
                .expect("a minted UUIDv4 nonce is always ASCII")
                .to_string(),
            Some(skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_FRONTEND),
        ),
    }
}

/// Reads more of a request body, failing once the body falls behind its
/// minimum-rate deadline.
async fn read_body_more<S: AsyncRead + Unpin>(
    stream: &mut S,
    buf: &mut Vec<u8>,
    deadline: tokio::time::Instant,
) -> Result<()> {
    tokio::time::timeout_at(deadline, read_more(stream, buf))
        .await
        .unwrap_or_else(|_| Err(anyhow::anyhow!("timed out reading HTTP request body")))
}

async fn read_more<S: AsyncRead + Unpin>(stream: &mut S, buf: &mut Vec<u8>) -> Result<()> {
    let mut chunk = [0u8; 8192];
    let n = stream.read(&mut chunk).await?;
    if n == 0 {
        bail!("unexpected EOF while reading HTTP request");
    }
    buf.extend_from_slice(&chunk[..n]);
    Ok(())
}

fn request_requires_json_transform(path: &str, body: &[u8], plugin_manager_present: bool) -> bool {
    skippy_inference_api::request_body_requires_json_normalization(path, body)
        || (plugin_manager_present
            && path.split('?').next().unwrap_or(path) == "/v1/chat/completions"
            && std::str::from_utf8(body).ok().is_some_and(|body_text| {
                body_text.contains("mesh://blob/")
                    || body_text.contains("\"blob_token\"")
                    || body_text.contains("\"mesh_token\"")
                    || body_text.contains("\"input_audio\"")
                    || body_text.contains("\"input_image\"")
            }))
}

pub(super) fn parse_json_body_from_http_request(raw: &[u8]) -> Option<serde_json::Value> {
    let header_end = raw.windows(4).position(|window| window == b"\r\n\r\n")? + 4;
    serde_json::from_slice(&raw[header_end..]).ok()
}

/// Legacy lifecycle paths formerly handled by the peer-reachable OpenAI
/// ingress. They remain recognizable only so callers can return an explicit
/// compatibility response instead of routing them as inference.
pub fn is_legacy_lifecycle_path(path: &str) -> bool {
    let path = path.split('?').next().unwrap_or(path);
    matches!(path, "/mesh/load" | "/mesh/drop")
}

fn is_tokenize_request(method: &str, path: &str) -> bool {
    method == "POST" && path == "/v1/tokenize"
}

pub fn rewrite_public_model_alias(
    request: &mut BufferedHttpRequest,
    models: &[String],
    descriptors: &[mesh::ServedModelDescriptor],
) {
    let Some(requested) = request.model_name.as_deref() else {
        return;
    };
    if request.is_tokenize_request() {
        // Tokenizer identity is authoritative end to end. Rewriting only the
        // routing key would send a different expected identity to the target
        // and correctly fail its authority check. Require an exact served
        // identity instead.
        return;
    }
    if requested == "auto" || models.iter().any(|model| model == requested) {
        return;
    }
    let Some(internal) = internal_model_for_public_id(requested, models, descriptors) else {
        return;
    };
    rewrite_model_field(request, &internal);
}

pub(crate) fn internal_model_for_public_id(
    requested: &str,
    models: &[String],
    descriptors: &[mesh::ServedModelDescriptor],
) -> Option<String> {
    let (requested_base, requested_profile) =
        crate::network::openai::ingress::parse_model_with_profile(requested);

    models.iter().find_map(|model| {
        let (model_base, model_profile) =
            crate::network::openai::ingress::parse_model_with_profile(model);
        let descriptor = descriptor_for_model(descriptors, model_base);
        let public_id = public_model_id(model_base, descriptor, model_profile);
        if public_id == requested {
            return Some(model.clone());
        }
        let (public_base, _public_profile) =
            crate::network::openai::ingress::parse_model_with_profile(&public_id);
        if public_base == requested_base && requested_profile.is_empty() {
            return Some(model.clone());
        }
        None
    })
}

#[cfg(test)]
#[path = "request_parse_tests.rs"]
mod tests;
