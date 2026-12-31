//! Resuming a committed chat-completion stream on another target (#2998).
//!
//! Off by default; the routing node turns it on with `MESH_LLM_STREAM_RESUME=1`.
//! A resumed answer is stitched from two hosts and is not bit-identical to what
//! the lost host would have produced (#1233), so an operator opts into it.
//!
//! A request resumes at most once in all: one held caller stream, one
//! continuation. That continuation goes to the remaining targets in their
//! usual order (the lost host is not retried) until one commits: a target that
//! is busy or failing passes it on, but a target whose answer opens a new turn
//! instead of continuing the text (see [`continuation_opens_new_turn`]) ends
//! the resume, since the next one would be asked for the same thing. The
//! continuation's output cap is what the caller's cap leaves after what was
//! already streamed. A resumed
//! request is counted as `resumed` in the routing metrics, on its own and as a
//! successful request.
//!
//! A stream is resumed only when it really broke: a read error or an end
//! without `[DONE]`, which is how a lost QUIC connection, a reset stream or a
//! peer leaving the mesh reach the relay. Silence alone never cuts a stream: a
//! long prefill, a slow split stage or a model between phases is healthy.
//!
//! Only models whose template continues a prefilled assistant turn as plain
//! text are armed (see [`model_supports_resume`]): a reasoning template or a
//! Harmony channel template renders the prefill as a closed turn, and its
//! answer would be a second one under the same id.
//!
//! A request that sets `max_tokens` or `max_completion_tokens` resumes only
//! when the backend stated how many tokens the caller received, up to and
//! including the last delivered content. A frame can carry several tokens, so
//! counting frames cannot prove that budget remains. The route loop asks for
//! that count on every content chunk (see [`with_counts_requested`]) and the
//! relay takes it off again before the caller sees the chunk. A backend that
//! does not know the header states no count: its capped streams are not
//! resumed, and their failure stays visible to the caller. Uncapped requests
//! need no count.
//!
//! The state lives in a task-local the route loop scopes around its attempts,
//! as `private_scope` and `probe` do for theirs: the relay records what the
//! caller received and a later attempt runs as the continuation of that
//! stream, without a new parameter through every dispatch path.

use super::delivered_count::has_content;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::openai::request_parse::header_values_from_parsed_raw;
use serde_json::Value;
use std::borrow::Cow;
use std::cell::RefCell;

/// Asks Skippy to state on each content chunk of a streamed chat answer the
/// usage behind all the text so far: `1` turns it on. A backend that does not
/// know the header ignores it.
const STREAM_DELTA_USAGE_HEADER: &str = "x-stream-delta-usage";

tokio::task_local! {
    static STREAM_RESUME: RefCell<StreamResume>;
}

#[derive(Debug, Default)]
pub(in crate::network::openai) struct StreamResume {
    /// Set by the route loop before each attempt: another target is left
    /// and the request is one another target can continue.
    allow: bool,
    /// The output cap the request set itself, if any.
    completion_cap: Option<u64>,
    /// Whether the caller asked for the final usage chunk; its other chunks
    /// then carry a null `usage`.
    include_usage: bool,
    /// Whether the caller asked for a running usage on every chunk
    /// (`stream_options.continuous_usage_stats`, a vLLM option).
    continuous_usage: bool,
    /// Whether this node, not the caller, asked the current attempt's target
    /// to state counts on its content chunks.
    counts_requested: bool,
    /// Filled by the relay when a committed stream broke and it held the
    /// caller's stream open instead of ending it.
    delivered: Option<DeliveredStream>,
    /// Set by the route loop before the attempt that continues the stream.
    continuation: Option<StreamContinuation>,
    /// Whether this request already resumed once.
    resumed: bool,
    /// The response artifact capture of a stream held open for resume, so
    /// the continuation completes the same artifact instead of recording the
    /// stitched answer as never assembled.
    response_capture: Option<crate::logging::OpenAiStreamArtifactCapture>,
    /// The completion tokens the caller received before the continuation
    /// attempt. The continuation itself is consumed when its relay begins,
    /// so the prior is kept here for the parent completion event, which must
    /// match the caller's stitched usage frames.
    prior_completion_tokens: u64,
    /// Whether the routed model's template continues a prefill (see
    /// [`model_supports_resume`]); set once before the route loop.
    model_resumable: bool,
}

/// What the caller received before the stream broke.
#[derive(Debug, Clone, Default)]
pub(in crate::network::openai) struct DeliveredStream {
    pub(in crate::network::openai) content: String,
    /// Completion tokens behind `content`, as far as the stream shows them:
    /// the last count the backend stated plus one per content frame after it,
    /// else one per content frame. A frame can carry several tokens, so this
    /// is a lower bound unless the backend's count covers all of `content`.
    pub(in crate::network::openai) completion_tokens: u64,
    pub(in crate::network::openai) id: Option<Value>,
    pub(in crate::network::openai) created: Option<Value>,
    pub(in crate::network::openai) model: Option<Value>,
}

/// How a resumed attempt rewrites its stream into the caller's.
#[derive(Debug, Clone)]
pub(in crate::network::openai) struct StreamContinuation {
    pub(in crate::network::openai) id: Option<Value>,
    pub(in crate::network::openai) created: Option<Value>,
    pub(in crate::network::openai) model: Option<Value>,
    pub(in crate::network::openai) prior_completion_tokens: u64,
    /// What the caller already received, so the continuation's response
    /// digest covers the whole stitched answer.
    pub(in crate::network::openai) delivered_content: String,
}

/// Run `future` with resume state available to the route loop and relay.
pub(in crate::network::openai) async fn with_stream_resume<F: std::future::Future>(
    future: F,
) -> F::Output {
    STREAM_RESUME
        .scope(RefCell::new(StreamResume::default()), future)
        .await
}

fn with<T>(f: impl FnOnce(&mut StreamResume) -> T) -> Option<T> {
    STREAM_RESUME
        .try_with(|cell| f(&mut cell.borrow_mut()))
        .ok()
}

const ENABLE_ENV: &str = "MESH_LLM_STREAM_RESUME";

/// Whether this node resumes broken streams at all (`MESH_LLM_STREAM_RESUME=1`).
pub(in crate::network::openai) fn enabled() -> bool {
    #[cfg(test)]
    if ENABLED_FOR_TEST
        .try_with(|enabled| *enabled)
        .unwrap_or(false)
    {
        return true;
    }
    enabled_from(std::env::var(ENABLE_ENV).ok().as_deref())
}

#[cfg(test)]
tokio::task_local! {
    /// Turns resume on for one test task without touching the process
    /// environment the other tests share.
    pub(in crate::network::openai) static ENABLED_FOR_TEST: bool;
}

#[cfg(test)]
tokio::task_local! {
    /// Stands in for the served descriptors' verdict on the routed model in
    /// a test node that serves no descriptor.
    pub(in crate::network::openai) static MODEL_RESUMABLE_FOR_TEST: bool;
}

fn enabled_from(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Before the route loop: whether the routed model may be resumed at all
/// (see [`model_supports_resume`]).
pub(in crate::network::openai) fn set_model_resumable(resumable: bool) {
    with(|state| state.model_resumable = resumable);
}

/// Before each attempt: whether its stream may be held open for a resume.
/// Needs another target, the node's opt-in, a model whose template continues
/// a prefill ([`set_model_resumable`]), and a request another target can
/// continue from the delivered text alone (see [`request_supports_resume`]).
pub(in crate::network::openai) fn set_allowed(another_target: bool, raw: &[u8]) {
    let model_resumable = with(|state| state.model_resumable).unwrap_or(false);
    set_allowed_when(another_target && model_resumable && enabled(), raw);
}

/// Whether `model`'s chat template continues a prefilled assistant turn as
/// plain text, judged on the mesh side from what it knows of the model.
/// `reasoning` is the model's reasoning capability as its served descriptors
/// report it, `None` when no descriptor names the model. A reasoning
/// template opens a thinking block and a Harmony template (gpt-oss) opens a
/// channel before the text, so both render the prefill as a closed turn; an
/// unknown model is not armed either.
pub(in crate::network::openai) fn model_supports_resume(
    model: &str,
    reasoning: Option<crate::models::CapabilityLevel>,
) -> bool {
    let name = model.to_ascii_lowercase();
    let harmony = name.contains("gpt-oss") || name.contains("harmony");
    !harmony && reasoning == Some(crate::models::CapabilityLevel::None)
}

/// For a continuation's frame: `None` when it carries no output yet, else
/// whether that first output opens a new turn instead of continuing the
/// delivered text. A thinking block, a channel or role token, reasoning
/// content or a tool call is a fresh answer, which must not be relayed into
/// the caller's stream. The check reads the first output frame only, as a
/// backstop behind [`model_supports_resume`].
pub(in crate::network::openai) fn continuation_opens_new_turn(data: &str) -> Option<bool> {
    let value = serde_json::from_str::<Value>(data).ok()?;
    let delta = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("delta"))?;
    let set = |key: &str| delta.get(key).is_some_and(|value| !value.is_null());
    if set("reasoning_content") || set("tool_calls") {
        return Some(true);
    }
    let content = delta
        .get("content")
        .and_then(Value::as_str)
        .filter(|content| !content.is_empty())?;
    let head = content.trim_start();
    Some(
        [
            "<think>",
            "<|channel|>",
            "<|start|>",
            "<|im_start|>",
            "<|assistant|>",
        ]
        .iter()
        .any(|token| head.starts_with(token)),
    )
}

/// The env-free form of [`set_allowed`]: arm resume for `raw` directly. Used
/// here and by tests that must not depend on the process environment.
pub(in crate::network::openai) fn set_allowed_when(possible: bool, raw: &[u8]) {
    let body = possible
        .then(|| request_parts(raw).map(|(_, body)| body))
        .flatten();
    let allowed = body.as_ref().is_some_and(request_supports_resume);
    let cap = body.as_ref().and_then(completion_cap);
    let stream_option = |name: &str| {
        body.as_ref()
            .and_then(|body| body.get("stream_options")?.get(name)?.as_bool())
            .unwrap_or(false)
    };
    let include_usage = stream_option("include_usage");
    let continuous_usage = stream_option("continuous_usage_stats");
    with(|state| {
        state.allow = allowed && !state.resumed;
        state.completion_cap = cap;
        state.include_usage = include_usage;
        state.continuous_usage = continuous_usage;
        state.counts_requested = false;
    });
}

/// `raw` as this attempt sends it: with [`STREAM_DELTA_USAGE_HEADER`] added
/// when its stream may be resumed ([`set_allowed`]) and only a stated count
/// can show what its output cap leaves. Unchanged when the caller asks for the
/// counts itself: they are then its own to receive.
pub(in crate::network::openai) fn with_counts_requested(
    raw: &[u8],
    response_adapter: ResponseAdapter,
) -> Cow<'_, [u8]> {
    let needed = response_adapter == ResponseAdapter::OpenAiChatCompletionsStream
        && with(|state| state.allow && state.completion_cap.is_some() && !state.continuous_usage)
            .unwrap_or(false);
    // Skippy reads the first value.
    let ask = needed
        && header_values_from_parsed_raw(raw, STREAM_DELTA_USAGE_HEADER)
            .is_ok_and(|values| values.first().is_none_or(|value| value != "1"));
    let line_end = raw.windows(2).position(|pair| pair == b"\r\n");
    let Some(headers_start) = line_end.filter(|_| ask).map(|at| at + 2) else {
        return Cow::Borrowed(raw);
    };
    with(|state| state.counts_requested = true);
    let mut asking = raw.to_vec();
    asking.splice(
        headers_start..headers_start,
        format!("{STREAM_DELTA_USAGE_HEADER}: 1\r\n").into_bytes(),
    );
    Cow::Owned(asking)
}

/// A client-facing chunk without the count only this node asked for, as the
/// backend would have sent it unasked. Every other frame is unchanged.
pub(in crate::network::openai) fn without_requested_count(data: String) -> String {
    let requested = with(|state| state.counts_requested.then_some(state.include_usage)).flatten();
    let Some(include_usage) = requested else {
        return data;
    };
    let Ok(mut chunk) = serde_json::from_str::<Value>(&data) else {
        return data;
    };
    let unfinished = chunk
        .pointer("/choices/0/finish_reason")
        .is_none_or(Value::is_null);
    let has_text = has_content(&chunk) || has_reasoning(&chunk);
    if !(has_text && unfinished && chunk["usage"].is_object()) {
        return data;
    }
    if include_usage {
        chunk["usage"] = Value::Null;
    } else if let Some(chunk) = chunk.as_object_mut() {
        chunk.remove("usage");
    }
    chunk.to_string()
}

/// Whether `chunk` carries reasoning text.
fn has_reasoning(chunk: &Value) -> bool {
    chunk
        .pointer("/choices/0/delta/reasoning_content")
        .and_then(Value::as_str)
        .is_some_and(|reasoning| !reasoning.is_empty())
}

/// Whether a hand-off may proceed against the request's output cap, given
/// the count the backend stated for all delivered content, if it did. Without
/// a cap any count works. With a cap only a stated count does: a frame can
/// carry several tokens, so counting frames is a lower bound, and a lower
/// bound cannot establish that budget remains. A resume on it could grant the
/// continuation more than the cap leaves, so a capped request keeps its read
/// error instead.
pub(in crate::network::openai) fn budget_left_after_reliable(stated_tokens: Option<u64>) -> bool {
    with(|state| match state.completion_cap {
        None => true,
        Some(cap) => stated_tokens.is_some_and(|tokens| tokens < cap),
    })
    .unwrap_or(false)
}

/// Whether another target can continue this request from the text the
/// caller received. Skippy continues a prefilled assistant turn only for a
/// plain chat request: with tools, a grammar or a JSON schema it renders the
/// prefill as a closed turn (neither the tool-call parser nor the grammar
/// would see the text already written), so the continuation would start a
/// new answer. A non-text prefill cannot be extended, and `n > 1` streams
/// several choices.
fn request_supports_resume(body: &Value) -> bool {
    let set = |key: &str| body.get(key).is_some_and(|value| !value.is_null());
    let tools_requested = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
        && body.get("tool_choice").and_then(Value::as_str) != Some("none");
    let structured = set("grammar")
        || set("json_schema")
        || body.get("response_format").is_some_and(|format| {
            !format.is_null() && format.get("type").and_then(Value::as_str) != Some("text")
        });
    let prefill_extends = body
        .get("prefill_assistant")
        .is_none_or(|prefill| prefill.is_null() || prefill.is_string());
    let one_choice = body.get("n").and_then(Value::as_u64).is_none_or(|n| n <= 1);
    !tools_requested && !structured && prefill_extends && one_choice
}

/// The smallest output cap the request set (`max_tokens` or
/// `max_completion_tokens`).
fn completion_cap(body: &Value) -> Option<u64> {
    ["max_tokens", "max_completion_tokens"]
        .into_iter()
        .filter_map(|key| body.get(key).and_then(Value::as_u64))
        .min()
}

/// The request head and its JSON body; `None` for a chunked or non-JSON body.
fn request_parts(raw: &[u8]) -> Option<(&str, Value)> {
    let header_end = raw.windows(4).position(|window| window == b"\r\n\r\n")? + 4;
    let head = std::str::from_utf8(&raw[..header_end]).ok()?;
    if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        return None;
    }
    let body = serde_json::from_slice(&raw[header_end..]).ok()?;
    Some((head, body))
}

pub(in crate::network::openai) fn allowed() -> bool {
    with(|state| state.allow).unwrap_or(false)
}

pub(in crate::network::openai) fn record_delivered(delivered: DeliveredStream) {
    with(|state| state.delivered = Some(delivered));
}

pub(in crate::network::openai) fn take_delivered() -> Option<DeliveredStream> {
    with(|state| state.delivered.take()).flatten()
}

/// Keep the held stream's response artifact capture for its continuation.
pub(in crate::network::openai) fn stash_response_capture(
    capture: Option<crate::logging::OpenAiStreamArtifactCapture>,
) {
    with(|state| state.response_capture = capture);
}

/// Take the held stream's response artifact capture, if one was stashed.
pub(in crate::network::openai) fn take_response_capture()
-> Option<crate::logging::OpenAiStreamArtifactCapture> {
    with(|state| state.response_capture.take()).flatten()
}

pub(in crate::network::openai) fn begin_continuation(continuation: StreamContinuation) {
    with(|state| {
        state.prior_completion_tokens = continuation.prior_completion_tokens;
        state.continuation = Some(continuation);
        state.resumed = true;
    });
}

/// The completion tokens the caller received before this continuation
/// attempt, as its `StreamContinuation` carried them. The parent completion
/// event adds the same prior to the raw per-attempt usage, so it matches the
/// caller's stitched usage frames. Zero outside a continuation.
pub(in crate::network::openai) fn prior_completion_tokens() -> u64 {
    with(|state| state.prior_completion_tokens).unwrap_or(0)
}

/// `usage` as the caller saw the whole answer. The continuation read the
/// delivered text as prefill, so its prompt counts those tokens and its
/// completion does not: they move from the prompt to the completion, and the
/// total stays the continuation's own. Records of the exchange (its
/// completion event, its terminal outcome) use this; records of one attempt
/// keep the raw count. Unchanged outside a continuation.
pub(in crate::network::openai) fn stitched_usage(
    usage: mesh_llm_events::logging::events::TokenUsage,
) -> mesh_llm_events::logging::events::TokenUsage {
    let prior = prior_completion_tokens();
    mesh_llm_events::logging::events::TokenUsage {
        prompt_tokens: usage
            .prompt_tokens
            .map(|tokens| tokens.saturating_sub(prior)),
        completion_tokens: usage
            .completion_tokens
            .map(|tokens| tokens.saturating_add(prior)),
        ..usage
    }
}

/// The continuation the next relayed attempt must apply, if any. It stays
/// set until a continuation attempt commits, so a target that fails before
/// committing passes it on to the next one.
pub(in crate::network::openai) fn continuation() -> Option<StreamContinuation> {
    with(|state| state.continuation.clone()).flatten()
}

/// Whether this request already resumed a committed stream.
pub(in crate::network::openai) fn resumed() -> bool {
    with(|state| state.resumed).unwrap_or(false)
}

/// The request outcome of a delivered answer: `Resumed` when another target
/// finished a committed stream with a successful status.
pub(in crate::network::openai) fn request_outcome(
    resumed: bool,
    status_code: u16,
    service: crate::network::metrics::RequestService,
) -> crate::network::metrics::RequestOutcome {
    if resumed && (200..300).contains(&status_code) {
        crate::network::metrics::RequestOutcome::Resumed(service)
    } else {
        super::request_outcome_for_status(status_code, service)
    }
}

/// The attempt label for the route log: the attempt that continued a
/// committed stream is `resumed`, whatever it delivered.
pub(in crate::network::openai) fn attempt_label(
    continuing: bool,
    result: &super::RouteAttemptResult,
) -> &'static str {
    if continuing && matches!(result, super::RouteAttemptResult::Delivered { .. }) {
        "resumed"
    } else {
        super::route_attempt_result_label(result)
    }
}

pub(in crate::network::openai) fn finish_continuation() {
    with(|state| state.continuation = None);
}

/// Rewrite one client-facing chunk of the continuing stream into the
/// caller's: drop the opening role frame, keep the first stream's identity,
/// and count the first attempt's output in `usage` as completion rather than
/// prompt (see [`stitched_usage`]). `None` drops the frame.
pub(in crate::network::openai) fn rewrite_continuation_chunk(
    data: &str,
    continuation: &StreamContinuation,
) -> Option<String> {
    let Ok(mut value) = serde_json::from_str::<Value>(data) else {
        return Some(data.to_string());
    };
    if let Some(choice) = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
    {
        let delta = choice.get("delta");
        let only_role = delta.is_some_and(|delta| {
            delta.get("role").is_some()
                && delta
                    .get("content")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
                && delta.get("tool_calls").is_none()
                && delta.get("reasoning_content").is_none()
        }) && choice.get("finish_reason").is_none_or(Value::is_null);
        if only_role {
            return None;
        }
    }
    if let Some(object) = value.as_object_mut() {
        for (key, replacement) in [
            ("id", &continuation.id),
            ("created", &continuation.created),
            ("model", &continuation.model),
        ] {
            if let Some(replacement) = replacement {
                object.insert(key.to_string(), replacement.clone());
            }
        }
        if let Some(usage) = object.get_mut("usage").and_then(Value::as_object_mut) {
            let prior = continuation.prior_completion_tokens;
            if let Some(count) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                usage.insert(
                    "prompt_tokens".to_string(),
                    Value::from(count.saturating_sub(prior)),
                );
            }
            if let Some(count) = usage.get("completion_tokens").and_then(Value::as_u64) {
                usage.insert(
                    "completion_tokens".to_string(),
                    Value::from(count.saturating_add(prior)),
                );
            }
        }
    }
    Some(value.to_string())
}

/// The request to send to the next target: the original one with what the
/// caller received appended to its assistant prefill (Skippy streams only
/// the text it generates after a prefill), and an output cap reduced by what
/// was already streamed. `None` when the request can't be rewritten or its
/// cap is spent.
pub(in crate::network::openai) fn resumed_request(
    raw: &[u8],
    delivered: &DeliveredStream,
) -> Option<Vec<u8>> {
    let (head, mut body) = request_parts(raw)?;
    let object = body.as_object_mut()?;
    let prefill = match object.get("prefill_assistant") {
        None | Some(Value::Null) => delivered.content.clone(),
        Some(Value::String(prefill)) => format!("{prefill}{}", delivered.content),
        Some(_) => return None,
    };
    object.insert("prefill_assistant".to_string(), Value::String(prefill));
    for key in ["max_tokens", "max_completion_tokens"] {
        if let Some(cap) = object.get(key).and_then(Value::as_u64) {
            let left = cap
                .checked_sub(delivered.completion_tokens)
                .filter(|left| *left > 0)?;
            object.insert(key.to_string(), Value::from(left));
        }
    }
    let body = serde_json::to_vec(&body).ok()?;
    let mut rewritten = String::new();
    for line in head.trim_end_matches("\r\n").split("\r\n") {
        if line.to_ascii_lowercase().starts_with("content-length:") {
            rewritten.push_str(&format!("Content-Length: {}\r\n", body.len()));
        } else {
            rewritten.push_str(line);
            rewritten.push_str("\r\n");
        }
    }
    rewritten.push_str("\r\n");
    let mut out = rewritten.into_bytes();
    out.extend_from_slice(&body);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Production compares against the request's output cap only with a
    /// stated count (`budget_left_after_reliable`); this lower-bound variant
    /// stays here to contrast its semantics in the gate test below.
    fn budget_left_after(completion_tokens: u64) -> bool {
        with(|state| {
            state
                .completion_cap
                .is_none_or(|cap| completion_tokens < cap)
        })
        .unwrap_or(false)
    }

    fn continuation() -> StreamContinuation {
        StreamContinuation {
            id: Some(json!("chatcmpl-first")),
            created: Some(json!(100)),
            model: Some(json!("m")),
            prior_completion_tokens: 12,
            delivered_content: "1\n2\n".into(),
        }
    }

    #[test]
    fn the_continuation_drops_its_role_frame_and_takes_the_first_identity() {
        let role = json!({"id":"x","created":2,"model":"m","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]});
        assert_eq!(
            rewrite_continuation_chunk(&role.to_string(), &continuation()),
            None
        );
        let text = json!({"id":"x","created":2,"model":"m","choices":[{"index":0,"delta":{"content":"11"},"finish_reason":null}]});
        let rewritten: Value = serde_json::from_str(
            &rewrite_continuation_chunk(&text.to_string(), &continuation()).unwrap(),
        )
        .unwrap();
        assert_eq!(rewritten["id"], "chatcmpl-first");
        assert_eq!(rewritten["created"], 100);
        assert_eq!(rewritten["choices"][0]["delta"]["content"], "11");
    }

    #[test]
    fn resuming_is_off_unless_the_node_opts_in() {
        assert!(!enabled_from(None));
        assert!(!enabled_from(Some("")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some("off")));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some(" TRUE ")));
    }

    #[test]
    fn only_a_plain_template_model_is_armed() {
        use crate::models::CapabilityLevel;
        assert!(model_supports_resume(
            "Llama-3.2-1B-Instruct",
            Some(CapabilityLevel::None)
        ));
        assert!(!model_supports_resume(
            "Qwen3-8B",
            Some(CapabilityLevel::Likely)
        ));
        assert!(!model_supports_resume(
            "DeepSeek-R1",
            Some(CapabilityLevel::Supported)
        ));
        assert!(!model_supports_resume(
            "gpt-oss-20b",
            Some(CapabilityLevel::None)
        ));
        assert!(!model_supports_resume("unknown-model", None));
    }

    #[test]
    fn a_continuation_that_opens_a_new_turn_is_refused() {
        let frame = |delta: Value| json!({"choices":[{"index":0,"delta":delta}]}).to_string();
        assert_eq!(
            continuation_opens_new_turn(&frame(json!({"role":"assistant"}))),
            None
        );
        assert_eq!(
            continuation_opens_new_turn(&frame(json!({"content":""}))),
            None
        );
        assert_eq!(
            continuation_opens_new_turn(&frame(json!({"content":" 3\n"}))),
            Some(false)
        );
        for opened in [
            "<think>",
            " <think>\nhm",
            "<|channel|>final",
            "<|im_start|>assistant",
        ] {
            assert_eq!(
                continuation_opens_new_turn(&frame(json!({ "content": opened }))),
                Some(true),
                "{opened}"
            );
        }
        assert_eq!(
            continuation_opens_new_turn(&frame(json!({"reasoning_content":"hm"}))),
            Some(true)
        );
        assert_eq!(
            continuation_opens_new_turn(&frame(json!({"tool_calls":[{"index":0}]}))),
            Some(true)
        );
    }

    /// The continuation's prompt already holds the 12 delivered tokens as
    /// prefill: they count once, as completion, in the frame and the records.
    #[tokio::test]
    async fn usage_counts_the_delivered_text_once() {
        let usage = json!({"id":"x","choices":[],"usage":{"prompt_tokens":70,"completion_tokens":30,"total_tokens":100}});
        let rewritten: Value = serde_json::from_str(
            &rewrite_continuation_chunk(&usage.to_string(), &continuation()).unwrap(),
        )
        .unwrap();
        assert_eq!(rewritten["usage"]["prompt_tokens"], 58);
        assert_eq!(rewritten["usage"]["completion_tokens"], 42);
        assert_eq!(rewritten["usage"]["total_tokens"], 100);

        with_stream_resume(async {
            begin_continuation(continuation());
            let stitched = stitched_usage(mesh_llm_events::logging::events::TokenUsage {
                prompt_tokens: Some(70),
                completion_tokens: Some(30),
                total_tokens: Some(100),
                ..Default::default()
            });
            assert_eq!(stitched.prompt_tokens, Some(58));
            assert_eq!(stitched.completion_tokens, Some(42));
            assert_eq!(stitched.total_tokens, Some(100));
        })
        .await;
    }

    #[test]
    fn the_resumed_request_carries_the_prefill_and_a_reduced_cap() {
        let body = json!({"model":"m","stream":true,"max_tokens":40,"messages":[{"role":"user","content":"Count."}]}).to_string();
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let delivered = DeliveredStream {
            content: "1\n2\n".into(),
            completion_tokens: 4,
            ..DeliveredStream::default()
        };
        let resumed = resumed_request(raw.as_bytes(), &delivered).unwrap();
        let text = String::from_utf8(resumed).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        assert!(head.contains(&format!("Content-Length: {}", body.len())));
        let body: Value = serde_json::from_str(body).unwrap();
        assert_eq!(body["prefill_assistant"], "1\n2\n");
        assert_eq!(body["max_tokens"], 36);
    }

    fn raw(body: Value) -> Vec<u8> {
        let body = body.to_string();
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn resumed_body(body: Value, delivered: &DeliveredStream) -> Option<Value> {
        let resumed = resumed_request(&raw(body), delivered)?;
        let text = String::from_utf8(resumed).unwrap();
        Some(serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap())
    }

    #[test]
    fn the_delivered_text_extends_an_existing_prefill() {
        let delivered = DeliveredStream {
            content: "world".into(),
            completion_tokens: 1,
            ..DeliveredStream::default()
        };
        let body = json!({"stream":true,"prefill_assistant":"Hello ","messages":[{"role":"user","content":"Greet."}]});
        assert_eq!(
            resumed_body(body, &delivered).unwrap()["prefill_assistant"],
            "Hello world"
        );
        let message = json!({"stream":true,"prefill_assistant":{"role":"assistant","content":"Hi"},"messages":[]});
        assert!(resumed_body(message, &delivered).is_none());
    }

    #[test]
    fn only_a_plain_chat_request_can_be_continued_from_its_text() {
        let plain = json!({"stream":true,"messages":[]});
        assert!(request_supports_resume(&plain));
        for (key, value) in [
            ("tool_choice", json!("none")),
            ("response_format", json!({"type":"text"})),
            ("prefill_assistant", json!("Sure, ")),
            ("tools", json!([])),
            ("n", json!(1)),
        ] {
            let mut body = plain.clone();
            body[key] = value;
            assert!(request_supports_resume(&body), "{key}");
        }
        for (key, value) in [
            (
                "tools",
                json!([{"type":"function","function":{"name":"f"}}]),
            ),
            ("grammar", json!("root ::= \"a\"")),
            ("json_schema", json!({"type":"object"})),
            ("response_format", json!({"type":"json_object"})),
            (
                "prefill_assistant",
                json!({"role":"assistant","content":"Hi"}),
            ),
            ("n", json!(2)),
        ] {
            let mut body = plain.clone();
            body[key] = value;
            assert!(!request_supports_resume(&body), "{key}");
        }
    }

    #[test]
    fn a_spent_cap_leaves_nothing_to_continue() {
        let body = json!({"stream":true,"max_tokens":4,"max_completion_tokens":6,"messages":[]});
        assert_eq!(completion_cap(&body), Some(4));
        let spent = DeliveredStream {
            content: "abcd".into(),
            completion_tokens: 4,
            ..DeliveredStream::default()
        };
        assert!(resumed_body(body.clone(), &spent).is_none());
        let three = DeliveredStream {
            completion_tokens: 3,
            ..spent
        };
        let resumed = resumed_body(body, &three).unwrap();
        assert_eq!(resumed["max_tokens"], 1);
        assert_eq!(resumed["max_completion_tokens"], 3);
    }

    #[tokio::test]
    async fn a_request_outside_the_supported_shape_is_never_held_open() {
        with_stream_resume(async {
            set_allowed_when(true, &raw(json!({"stream":true,"max_tokens":4,"messages":[]})));
            assert!(allowed());
            assert!(budget_left_after(3));
            assert!(!budget_left_after(4));
            // A capped request needs a stated count for a hand-off: a
            // lower bound cannot establish that budget remains.
            assert!(!budget_left_after_reliable(None));
            assert!(budget_left_after_reliable(Some(3)));
            assert!(!budget_left_after_reliable(Some(4)));
            // Without a cap any count works.
            set_allowed_when(true, &raw(json!({"stream":true,"messages":[]})));
            assert!(budget_left_after_reliable(None));
            let tools = json!({"stream":true,"tools":[{"type":"function","function":{"name":"f"}}],"messages":[]});
            set_allowed_when(true, &raw(tools));
            assert!(!allowed());
            set_allowed_when(false, &raw(json!({"stream":true,"messages":[]})));
            assert!(!allowed());
        })
        .await;
    }

    const CHAT_STREAM: ResponseAdapter = ResponseAdapter::OpenAiChatCompletionsStream;

    #[tokio::test]
    async fn counts_are_requested_only_for_a_capped_stream_that_may_resume() {
        with_stream_resume(async {
            let capped = raw(json!({"stream":true,"max_tokens":4,"messages":[]}));
            let asks = |raw: &[u8], adapter| {
                String::from_utf8(with_counts_requested(raw, adapter).into_owned())
                    .unwrap()
                    .starts_with(
                        "POST /v1/chat/completions HTTP/1.1\r\nx-stream-delta-usage: 1\r\n",
                    )
            };
            set_allowed_when(true, &capped);
            assert!(asks(&capped, CHAT_STREAM));
            assert!(!asks(&capped, ResponseAdapter::OpenAiResponsesStream));
            assert!(!asks(&capped, ResponseAdapter::None));

            set_allowed_when(false, &capped);
            assert!(
                !asks(&capped, CHAT_STREAM),
                "no other target, or resume is off"
            );

            let uncapped = raw(json!({"stream":true,"messages":[]}));
            set_allowed_when(true, &uncapped);
            assert!(!asks(&uncapped, CHAT_STREAM));

            begin_continuation(continuation());
            set_allowed_when(true, &capped);
            assert!(
                !asks(&capped, CHAT_STREAM),
                "a request resumes at most once"
            );
        })
        .await;
    }

    #[tokio::test]
    async fn only_counts_this_node_asked_for_are_taken_off() {
        let counted = json!({"id":"x","choices":[{"index":0,"delta":{"content":"1"},"finish_reason":null}],"usage":{"completion_tokens":1}});
        let taken_off = |raw: Vec<u8>| {
            set_allowed_when(true, &raw);
            with_counts_requested(&raw, CHAT_STREAM);
            serde_json::from_str::<Value>(&without_requested_count(counted.to_string())).unwrap()
        };
        with_stream_resume(async {
            let body = json!({"stream":true,"max_tokens":4,"messages":[]});
            let chunk = taken_off(raw(body.clone()));
            assert_eq!(chunk["choices"], counted["choices"]);
            assert!(chunk.get("usage").is_none());

            // The frames around the counts keep their usage.
            for kept in [
                json!({"id":"x","choices":[],"usage":{"completion_tokens":3}}),
                json!({"id":"x","choices":[{"index":0,"delta":{"content":"2"},"finish_reason":"stop"}],"usage":{"completion_tokens":3}}),
            ] {
                assert_eq!(without_requested_count(kept.to_string()), kept.to_string());
            }

            // With include_usage a content chunk carries a null usage.
            let mut include_usage = body.clone();
            include_usage["stream_options"] = json!({"include_usage":true});
            assert_eq!(taken_off(raw(include_usage)).get("usage"), Some(&Value::Null));

            let client_asks = String::from_utf8(raw(body))
                .unwrap()
                .replace("Host: x\r\n", "Host: x\r\nX-Stream-Delta-Usage: 1\r\n");
            assert_eq!(taken_off(client_asks.into_bytes()), counted);
            let running_usage = json!({"stream":true,"max_tokens":4,"messages":[],
                "stream_options":{"include_usage":true,"continuous_usage_stats":true}});
            assert_eq!(taken_off(raw(running_usage)), counted);
        })
        .await;
    }

    #[tokio::test]
    async fn requested_counts_are_taken_off_reasoning_chunks() {
        let counted = json!({"id":"x","choices":[{"index":0,"delta":{"reasoning_content":"1"},"finish_reason":null}],"usage":{"completion_tokens":1}});
        with_stream_resume(async {
            for (include_usage, usage) in [(false, None), (true, Some(&Value::Null))] {
                let raw = raw(json!({"stream":true,"max_tokens":4,"messages":[],
                    "stream_options":{"include_usage":include_usage}}));
                set_allowed_when(true, &raw);
                with_counts_requested(&raw, CHAT_STREAM);
                let chunk = without_requested_count(counted.to_string());
                let chunk = serde_json::from_str::<Value>(&chunk).unwrap();
                assert_eq!(chunk["choices"], counted["choices"]);
                assert_eq!(chunk.get("usage"), usage);
            }
        })
        .await;
    }

    fn delivered(status_code: u16) -> super::super::RouteAttemptResult {
        super::super::RouteAttemptResult::Delivered {
            status_code,
            usage: None,
            cache_cost: None,
            output_digests: Default::default(),
        }
    }

    #[test]
    fn a_resumed_answer_counts_as_resumed_only_when_it_succeeded() {
        use crate::network::metrics::{RequestOutcome, RequestService};
        let remote = RequestService::Remote;
        assert_eq!(
            request_outcome(true, 200, remote),
            RequestOutcome::Resumed(remote)
        );
        assert_eq!(
            request_outcome(false, 200, remote),
            RequestOutcome::Success(remote)
        );
        assert_eq!(
            request_outcome(true, 503, remote),
            RequestOutcome::Rejected(remote)
        );
    }

    #[test]
    fn the_attempt_that_continues_a_stream_is_labelled_resumed() {
        assert_eq!(attempt_label(true, &delivered(200)), "resumed");
        assert_eq!(attempt_label(false, &delivered(200)), "delivered");
        let broke = super::super::RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: super::super::CommittedStreamFailureCause::Truncated,
        };
        assert_eq!(attempt_label(true, &broke), "committed_stream_failure");
    }
}
