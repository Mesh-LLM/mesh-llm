//! Streaming HTTP chunked framing verification and raw SSE inspection for
//! passthrough (`ResponseAdapter::None`) response relays.

use super::common::{parse_token_usage_from_json, sse_data_json_is_openai_error};
use mesh_llm_events::logging::events::TokenUsage;
use serde_json::Value;

const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;
const MAX_TRAILER_BYTES: usize = 64 * 1024;
const MAX_SSE_LINE_BYTES: usize = 256 * 1024;
const MAX_SSE_EVENT_BYTES: usize = 256 * 1024;

/// Tells a body that reached the end its HTTP framing announced from a prefix.
pub(super) struct BodyFraming {
    chunks: Option<ChunkedFramingTracker>,
    missing: Option<usize>,
}

impl BodyFraming {
    pub(super) fn new(chunked: bool, content_length: Option<usize>) -> Self {
        Self {
            chunks: chunked.then(ChunkedFramingTracker::default),
            missing: content_length,
        }
    }

    pub(super) fn feed(&mut self, bytes: &[u8], mut on_entity: impl FnMut(&[u8])) {
        if let Some(chunks) = &mut self.chunks {
            return chunks.feed(bytes, on_entity);
        }
        if let Some(missing) = &mut self.missing {
            *missing = missing.saturating_sub(bytes.len());
        }
        on_entity(bytes);
    }

    /// `read_failed` only counts for a body that runs until the connection
    /// closes: the others say themselves where they end.
    pub(super) fn is_cut(&self, read_failed: bool) -> bool {
        match &self.chunks {
            Some(chunks) => chunks.finish() == ChunkedFramingStatus::Truncated,
            None => self.missing.map_or(read_failed, |missing| missing > 0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChunkedFramingStatus {
    Complete,
    Truncated,
}

enum ChunkState {
    Size(Vec<u8>),
    Data(u64),
    DataCrLf(u8),
    Trailers { line: Vec<u8>, total: usize },
    Done,
    Invalid,
}

/// Incremental HTTP/1.1 `Transfer-Encoding: chunked` framing validator.
///
/// Decodes entity bytes on the fly without buffering the whole response so a
/// raw passthrough relay can inspect SSE payloads across arbitrary chunk
/// boundaries and detect premature EOF before the terminating `0\r\n\r\n`.
pub(super) struct ChunkedFramingTracker {
    state: ChunkState,
}

impl Default for ChunkedFramingTracker {
    fn default() -> Self {
        Self {
            state: ChunkState::Size(Vec::new()),
        }
    }
}

impl ChunkedFramingTracker {
    pub(super) fn feed(&mut self, mut bytes: &[u8], mut on_entity: impl FnMut(&[u8])) {
        while !bytes.is_empty() {
            match &mut self.state {
                ChunkState::Size(line) => {
                    let byte = bytes[0];
                    bytes = &bytes[1..];
                    line.push(byte);
                    if line.len() > MAX_CHUNK_LINE_BYTES {
                        self.state = ChunkState::Invalid;
                    } else if line.ends_with(b"\r\n") {
                        self.state = match parse_chunk_size(line) {
                            Some(0) => ChunkState::Trailers {
                                line: Vec::new(),
                                total: 0,
                            },
                            Some(size) => ChunkState::Data(size),
                            None => ChunkState::Invalid,
                        };
                    }
                }
                ChunkState::Data(remaining) => {
                    let count = usize::try_from(*remaining)
                        .unwrap_or(usize::MAX)
                        .min(bytes.len());
                    on_entity(&bytes[..count]);
                    bytes = &bytes[count..];
                    *remaining -= count as u64;
                    if *remaining == 0 {
                        self.state = ChunkState::DataCrLf(0);
                    }
                }
                ChunkState::DataCrLf(pos) => {
                    let byte = bytes[0];
                    bytes = &bytes[1..];
                    if byte != b"\r\n"[*pos as usize] {
                        self.state = ChunkState::Invalid;
                    } else {
                        *pos += 1;
                        if *pos == 2 {
                            self.state = ChunkState::Size(Vec::new());
                        }
                    }
                }
                ChunkState::Trailers { line, total } => {
                    let byte = bytes[0];
                    bytes = &bytes[1..];
                    line.push(byte);
                    *total += 1;
                    if *total > MAX_TRAILER_BYTES {
                        self.state = ChunkState::Invalid;
                    } else if line.ends_with(b"\r\n") {
                        if line.len() == 2 {
                            self.state = ChunkState::Done;
                        } else {
                            line.clear();
                        }
                    }
                }
                ChunkState::Done | ChunkState::Invalid => return,
            }
        }
    }

    pub(super) fn finish(&self) -> ChunkedFramingStatus {
        match self.state {
            ChunkState::Done => ChunkedFramingStatus::Complete,
            _ => ChunkedFramingStatus::Truncated,
        }
    }
}

fn parse_chunk_size(line: &[u8]) -> Option<u64> {
    let line = std::str::from_utf8(line.strip_suffix(b"\r\n")?).ok()?;
    let size = line.split(';').next()?.trim();
    if size.is_empty() || !size.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(size, 16).ok()
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct RawSseOutcome {
    /// The response digest over the `choices[0].text` the stream carried, when
    /// it was a completions stream; all-`None` otherwise.
    pub(super) output_digests: crate::plugin::openai_exchange::ExchangeOutputDigests,
    pub(super) usage: Option<TokenUsage>,
    pub(super) saw_output_frame: bool,
    pub(super) saw_done: bool,
    pub(super) saw_error: bool,
}

/// Incremental SSE inspector for raw passthrough streams.
///
/// Ignores comment/keep-alive lines (`: ...`), signals `on_first_output` on the
/// first parsed frame containing generated output, extracts token usage from
/// JSON frames, and detects explicit SSE error frames (`event: error` or
/// OpenAI-shaped `{"error": ...}` payloads) while original bytes are relayed
/// untouched.
#[derive(Default)]
pub(super) struct RawSseInspector {
    line: Vec<u8>,
    line_overflowed: bool,
    line_overflowed_is_data: bool,
    event_data: Vec<u8>,
    event_overflowed: bool,
    event_is_error: bool,
    has_data_line: bool,
    last_byte_was_cr: bool,
    /// The stream's first line was seen; only that line may start with a
    /// UTF-8 BOM, which SSE drops.
    first_line_done: bool,
    saw_output_frame: bool,
    saw_done: bool,
    saw_error: bool,
    usage: Option<TokenUsage>,
    completion: super::completions_stream_digest::StreamedCompletionAssembly,
}

impl RawSseInspector {
    pub(super) fn feed(&mut self, bytes: &[u8], mut on_first_output: impl FnMut()) {
        for &byte in bytes {
            // SSE line boundaries are CR, LF or CRLF, the same as for the
            // client the bytes are relayed to.
            let after_cr = std::mem::replace(&mut self.last_byte_was_cr, byte == b'\r');
            if byte == b'\n' && after_cr {
                continue;
            }
            if byte == b'\n' || byte == b'\r' {
                self.flush_line(&mut on_first_output);
            } else if !self.line_overflowed {
                if self.line.len() < MAX_SSE_LINE_BYTES {
                    self.line.push(byte);
                } else {
                    self.line_overflowed = true;
                    // An initial BOM belongs to the first line, not to its field.
                    let field = if self.first_line_done {
                        &self.line[..]
                    } else {
                        self.line
                            .strip_prefix(b"\xEF\xBB\xBF")
                            .unwrap_or(&self.line)
                    };
                    self.line_overflowed_is_data = field.starts_with(b"data:");
                    self.line.clear();
                }
            }
        }
    }

    /// Finalize SSE inspection at EOF.
    ///
    /// Per the SSE specification, a pending event that never received its
    /// terminating blank line (`\n\n` or `\r\n\r\n`) is discarded so a stream
    /// cut off right after `data: [DONE]` never counts as cleanly terminated.
    pub(super) fn finish(self) -> RawSseOutcome {
        RawSseOutcome {
            // Only a stream that ended with `[DONE]` is whole: a clean EOF
            // after some text is a truncation, whatever the delivery policy.
            output_digests: if self.saw_done {
                self.completion.output_digests()
            } else {
                Default::default()
            },
            usage: self.usage,
            saw_output_frame: self.saw_output_frame,
            saw_done: self.saw_done,
            saw_error: self.saw_error,
        }
    }

    fn flush_line(&mut self, on_first_output: &mut impl FnMut()) {
        if !std::mem::replace(&mut self.first_line_done, true)
            && self.line.starts_with(b"\xEF\xBB\xBF")
        {
            self.line.drain(..3);
        }
        if self.line_overflowed {
            let is_data = self.line_overflowed_is_data;
            self.line_overflowed = false;
            self.line_overflowed_is_data = false;
            self.line.clear();
            if is_data {
                self.has_data_line = true;
                self.event_overflowed = true;
                self.event_data.clear();
            }
            return;
        }
        let trimmed = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
        if trimmed.is_empty() {
            self.line.clear();
            self.dispatch_event(on_first_output);
            return;
        }
        if trimmed.starts_with(b":") {
            self.line.clear();
            return;
        }
        if let Some(rest) = trimmed.strip_prefix(b"event:") {
            self.event_is_error = trim_ascii_whitespace(rest).eq_ignore_ascii_case(b"error");
        } else if trimmed == b"data" || trimmed.starts_with(b"data:") {
            // A bare `data` field is a data line with an empty value.
            let payload =
                strip_leading_ascii_whitespace(trimmed.strip_prefix(b"data:").unwrap_or(b""));
            if !self.event_overflowed {
                let extra = payload.len() + usize::from(self.has_data_line);
                if self.event_data.len() + extra <= MAX_SSE_EVENT_BYTES {
                    if self.has_data_line {
                        self.event_data.push(b'\n');
                    }
                    self.event_data.extend_from_slice(payload);
                } else {
                    self.event_overflowed = true;
                    self.event_data.clear();
                }
            }
            self.has_data_line = true;
        }
        self.line.clear();
    }

    fn dispatch_event(&mut self, on_first_output: &mut impl FnMut()) {
        if !self.has_data_line && !self.event_is_error {
            return;
        }
        let event_is_error = self.event_is_error;
        let event_overflowed = self.event_overflowed;
        let payload = std::mem::take(&mut self.event_data);
        self.event_is_error = false;
        self.has_data_line = false;
        self.event_overflowed = false;

        if event_is_error {
            self.saw_error = true;
            self.completion.invalidate();
            return;
        }
        if event_overflowed {
            // A data event too large to inspect was relayed but not folded.
            self.completion.invalidate();
            return;
        }
        let payload = trim_ascii_whitespace(&payload);
        if self.saw_done {
            // Any data event after `[DONE]`, even an empty one, means it was
            // not the end of the stream, so the text before it is not the
            // whole response.
            self.completion.invalidate();
        }
        if payload.is_empty() {
            return;
        }
        if payload == b"[DONE]" {
            self.saw_done = true;
            return;
        }
        let Ok(json) = serde_json::from_slice::<Value>(payload) else {
            self.completion.invalidate();
            return;
        };
        if sse_data_json_is_openai_error(&json) {
            self.saw_error = true;
            self.completion.invalidate();
            return;
        }
        self.completion.ingest(&json);
        if !self.saw_output_frame && has_generated_output(&json) {
            self.saw_output_frame = true;
            on_first_output();
        }
        if let Some(usage) = parse_token_usage_from_json(&json)
            .or_else(|| json.get("response").and_then(parse_token_usage_from_json))
        {
            self.usage = Some(usage);
        }
    }
}

fn has_generated_output(frame: &Value) -> bool {
    match frame.get("type").and_then(Value::as_str) {
        Some(
            "response.output_text.delta"
            | "response.refusal.delta"
            | "response.function_call_arguments.delta"
            | "response.custom_tool_call_input.delta"
            | "response.reasoning_summary_text.delta"
            | "response.reasoning_text.delta"
            | "response.audio.delta"
            | "response.audio_transcript.delta",
        ) => has_text(&frame["delta"]),
        Some("response.output_item.added") => {
            let item = &frame["item"];
            matches!(
                item["type"].as_str(),
                Some("function_call" | "custom_tool_call")
            ) && has_text(&item["name"])
        }
        _ => frame["choices"]
            .as_array()
            .is_some_and(|choices| choices.iter().any(completion_choice_has_output)),
    }
}

fn completion_choice_has_output(choice: &Value) -> bool {
    let delta = &choice["delta"];
    has_text(&choice["text"])
        || ["content", "refusal", "reasoning", "reasoning_content"]
            .iter()
            .any(|field| has_text(&delta[*field]))
        || has_text(&delta["audio"]["data"])
        || has_text(&delta["audio"]["transcript"])
        || function_delta_has_output(&delta["function_call"])
        || delta["tool_calls"].as_array().is_some_and(|calls| {
            calls.iter().any(|call| {
                function_delta_has_output(&call["function"])
                    || has_text(&call["custom"]["name"])
                    || has_text(&call["custom"]["input"])
            })
        })
}

fn function_delta_has_output(function: &Value) -> bool {
    has_text(&function["name"]) || has_text(&function["arguments"])
}

fn has_text(value: &Value) -> bool {
    value.as_str().is_some_and(|text| !text.is_empty())
}

fn strip_leading_ascii_whitespace(bytes: &[u8]) -> &[u8] {
    bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&[], |start| &bytes[start..])
}

fn trim_ascii_whitespace(bytes: &[u8]) -> &[u8] {
    let bytes = strip_leading_ascii_whitespace(bytes);
    bytes
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map_or(&[], |end| &bytes[..=end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_tracker_validates_complete_and_truncated_streams_for_every_split() {
        let complete = b"8;ext=1\r\ndata: hi\r\n2\r\n\n\n\r\n0\r\nX-Trailer: ok\r\n\r\n";
        for split in 1..=complete.len() {
            let mut tracker = ChunkedFramingTracker::default();
            let mut entity = Vec::new();
            for part in complete.chunks(split) {
                tracker.feed(part, |bytes| entity.extend_from_slice(bytes));
            }
            assert_eq!(tracker.finish(), ChunkedFramingStatus::Complete);
            assert_eq!(entity, b"data: hi\n\n");
        }

        // Every strict prefix before the terminating CRLF is truncated.
        for cut in 0..complete.len() {
            let mut tracker = ChunkedFramingTracker::default();
            tracker.feed(&complete[..cut], |_| {});
            assert_eq!(
                tracker.finish(),
                ChunkedFramingStatus::Truncated,
                "cut at {cut} must be truncated"
            );
        }
    }

    #[test]
    fn sse_inspector_ignores_keepalive_comments_and_signals_on_first_output_frame() {
        let mut inspector = RawSseInspector::default();
        let mut first_output_calls = 0usize;
        inspector.feed(b": keep-alive\n\n: another comment\r\n\r\n", || {
            first_output_calls += 1;
        });
        assert_eq!(
            first_output_calls, 0,
            "keep-alive comments must not trigger FirstOutput"
        );

        inspector.feed(b"data: {\"choices\":[{\"text\":\"hello\"}]}\n\n", || {
            first_output_calls += 1;
        });
        assert_eq!(
            first_output_calls, 1,
            "first parsed output frame must trigger FirstOutput immediately"
        );

        inspector.feed(
            b"data: {\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\ndata: [DONE]\n\n",
            || first_output_calls += 1,
        );
        let outcome = inspector.finish();
        assert_eq!(first_output_calls, 1);
        assert!(outcome.saw_output_frame);
        assert!(outcome.saw_done);
        assert!(!outcome.saw_error);
        let usage = outcome.usage.expect("usage extracted");
        assert_eq!(usage.prompt_tokens, Some(5));
        assert_eq!(usage.completion_tokens, Some(3));
    }

    fn completion_frame(text: &str) -> String {
        format!("data: {{\"choices\":[{{\"index\":0,\"text\":{text:?}}}]}}\n\n")
    }

    #[test]
    fn completion_digest_needs_the_whole_stream_to_have_ended_with_done() {
        let mut whole = RawSseInspector::default();
        whole.feed(
            format!(
                "{}{}data: [DONE]\n\n",
                completion_frame("hel"),
                completion_frame("lo")
            )
            .as_bytes(),
            || {},
        );
        assert!(whole.finish().output_digests.response.is_some());

        let mut truncated = RawSseInspector::default();
        truncated.feed(completion_frame("hel").as_bytes(), || {});
        assert!(
            truncated.finish().output_digests.response.is_none(),
            "a clean EOF without [DONE] is a truncation, not a whole response"
        );
    }

    /// The one shape that digests is: decodable text frames, then `[DONE]` as
    /// the last event. Every other shape is a stream the fold cannot prove
    /// whole, whatever cut or damaged it.
    #[test]
    fn only_a_stream_ending_in_done_digests() {
        let a = completion_frame("a");
        let b = completion_frame("b");
        let done = "data: [DONE]\n\n";
        let cases: [(&str, String, bool); 14] = [
            ("text then done", format!("{a}{b}{done}"), true),
            ("no done", format!("{a}{b}"), false),
            ("done only", done.to_owned(), false),
            ("text after done", format!("{a}{done}{b}"), false),
            ("text then done twice", format!("{a}{done}{done}"), false),
            ("unterminated done", format!("{a}data: [DONE]"), false),
            (
                "undecodable frame",
                format!("{a}data: {{oops\n\n{b}{done}"),
                false,
            ),
            (
                "error event",
                format!("{a}event: error\ndata: x\n\n{done}"),
                false,
            ),
            (
                "bom then text then done",
                format!("\u{feff}{a}{b}{done}"),
                true,
            ),
            (
                "bare data field after done",
                format!("{a}{done}data\n\n"),
                false,
            ),
            (
                "cr-only comment then text then done",
                format!(": note\r\r{a}{done}"),
                true,
            ),
            (
                "cr-only line endings",
                "data: {\"choices\":[{\"index\":0,\"text\":\"x\"}]}\r\rdata: [DONE]\r\r".to_owned(),
                true,
            ),
            (
                "crlf line endings",
                "data: {\"choices\":[{\"index\":0,\"text\":\"x\"}]}\r\n\r\ndata: [DONE]\r\n\r\n"
                    .to_owned(),
                true,
            ),
            (
                "empty data after done",
                format!("{a}{done}data:\n\n"),
                false,
            ),
        ];
        for (name, input, expect_digest) in cases {
            let mut inspector = RawSseInspector::default();
            inspector.feed(input.as_bytes(), || {});
            assert_eq!(
                inspector.finish().output_digests.response.is_some(),
                expect_digest,
                "{name}"
            );
        }
    }

    #[test]
    fn an_initial_bom_is_dropped_before_the_first_event_is_classified() {
        let bom = "\u{feff}";
        let expected = crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_value(
            &serde_json::json!({"choices":[{"index":0,"text":"ab"}]}),
        );

        // Not oversized: the BOM-prefixed first event is folded, so the digest
        // covers "ab", the same value as without the BOM.
        let mut inspector = RawSseInspector::default();
        inspector.feed(
            format!(
                "{bom}{}{}data: [DONE]\n\n",
                completion_frame("a"),
                completion_frame("b")
            )
            .as_bytes(),
            || {},
        );
        assert_eq!(inspector.finish().output_digests, expected);

        // Oversized: the BOM-prefixed first event is skipped as a data event
        // and voids the digest instead of leaving one over the later text.
        let oversized = completion_frame(&"x".repeat(MAX_SSE_LINE_BYTES + 1));
        let mut inspector = RawSseInspector::default();
        inspector.feed(
            format!("{bom}{oversized}{}data: [DONE]\n\n", completion_frame("b")).as_bytes(),
            || {},
        );
        assert!(inspector.finish().output_digests.response.is_none());
    }

    #[test]
    fn data_after_done_voids_the_completion_digest() {
        let mut inspector = RawSseInspector::default();
        inspector.feed(
            format!(
                "{}data: [DONE]\n\n{}",
                completion_frame("a"),
                completion_frame("b")
            )
            .as_bytes(),
            || {},
        );
        assert!(inspector.finish().output_digests.response.is_none());
    }

    #[test]
    fn an_oversized_or_undecodable_event_voids_the_completion_digest() {
        let oversized = completion_frame(&"x".repeat(MAX_SSE_EVENT_BYTES + 1));
        let mut inspector = RawSseInspector::default();
        inspector.feed(
            format!(
                "{}{oversized}{}data: [DONE]\n\n",
                completion_frame("a"),
                completion_frame("b")
            )
            .as_bytes(),
            || {},
        );
        assert!(
            inspector.finish().output_digests.response.is_none(),
            "valid frames around a skipped event must not digest as a whole"
        );

        let mut inspector = RawSseInspector::default();
        inspector.feed(
            format!(
                "{}data: {{not json\n\n{}data: [DONE]\n\n",
                completion_frame("a"),
                completion_frame("b")
            )
            .as_bytes(),
            || {},
        );
        assert!(inspector.finish().output_digests.response.is_none());
    }

    #[test]
    fn sse_inspector_discards_unterminated_final_event_at_eof() {
        for truncated in [
            &b"data: [DONE]"[..],
            &b"data: [DONE]\n"[..],
            &b"data: [DONE]\r\n"[..],
        ] {
            let mut inspector = RawSseInspector::default();
            let mut first_output_calls = 0usize;
            inspector.feed(truncated, || first_output_calls += 1);
            let outcome = inspector.finish();
            assert_eq!(first_output_calls, 0);
            assert!(
                !outcome.saw_done,
                "unterminated {truncated:?} must not mark saw_done"
            );
        }
    }

    #[test]
    fn lifecycle_role_and_usage_frames_do_not_signal_first_output() {
        let mut inspector = RawSseInspector::default();
        inspector.feed(
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\ndata: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\n",
            || panic!("metadata must not signal output"),
        );
        let mut outputs = 0;
        inspector.feed(
            b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n",
            || outputs += 1,
        );
        assert_eq!(outputs, 1);
        assert_eq!(inspector.finish().usage.unwrap().prompt_tokens, Some(5));
    }

    #[test]
    fn sse_inspector_detects_openai_and_event_errors_without_first_output() {
        for payload in [
            &b"data: {\"error\":{\"message\":\"backend exploded\"}}\n\ndata: [DONE]\n\n"[..],
            &b"event: error\ndata: {\"message\":\"boom\"}\n\n"[..],
        ] {
            let mut inspector = RawSseInspector::default();
            let mut first_output_calls = 0usize;
            inspector.feed(payload, || first_output_calls += 1);
            let outcome = inspector.finish();
            assert_eq!(first_output_calls, 0);
            assert!(outcome.saw_error);
            assert!(!outcome.saw_output_frame);
        }

        // A later `event:` line in the same event block overwrites `event: error`.
        let mut inspector = RawSseInspector::default();
        let mut first_output_calls = 0usize;
        inspector.feed(
            b"event: error\nevent: message\ndata: {\"choices\":[{\"text\":\"ok\"}]}\n\n",
            || first_output_calls += 1,
        );
        let outcome = inspector.finish();
        assert_eq!(first_output_calls, 1);
        assert!(!outcome.saw_error);
        assert!(outcome.saw_output_frame);
    }
}
