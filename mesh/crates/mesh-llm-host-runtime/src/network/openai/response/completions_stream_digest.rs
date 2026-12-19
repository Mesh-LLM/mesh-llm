//! Folds a raw `/v1/completions` SSE stream into the response digest its
//! terminal event carries.
//!
//! A chat-completions stream is assembled by `StreamedChatAssembly`; a legacy
//! completions stream carries `choices[0].text` instead of a delta, and a raw
//! passthrough relay never held the whole body. Both hosts of a mesh-routed
//! exchange see the same SSE frames, so both fold the same representation and
//! seal the same digest.

use crate::plugin::openai_exchange::ExchangeOutputDigests;
use serde_json::Value;

/// Most generated text a completions stream may accumulate for its digest. A
/// raw passthrough relay is otherwise constant-memory, so a longer stream gives
/// up its digest rather than hold the text: no digest is published, never a
/// partial one.
const MAX_ASSEMBLED_TEXT_BYTES: usize = 1024 * 1024;

/// Accumulates `choices[0].text` across the frames of one completions stream.
#[derive(Debug, Default, Clone)]
pub(super) struct StreamedCompletionAssembly {
    text: String,
    /// A frame the fold cannot account for (too large to inspect, not JSON) or
    /// text past [`MAX_ASSEMBLED_TEXT_BYTES`] was seen, so the fold would
    /// cover only part of what the client received: no digest is published.
    invalidated: bool,
    /// A frame carried more than one choice or a non-zero choice index, so the
    /// fold of `choices[0]` alone would digest a partial response: no digest is
    /// published, the same rule as `StreamedChatAssembly`.
    multi_choice: bool,
}

impl StreamedCompletionAssembly {
    /// Fold one SSE data frame. A frame that is not a completions chunk (no
    /// `choices[0].text` string), such as a usage frame or an error frame, is
    /// skipped: the digest covers what the client received as generated text.
    pub(super) fn ingest(&mut self, frame: &Value) {
        if self.invalidated {
            return;
        }
        let Some(choices) = frame.get("choices").and_then(Value::as_array) else {
            return;
        };
        if choices.len() > 1
            || choices
                .first()
                .and_then(|choice| choice.get("index"))
                .and_then(Value::as_u64)
                .is_some_and(|index| index != 0)
        {
            self.multi_choice = true;
        }
        let Some(text) = choices
            .first()
            .and_then(|choice| choice.get("text"))
            .and_then(Value::as_str)
        else {
            return;
        };
        if self.text.len().saturating_add(text.len()) > MAX_ASSEMBLED_TEXT_BYTES {
            self.invalidate();
            return;
        }
        self.text.push_str(text);
    }

    /// Give up the digest for this stream: a data event was skipped or
    /// undecodable, or the text outgrew its bound.
    pub(super) fn invalidate(&mut self) {
        self.invalidated = true;
        self.text = String::new();
    }

    /// The response digest over `{"choices":[{"index":0,"text":<joined>}]}`,
    /// or an all-`None` bundle when no text was assembled or the stream was
    /// multi-choice. Never a digest over an empty or partial fold.
    pub(super) fn output_digests(&self) -> ExchangeOutputDigests {
        if self.multi_choice || self.invalidated || self.text.is_empty() {
            return ExchangeOutputDigests::default();
        }
        ExchangeOutputDigests::from_response_value(&serde_json::json!({
            "choices": [{"index": 0, "text": self.text}]
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fold(frames: &[Value]) -> ExchangeOutputDigests {
        let mut assembly = StreamedCompletionAssembly::default();
        for frame in frames {
            assembly.ingest(frame);
        }
        assembly.output_digests()
    }

    #[test]
    fn digest_is_over_the_joined_text_independent_of_chunking() {
        let split = fold(&[
            serde_json::json!({"choices":[{"index":0,"text":"hel"}]}),
            serde_json::json!({"choices":[{"index":0,"text":"lo","finish_reason":"stop"}]}),
            serde_json::json!({"usage":{"total_tokens":3}}),
        ]);
        let whole = fold(&[serde_json::json!({"choices":[{"index":0,"text":"hello"}]})]);
        let expected = ExchangeOutputDigests::from_response_value(&serde_json::json!({
            "choices": [{"index": 0, "text": "hello"}]
        }));

        assert!(split.response.is_some());
        assert_eq!(split, whole);
        assert_eq!(split, expected);
        assert!(split.tool_calls.is_none() && split.reasoning.is_none());
    }

    #[test]
    fn empty_text_only_streams_carry_no_digest() {
        assert_eq!(
            fold(&[
                serde_json::json!({"choices":[{"index":0,"text":""}]}),
                serde_json::json!({"choices":[{"index":0,"text":"","finish_reason":"stop"}]}),
            ]),
            ExchangeOutputDigests::default()
        );
    }

    #[test]
    fn an_invalidated_or_oversized_fold_carries_no_digest() {
        let mut assembly = StreamedCompletionAssembly::default();
        assembly.ingest(&serde_json::json!({"choices":[{"index":0,"text":"a"}]}));
        assembly.invalidate();
        assembly.ingest(&serde_json::json!({"choices":[{"index":0,"text":"b"}]}));
        assert_eq!(assembly.output_digests(), ExchangeOutputDigests::default());

        // Many individually small frames past the aggregate bound.
        let mut assembly = StreamedCompletionAssembly::default();
        let piece = "x".repeat(64 * 1024);
        for _ in 0..(MAX_ASSEMBLED_TEXT_BYTES / piece.len() + 2) {
            assembly.ingest(&serde_json::json!({"choices":[{"index":0,"text":piece}]}));
        }
        assert_eq!(assembly.output_digests(), ExchangeOutputDigests::default());
    }

    #[test]
    fn different_text_gives_a_different_digest() {
        let a = fold(&[serde_json::json!({"choices":[{"index":0,"text":"hello"}]})]);
        let b = fold(&[serde_json::json!({"choices":[{"index":0,"text":"hellO"}]})]);
        assert_ne!(a.response, b.response);
    }

    #[test]
    fn no_text_and_multi_choice_streams_carry_no_digest() {
        assert_eq!(fold(&[]), ExchangeOutputDigests::default());
        assert_eq!(
            fold(&[serde_json::json!({"usage":{"total_tokens":3}})]),
            ExchangeOutputDigests::default()
        );
        assert_eq!(
            fold(&[serde_json::json!({"choices":[
                {"index":0,"text":"a"},{"index":1,"text":"b"}
            ]})]),
            ExchangeOutputDigests::default()
        );
        assert_eq!(
            fold(&[serde_json::json!({"choices":[{"index":1,"text":"b"}]})]),
            ExchangeOutputDigests::default()
        );
    }
}
