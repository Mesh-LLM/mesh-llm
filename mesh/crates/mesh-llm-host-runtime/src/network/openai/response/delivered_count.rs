//! How many completion tokens a relayed chat stream has delivered.

use serde_json::Value;

/// How much output the caller received, in completion tokens as far as the
/// stream shows them. A backend states counts in usage-only frames, or on the
/// content chunks themselves when asked to (see
/// [`super::stream_resume::with_counts_requested`]). Content after the last
/// stated count adds one token per frame, which is a lower bound: a frame can
/// carry several tokens.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct DeliveredCount {
    content_frames: u64,
    watermark_tokens: Option<u64>,
    frames_since_watermark: u64,
    chunk_counts: ChunkCounts,
}

/// What the counts on the content chunks so far show about the backend.
#[derive(Debug, Default, Clone, Copy)]
enum ChunkCounts {
    #[default]
    None,
    /// The same count on every chunk: a running count or a placeholder.
    Constant(u64),
    /// Every chunk had a count, and they rose without going back.
    Running(u64),
    /// A chunk without a count, a zero, or a count that went back.
    Unreliable,
}

impl ChunkCounts {
    fn after(self, tokens: Option<u64>) -> Self {
        let Some(tokens) = tokens.filter(|tokens| *tokens > 0) else {
            return Self::Unreliable;
        };
        match self {
            Self::None => Self::Constant(tokens),
            Self::Constant(last) if tokens == last => self,
            Self::Constant(last) | Self::Running(last) if tokens >= last => Self::Running(tokens),
            _ => Self::Unreliable,
        }
    }
}

impl DeliveredCount {
    pub(super) fn observe(&mut self, chunk: &Value) {
        let stated = chunk
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64);
        let has_content = has_content(chunk);
        if has_content {
            self.content_frames += 1;
            self.frames_since_watermark += 1;
            self.chunk_counts = self.chunk_counts.after(stated);
        }
        let Some(tokens) = stated else {
            return;
        };
        let usage_only = chunk
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty);
        // Some backends put a placeholder on content chunks until the end, so
        // a count below one token per frame covers the text only if it runs:
        // Skippy splits a token over chunks when its text may begin a stop
        // sequence.
        let covers_chunk = match self.chunk_counts {
            ChunkCounts::Running(_) => true,
            ChunkCounts::Constant(_) => tokens >= self.content_frames,
            ChunkCounts::None | ChunkCounts::Unreliable => false,
        };
        if usage_only || (has_content && covers_chunk) {
            self.watermark_tokens = Some(tokens);
            self.frames_since_watermark = 0;
        }
    }

    pub(super) fn tokens(&self) -> u64 {
        match self.watermark_tokens {
            Some(tokens) => tokens + self.frames_since_watermark,
            None => self.content_frames,
        }
    }

    /// The count the backend stated for all delivered content, with no
    /// content frame after it. Skippy's count can include tokens whose text was
    /// not sent yet, but never leaves out a delivered one, so it can stand
    /// against an output cap. Frame counting cannot. A backend whose count runs
    /// but is too low is not detected.
    pub(super) fn covering_tokens(&self) -> Option<u64> {
        self.watermark_tokens
            .filter(|_| self.frames_since_watermark == 0)
    }
}

/// Whether `chunk` carries answer text.
pub(super) fn has_content(chunk: &Value) -> bool {
    chunk
        .pointer("/choices/0/delta/content")
        .and_then(Value::as_str)
        .is_some_and(|content| !content.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(content: &str) -> Value {
        json!({"id":"c","choices":[{"index":0,"delta":{"content":content},"finish_reason":null}]})
    }

    fn counted_chunk(content: &str, tokens: u64) -> Value {
        let mut chunk = chunk(content);
        chunk["usage"] = json!({"completion_tokens": tokens});
        chunk
    }

    #[test]
    fn delivered_tokens_count_from_the_last_usage_watermark() {
        let mut delivered = DeliveredCount::default();
        delivered.observe(&chunk("1"));
        delivered.observe(&chunk("2"));
        assert_eq!(delivered.tokens(), 2);
        // A frame carried several tokens: the watermark knows.
        delivered.observe(&json!({"choices":[],"usage":{"completion_tokens":5}}));
        assert_eq!(delivered.tokens(), 5);
        delivered.observe(&chunk("3"));
        assert_eq!(delivered.tokens(), 6);
        assert_eq!(delivered.content_frames, 3);
    }

    #[test]
    fn only_a_watermark_after_all_content_covers_it() {
        // No watermark yet: every frame count is a lower bound.
        let mut delivered = DeliveredCount::default();
        delivered.observe(&chunk("one"));
        assert_eq!(delivered.covering_tokens(), None);
        // The watermark covers the content before it — until more comes.
        delivered.observe(&json!({"choices": [], "usage": {"completion_tokens": 3}}));
        assert_eq!(delivered.covering_tokens(), Some(3));
        delivered.observe(&chunk("two"));
        assert_eq!(delivered.covering_tokens(), None);
        // A new watermark after everything covers it again.
        delivered.observe(&json!({"choices": [], "usage": {"completion_tokens": 4}}));
        assert_eq!(delivered.covering_tokens(), Some(4));
    }

    #[test]
    fn a_count_on_a_content_chunk_covers_that_chunk() {
        let mut delivered = DeliveredCount::default();
        delivered.observe(&counted_chunk("one two", 2));
        assert_eq!(delivered.covering_tokens(), Some(2));
        delivered.observe(&counted_chunk(" three", 5));
        assert_eq!(delivered.covering_tokens(), Some(5));
        delivered.observe(&chunk(" four"));
        assert_eq!(delivered.covering_tokens(), None);
        assert_eq!(delivered.tokens(), 6);
    }

    /// Feeds one content chunk per count and returns what covers the last one.
    fn covering_after(counts: &[u64]) -> Option<u64> {
        let mut delivered = DeliveredCount::default();
        for tokens in counts {
            delivered.observe(&counted_chunk("x", *tokens));
        }
        let covering = delivered.covering_tokens();
        assert!(covering.is_none_or(|tokens| tokens == delivered.tokens()));
        covering
    }

    /// Skippy holds text back while it may begin a stop sequence, so one token
    /// can reach the caller in two chunks with the same count. These are the
    /// counts of a real answer with a four-byte stop sequence.
    #[test]
    fn a_running_count_covers_a_token_split_over_chunks() {
        let counts = [1, 2, 2, 4, 4, 5, 7, 8, 8, 10];
        for (seen, tokens) in (1..).zip(counts) {
            assert_eq!(
                covering_after(&counts[..seen]),
                Some(tokens),
                "{seen} chunks"
            );
        }
    }

    #[test]
    fn a_count_that_does_not_run_covers_only_one_token_per_chunk() {
        // The same number on every chunk, whatever it is.
        assert_eq!(covering_after(&[3, 3, 3]), Some(3));
        assert_eq!(covering_after(&[3, 3, 3, 3]), None);
        assert_eq!(covering_after(&[1, 1]), None);
        // A zero cannot stand for text, nor can a count that goes back.
        assert_eq!(covering_after(&[0, 0, 1, 2]), None);
        assert_eq!(covering_after(&[1, 2, 1, 2]), None);
        // A chunk without a count: the backend does not count every chunk.
        let mut delivered = DeliveredCount::default();
        delivered.observe(&counted_chunk("one", 1));
        delivered.observe(&counted_chunk(" two", 2));
        delivered.observe(&chunk(" three"));
        delivered.observe(&counted_chunk(" four", 3));
        assert_eq!(delivered.covering_tokens(), None);
    }

    /// The last count here is not below one token per chunk, so only the chunk
    /// before it shows that the backend does not keep a running count.
    #[test]
    fn a_count_after_an_unreliable_one_covers_nothing() {
        let went_back = [Some(40), Some(2)];
        let first_missing = [None, Some(2)];
        let first_zero = [Some(0), Some(2)];
        let mut streams = [went_back, first_missing, first_zero].map(|counts| {
            let mut delivered = DeliveredCount::default();
            for tokens in counts {
                delivered.observe(&tokens.map_or_else(|| chunk("x"), |n| counted_chunk("x", n)));
            }
            delivered
        });
        assert_eq!(
            streams.map(|delivered| delivered.covering_tokens()),
            [None; 3]
        );
        // A usage-only frame does not depend on the counts on the chunks.
        for delivered in &mut streams {
            delivered.observe(&json!({"choices": [], "usage": {"completion_tokens": 41}}));
        }
        assert_eq!(
            streams.map(|delivered| delivered.covering_tokens()),
            [Some(41); 3]
        );
    }

    #[test]
    fn a_count_below_one_token_per_frame_covers_nothing() {
        let mut delivered = DeliveredCount::default();
        delivered.observe(&counted_chunk("one", 0));
        assert_eq!(delivered.covering_tokens(), None);
        delivered.observe(&counted_chunk(" two", 1));
        assert_eq!(delivered.covering_tokens(), None);
        assert_eq!(delivered.tokens(), 2);
    }
}
