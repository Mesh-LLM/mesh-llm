//! Digests over the reply a virtual-model turn sent its client, and the usage
//! its plugin reported, for the exchange's terminal event.
//!
//! The same rules as a served model's reply: a buffered reply digests the chat
//! completion the plugin answered with, a streamed one the message assembled
//! from the chat chunks, whichever protocol the client asked for. A reply the
//! host wrote itself (a rejection, a failed turn) has no digest.

use super::stream_adapters;
use crate::network::openai::response::StreamedChatAssembly;
use crate::network::openai::transport::ResponseAdapter;
use crate::plugin::openai_exchange::ExchangeOutputDigests;
use mesh_llm_events::logging::events::TokenUsage;
use serde_json::{Value, json};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Collects the digests of the reply that was sent, and the usage the plugin
/// reported. Only an exchange some plugin is subscribed to has one, so nothing
/// is hashed for any other.
#[derive(Default)]
pub(crate) struct ReplyDigestSink {
    digests: Mutex<ExchangeOutputDigests>,
    usage: Mutex<Option<TokenUsage>>,
}

/// How the plugin's answer went out.
pub(super) enum SentReply {
    /// One JSON body, already in the client's protocol.
    Json { body: Value },
    /// An event stream in `adapter`'s protocol; `progress` is the text a chat
    /// client received as `reasoning_content` before the answer.
    Stream {
        adapter: ResponseAdapter,
        progress: String,
    },
}

impl ReplyDigestSink {
    pub(super) fn record(&self, answer: &Value, reply: &SentReply) {
        let digests = match reply {
            SentReply::Json { body } => ExchangeOutputDigests::from_response_value(answer)
                .with_client_visible_error(body.to_string().as_bytes()),
            SentReply::Stream { adapter, progress } => streamed_digests(answer, *adapter, progress)
                .with_client_visible_error(answer.to_string().as_bytes()),
        };
        *lock(&self.digests) = digests;
    }

    pub(crate) fn digests(&self) -> ExchangeOutputDigests {
        *lock(&self.digests)
    }

    /// Keep the usage of the plugin's answer, taken when the answer arrives: a
    /// failed turn, or one whose client has gone, still used the tokens.
    pub(super) fn record_usage(&self, answer: &Value) {
        *lock(&self.usage) = super::parse_usage(answer);
    }

    pub(crate) fn usage(&self) -> Option<TokenUsage> {
        *lock(&self.usage)
    }
}

fn lock<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    value.lock().unwrap_or_else(PoisonError::into_inner)
}

fn streamed_digests(
    answer: &Value,
    adapter: ResponseAdapter,
    progress: &str,
) -> ExchangeOutputDigests {
    let mut assembly = StreamedChatAssembly::default();
    let mut reasoning = progress.to_string();
    // The chat stream leaves the answer's own reasoning out; the other
    // protocols send it.
    if matches!(
        adapter,
        ResponseAdapter::OpenAiResponsesStream | ResponseAdapter::AnthropicMessagesStream
    ) && let Some(text) = answer
        .pointer("/choices/0/message/reasoning_content")
        .and_then(Value::as_str)
    {
        reasoning.push_str(text);
    }
    if !reasoning.is_empty() {
        let chunk = json!({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning}}]});
        assembly.ingest_chunk(&chunk.to_string());
    }
    // The id and model are not part of the assembled message.
    for chunk in stream_adapters::chat_sse_chunks(answer, "", "") {
        assembly.ingest_chunk(&chunk.to_string());
    }
    assembly.output_digests()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer() -> Value {
        json!({
            "id": "chatcmpl-virtual",
            "model": "worker",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                         "finish_reason": "stop"}],
        })
    }

    fn recorded(answer: &Value, reply: &SentReply) -> ExchangeOutputDigests {
        let sink = ReplyDigestSink::default();
        sink.record(answer, reply);
        sink.digests()
    }

    #[test]
    fn a_buffered_reply_digests_the_plugins_answer() {
        let digests = recorded(&answer(), &SentReply::Json { body: answer() });
        assert_eq!(
            digests,
            ExchangeOutputDigests::from_response_body(answer().to_string().as_bytes())
        );
        assert!(digests.response.is_some());
    }

    #[test]
    fn a_streamed_reply_digests_the_message_a_client_assembles() {
        let stream = |progress: &str| SentReply::Stream {
            adapter: ResponseAdapter::None,
            progress: progress.into(),
        };
        let expect = |message: Value| {
            ExchangeOutputDigests::from_response_value(
                &json!({"choices": [{"index": 0, "message": message}]}),
            )
        };
        assert_eq!(
            recorded(&answer(), &stream("")),
            expect(json!({"role": "assistant", "content": "hi"}))
        );
        // Progress lines reached the client as reasoning, so they count.
        assert_eq!(
            recorded(&answer(), &stream("thinking\n")),
            expect(json!({
                "role": "assistant", "content": "hi", "reasoning_content": "thinking\n"
            }))
        );
    }

    /// Only the Responses and Messages streams carry the answer's reasoning.
    #[test]
    fn streamed_reasoning_counts_where_the_client_received_it() {
        let mut thoughtful = answer();
        thoughtful["choices"][0]["message"]["reasoning_content"] = json!("because");
        let served = ExchangeOutputDigests::from_response_value(&thoughtful);
        let plain = ExchangeOutputDigests::from_response_value(
            &json!({"choices": [{"message": {"role": "assistant", "content": "hi"}}]}),
        );
        assert!(served.reasoning.is_some());
        for (adapter, expected) in [
            (ResponseAdapter::OpenAiResponsesStream, served.reasoning),
            (ResponseAdapter::AnthropicMessagesStream, served.reasoning),
            (ResponseAdapter::None, plain.reasoning),
        ] {
            let reply = SentReply::Stream {
                adapter,
                progress: String::new(),
            };
            assert_eq!(recorded(&thoughtful, &reply).reasoning, expected);
        }
    }

    #[test]
    fn an_error_answer_marks_the_reply_failed_streamed_or_not() {
        let error = json!({"error": {"message": "no worker"}});
        let buffered = SentReply::Json {
            body: error.clone(),
        };
        let streamed = SentReply::Stream {
            adapter: ResponseAdapter::None,
            progress: String::new(),
        };
        assert!(recorded(&error, &buffered).error_body);
        assert!(recorded(&error, &streamed).error_body);
        assert!(!recorded(&answer(), &streamed).error_body);
    }
}
