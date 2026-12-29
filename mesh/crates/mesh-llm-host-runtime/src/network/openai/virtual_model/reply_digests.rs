//! Digests over the reply a virtual-model turn sent its client, and the usage
//! its plugin reported, for the exchange's terminal event.
//!
//! The same rules as a served model's reply: a buffered reply digests the chat
//! completion the plugin answered with, a streamed one the message assembled
//! from the stream, in chat form whichever protocol the client asked for. A
//! reply the host wrote itself (a rejection, a failed turn, an error in place
//! of an answer the request did not allow) has no digest.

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
    /// A `/v1/responses` stream: the events the client received.
    ResponsesStream { events: Vec<Value> },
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
            SentReply::Json { body } => buffered_digests(answer, body),
            SentReply::ResponsesStream { events } => responses_stream_digests(events),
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

/// The bundle of a reply the client received as an error.
fn failed() -> ExchangeOutputDigests {
    ExchangeOutputDigests {
        error_body: true,
        ..Default::default()
    }
}

fn buffered_digests(answer: &Value, body: &Value) -> ExchangeOutputDigests {
    let answered = ExchangeOutputDigests::from_response_value(answer);
    let received = answered.with_client_visible_error(body.to_string().as_bytes());
    if received.error_body && !answered.error_body {
        // The host sent an error in place of this answer.
        return failed();
    }
    received
}

/// The last event carries the whole response the client received.
fn responses_stream_digests(events: &[Value]) -> ExchangeOutputDigests {
    let Some(last) = events.last() else {
        return failed();
    };
    let response = &last["response"];
    let answered = matches!(
        last["type"].as_str(),
        Some("response.completed" | "response.incomplete")
    );
    if !answered || !response["error"].is_null() {
        return failed();
    }
    let mut assembly = StreamedChatAssembly::default();
    let chunk = json!({"choices": [{"index": 0, "delta": chat_delta(&response["output"])}]});
    assembly.ingest_chunk(&chunk.to_string());
    assembly.output_digests()
}

/// Responses output items as the one chat delta that says the same.
fn chat_delta(output: &Value) -> Value {
    let items = |kind: &'static str| {
        output
            .as_array()
            .into_iter()
            .flatten()
            .filter(move |item| item["type"] == kind)
    };
    let text = |kind| {
        let parts = items(kind).flat_map(|item| item["content"].as_array().into_iter().flatten());
        parts
            .filter_map(|part| part["text"].as_str())
            .collect::<String>()
    };
    let calls: Vec<Value> = items("function_call")
        .map(|item| {
            json!({"id": item["call_id"], "type": "function",
                   "function": {"name": item["name"], "arguments": item["arguments"]}})
        })
        .collect();
    let mut delta = json!({});
    if items("message").next().is_some() {
        delta["content"] = json!(text("message"));
    }
    if items("reasoning").next().is_some() {
        delta["reasoning_content"] = json!(text("reasoning"));
    }
    if !calls.is_empty() {
        delta["tool_calls"] = json!(calls);
    }
    delta
}

fn streamed_digests(
    answer: &Value,
    adapter: ResponseAdapter,
    progress: &str,
) -> ExchangeOutputDigests {
    let mut assembly = StreamedChatAssembly::default();
    let mut reasoning = progress.to_string();
    // The chat stream leaves the answer's own reasoning out; the Messages
    // stream sends it.
    if adapter == ResponseAdapter::AnthropicMessagesStream
        && let Some(text) = answer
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

    /// The Messages stream carries the answer's reasoning, the chat one does not.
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

    fn responses_stream(kind: &str, response: Value) -> SentReply {
        SentReply::ResponsesStream {
            events: vec![
                json!({"type": "response.created"}),
                json!({"type": kind, "response": response}),
            ],
        }
    }

    /// The chat form of what the client received, so the same answer has the
    /// same digests whichever protocol streamed it.
    #[test]
    fn a_responses_stream_digests_what_its_last_event_carries() {
        let call = |id: &str, name: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": "{}"}});
        let item = |id: &str, name: &str| {
            json!({"type": "function_call", "id": "fc", "call_id": id, "name": name,
                   "arguments": "{}"})
        };
        let sent = json!({"error": null, "output": [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "because"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "hi"}]},
            item("call_a", "lookup"), item("call_b", "fetch"),
        ]});
        let expected = ExchangeOutputDigests::from_response_value(&json!({
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": "hi", "reasoning_content": "because",
                "tool_calls": [call("call_a", "lookup"), call("call_b", "fetch")],
            }}]
        }));
        assert!(expected.tool_calls.is_some() && expected.reasoning.is_some());
        // The plugin's own answer says something else; the client's copy counts.
        for kind in ["response.completed", "response.incomplete"] {
            let reply = responses_stream(kind, sent.clone());
            assert_eq!(recorded(&answer(), &reply), expected, "{kind}");
        }
    }

    #[test]
    fn a_reply_the_host_failed_has_no_digest_over_the_plugins_answer() {
        let error = json!({"code": "tool_choice_violation"});
        let output = json!([{"type": "message", "content": [{"text": "hi"}]}]);
        for reply in [
            responses_stream("response.failed", json!({"error": error, "output": []})),
            responses_stream("response.failed", json!({"output": output})),
            responses_stream(
                "response.completed",
                json!({"error": error, "output": output}),
            ),
            SentReply::ResponsesStream { events: Vec::new() },
            SentReply::Json {
                body: json!({"status": "failed", "error": error, "output": []}),
            },
        ] {
            assert_eq!(recorded(&answer(), &reply), failed());
        }
        // An error the plugin itself answered with is still what it answered.
        let own = json!({"error": {"message": "no worker"}});
        let relayed = recorded(&own, &SentReply::Json { body: own.clone() });
        assert!(relayed.error_body && relayed.response.is_some());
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
