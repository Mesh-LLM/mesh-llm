//! Dual-answer parallel generation and order-reversed System One arbitration
//! (`model: "mesh"`).
//!
//! When the caller explicitly requests `model: "mesh"` (without an installed
//! virtual-model plugin override) on a chat-shaped non-tool text prompt and
//! pre-routing identifies a relevant domain specialist, Mesh runs both the
//! generalist model and the specialist model concurrently, then asks the System
//! One `/v1/decisions` endpoint twice — with the candidate answers in `(A, B)`
//! and reversed `(B, A)` order — which response is more accurate.
//!
//! To eliminate position bias, the specialist response wins ONLY when both
//! passes consistently select it (`B` on pass 1 and `A` on pass 2); any
//! generalist win, tie, transport/parse error, or inconsistent verdict keeps
//! the generalist response.

use super::specialist_routing::{
    ChoiceOptionWire, MAX_ANSWER_CHARS_FOR_JUDGE, extract_decision_prompt, find_decision_endpoint,
    query_decision_choice, read_probed_http_body, truncate_utf8_head,
};
use crate::inference::election;
use crate::logging::OpenAiRouteObserver;
use crate::mesh::{self, ServedModelDescriptor};
use crate::network::affinity::AffinityRouter;
use crate::network::openai::client_stream::{CapturedResponseStream, ClientStream};
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::openai::request_parse::BufferedHttpRequest;
use crate::network::openai::response::{
    parse_token_usage_from_json_body, probe_http_response_local,
};
use crate::network::openai::transport::{
    self as proxy, RouteDispatchOutcome, send_json_with_status_and_headers_observed,
};
use crate::network::openai::virtual_model;
use anyhow::Result;
use mesh_llm_events::logging::events::TokenUsage;
use mesh_llm_events::logging::identifiers::RequestId;
use serde_json::{Value, json};

const CHAT_PATH: &str = "/v1/chat/completions";
const CAPTURE_CAPACITY_BYTES: usize = 256 * 1024;

const JUDGE_INSTRUCTIONS: &str = "\
Two models answered the user's request above: Response A and Response B.\n\
Choose whichever response is more accurate, precise, and faithful to established facts, \
clinical calculations, or legal authorities.\n\
Prefer exact arithmetic, accurate case holdings/citations, and sound reasoning over verbosity \
or confident-sounding fabricated citations.";

/// Captured HTTP response from a buffered sub-request.
pub(crate) struct CapturedCompletion {
    pub(crate) status_code: u16,
    pub(crate) body: Value,
    pub(crate) assistant_text: Option<String>,
    pub(crate) usage: Option<TokenUsage>,
}

/// Which candidate answer won the order-reversed System One comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DualJudgeWinner {
    General,
    Specialist,
}

/// Read a complete HTTP response written into a [`CapturedResponseStream`].
pub(crate) async fn read_captured_completion(
    mut reader: CapturedResponseStream,
) -> Result<CapturedCompletion> {
    let probe = probe_http_response_local(&mut reader).await?;
    let (status_code, body_bytes) = read_probed_http_body(&mut reader, probe).await?;
    let usage = parse_token_usage_from_json_body(&body_bytes);
    let body: Value = serde_json::from_slice(&body_bytes)
        .unwrap_or_else(|_| json!({"error": {"message": String::from_utf8_lossy(&body_bytes)}}));
    let assistant_text = (200..300)
        .contains(&status_code)
        .then(|| extract_completion_assistant_text(&body))
        .flatten();
    Ok(CapturedCompletion {
        status_code,
        body,
        assistant_text,
        usage,
    })
}

fn extract_completion_assistant_text(body: &Value) -> Option<String> {
    let content = body.pointer("/choices/0/message/content")?;
    let text = match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => return None,
    };
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Build an isolated non-streaming chat-completions sub-request for `model`
/// preserving headers (`x-mesh-exclude`, `x-mesh-target`, `x-mesh-trust`, etc.)
/// and identity state from `parent`.
pub(crate) fn build_buffered_candidate_subrequest(
    parent: &BufferedHttpRequest,
    model: &str,
    sub_index: u32,
) -> Option<BufferedHttpRequest> {
    let mut json = parent.body_json.clone()?;
    let obj = json.as_object_mut()?;
    obj.insert("model".into(), Value::String(model.to_string()));
    obj.insert("stream".into(), Value::Bool(false));
    obj.remove("stream_options");
    obj.insert("skippy_hooks".into(), Value::Bool(true));
    obj.insert("mesh_hooks".into(), Value::Bool(true));
    let body = serde_json::to_vec(&json).ok()?;

    let forwarded_raw = crate::network::openai::forwarded_request::finalize_forwarded_request(
        &parent.raw,
        false,
        Some(CHAT_PATH),
        Some(&body),
        &[],
    )
    .ok()?;

    let mut sub = parent.forwarded_as(forwarded_raw);
    sub.path = CHAT_PATH.to_string();
    sub.client_path = CHAT_PATH.to_string();
    sub.request_id = RequestId::new();
    sub.parent_exchange_id = Some(parent.exchange_id());
    sub.automatic_repick = parent.automatic_repick.saturating_add(100 + sub_index);
    sub.automatic_route = true;
    sub.stream = Some(false);
    sub.response_adapter = ResponseAdapter::OpenAiChatCompletionsJson;
    sub.responses_turn = None;
    sub.model_name = Some(model.to_string());
    sub.body_len_bytes = body.len();
    sub.body_bytes = Some(body);
    sub.body_json = Some(json);
    sub.body_json_attempted = true;
    Some(sub)
}

/// Compare the generalist and specialist answers using two `/v1/decisions`
/// calls with `(A = general, B = specialist)` and `(A = specialist, B = general)`.
///
/// Returns [`DualJudgeWinner::Specialist`] ONLY when Pass 1 chooses `B` AND
/// Pass 2 chooses `A`. Any generalist win, tie, inconsistent position-biased
/// verdict (`A`+`A` or `B`+`B`), or transport/parse failure returns
/// [`DualJudgeWinner::General`].
#[allow(clippy::too_many_arguments)]
pub(crate) async fn arbitrate_dual_answers(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    descriptors: &[ServedModelDescriptor],
    request: &BufferedHttpRequest,
    general_model: &str,
    general_answer: &str,
    specialist_model: &str,
    specialist_answer: &str,
) -> DualJudgeWinner {
    let Some(body) = request.body_json.as_ref() else {
        return DualJudgeWinner::General;
    };
    let Some(prompt_input) = extract_decision_prompt(body) else {
        return DualJudgeWinner::General;
    };
    let Some(endpoint) = find_decision_endpoint(node, targets, descriptors, request).await else {
        return DualJudgeWinner::General;
    };

    let gen_trimmed = truncate_utf8_head(general_answer, MAX_ANSWER_CHARS_FOR_JUDGE);
    let spec_trimmed = truncate_utf8_head(specialist_answer, MAX_ANSWER_CHARS_FOR_JUDGE);
    if gen_trimmed == spec_trimmed {
        return DualJudgeWinner::General;
    }

    let forward_input = format!(
        "{prompt_input}\n\n--- Response A ---\n{gen_trimmed}\n\n--- Response B ---\n{spec_trimmed}"
    );
    let reverse_input = format!(
        "{prompt_input}\n\n--- Response A ---\n{spec_trimmed}\n\n--- Response B ---\n{gen_trimmed}"
    );

    let forward_choices = vec![
        ChoiceOptionWire {
            value: "A".to_string(),
            description: Some("Response A is more accurate and faithful".to_string()),
        },
        ChoiceOptionWire {
            value: "B".to_string(),
            description: Some("Response B is more accurate and faithful".to_string()),
        },
    ];
    let reverse_choices = vec![
        ChoiceOptionWire {
            value: "A".to_string(),
            description: Some("Response A is more accurate and faithful".to_string()),
        },
        ChoiceOptionWire {
            value: "B".to_string(),
            description: Some("Response B is more accurate and faithful".to_string()),
        },
    ];

    let (pass1, pass2) = tokio::join!(
        query_decision_choice(
            node,
            &endpoint,
            &forward_input,
            "winner",
            JUDGE_INSTRUCTIONS,
            forward_choices,
        ),
        query_decision_choice(
            node,
            &endpoint,
            &reverse_input,
            "winner",
            JUDGE_INSTRUCTIONS,
            reverse_choices,
        ),
    );

    match (pass1, pass2) {
        (Ok(v1), Ok(v2)) if v1.choice == "B" && v2.choice == "A" => {
            tracing::info!(
                decision_model = %endpoint.model,
                specialist = %specialist_model,
                general = %general_model,
                "mesh dual-answer judge: consistent verdict for specialist (B then A)"
            );
            DualJudgeWinner::Specialist
        }
        (Ok(v1), Ok(v2)) => {
            tracing::info!(
                decision_model = %endpoint.model,
                specialist = %specialist_model,
                general = %general_model,
                pass1 = %v1.choice,
                pass2 = %v2.choice,
                "mesh dual-answer judge: keeping generalist (general win or inconsistent order verdict)"
            );
            DualJudgeWinner::General
        }
        (Err(e1), _) => {
            tracing::debug!("mesh dual-answer judge pass 1 failed, keeping generalist: {e1}");
            DualJudgeWinner::General
        }
        (_, Err(e2)) => {
            tracing::debug!("mesh dual-answer judge pass 2 failed, keeping generalist: {e2}");
            DualJudgeWinner::General
        }
    }
}

/// Combine token usage from both candidate generations so accounting reflects
/// the real compute spent on the dual-answer turn.
pub(crate) fn combine_usage(
    primary: Option<TokenUsage>,
    secondary: Option<TokenUsage>,
) -> Option<TokenUsage> {
    match (primary, secondary) {
        (Some(a), Some(b)) => Some(TokenUsage {
            prompt_tokens: match (a.prompt_tokens, b.prompt_tokens) {
                (Some(x), Some(y)) => Some(x.saturating_add(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
            completion_tokens: match (a.completion_tokens, b.completion_tokens) {
                (Some(x), Some(y)) => Some(x.saturating_add(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
            total_tokens: match (a.total_tokens, b.total_tokens) {
                (Some(x), Some(y)) => Some(x.saturating_add(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
            cached_prompt_tokens: match (a.cached_prompt_tokens, b.cached_prompt_tokens) {
                (Some(x), Some(y)) => Some(x.saturating_add(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
        }),
        (Some(only), None) | (None, Some(only)) => Some(only),
        (None, None) => None,
    }
}

/// Write the winning buffered completion to the caller's stream in whichever
/// wire protocol (`chat.completions`, `responses`, `messages`, JSON or SSE)
/// `request` asked for.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn deliver_dual_answer_completion(
    tcp_stream: ClientStream,
    request: &BufferedHttpRequest,
    mut winning: CapturedCompletion,
    combined_usage: Option<TokenUsage>,
    selected_model: &str,
    general_model: &str,
    specialist_model: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteDispatchOutcome {
    if let Some(usage) = combined_usage
        && let Some(obj) = winning.body.as_object_mut()
    {
        obj.insert(
            "usage".into(),
            json!({
                "prompt_tokens": usage.prompt_tokens.unwrap_or(0),
                "completion_tokens": usage.completion_tokens.unwrap_or(0),
                "total_tokens": usage.total_tokens.unwrap_or(0),
            }),
        );
    }

    let extra_headers = vec![
        ("x-mesh-selected-model", selected_model.to_string()),
        (
            "x-mesh-dual-candidates",
            format!("{general_model},{specialist_model}"),
        ),
    ];

    let status = winning.status_code;
    let streamed = request.is_streaming_request() && (200..300).contains(&status);
    let output_digests =
        crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_value(&winning.body);

    let write_res: std::io::Result<()> = if streamed {
        route_observer.stream_started(Some(selected_model));
        let res = match request.response_adapter {
            ResponseAdapter::OpenAiResponsesStream => virtual_model::send_buffered_responses_sse(
                tcp_stream,
                &winning.body,
                &extra_headers,
                request.responses_turn.as_deref(),
            )
            .await
            .map(|_| ()),
            ResponseAdapter::AnthropicMessagesStream => {
                virtual_model::send_buffered_anthropic_messages_sse(
                    tcp_stream,
                    &winning.body,
                    &extra_headers,
                )
                .await
            }
            _ => {
                virtual_model::send_buffered_chat_sse(tcp_stream, &winning.body, &extra_headers)
                    .await
            }
        };
        match &res {
            Ok(()) => route_observer.stream_completed(combined_usage),
            Err(_) => route_observer.stream_error("dual_answer_stream_write_failed"),
        }
        res
    } else {
        match virtual_model::translate_buffered_json_body(
            &winning.body,
            request.response_adapter,
            status,
            request.responses_turn.as_deref(),
        ) {
            Ok(body) => {
                send_json_with_status_and_headers_observed(
                    tcp_stream,
                    status,
                    &body,
                    &extra_headers,
                    route_observer,
                )
                .await
            }
            Err(error) => {
                let err_status = error.status().as_u16();
                let err_body =
                    serde_json::to_value(error.body()).expect("InferenceError serializes");
                let written = send_json_with_status_and_headers_observed(
                    tcp_stream,
                    err_status,
                    &err_body,
                    &extra_headers,
                    route_observer,
                )
                .await;
                return if written.is_ok() {
                    RouteDispatchOutcome::FailedWithStatus {
                        status_code: err_status,
                        reason: "responses_terminal_transform_failed",
                    }
                } else {
                    RouteDispatchOutcome::Dropped("dual_answer_response_write_failed")
                };
            }
        }
    };

    if write_res.is_err() {
        return RouteDispatchOutcome::Dropped("dual_answer_response_write_failed");
    }

    let client_status = if streamed { 200 } else { status };
    if !(200..300).contains(&client_status) {
        RouteDispatchOutcome::FailedWithStatus {
            status_code: client_status,
            reason: "dual_answer_upstream_failed",
        }
    } else if let Some(usage) = combined_usage {
        RouteDispatchOutcome::RespondedWithUsage {
            status_code: client_status,
            usage,
            output_digests,
        }
    } else if output_digests.has_any() {
        RouteDispatchOutcome::RespondedWithDigests {
            status_code: client_status,
            output_digests,
        }
    } else {
        RouteDispatchOutcome::Responded(client_status)
    }
}

/// Allocate a bounded capture stream pair for one parallel candidate branch.
pub(crate) fn candidate_capture_pair() -> (ClientStream, CapturedResponseStream) {
    ClientStream::capture_pair(CAPTURE_CAPACITY_BYTES)
}

/// Passive/client proxy (`transport.rs`) helper: run both `general_model` and
/// `specialist_model` across remote mesh peers, judge with order-reversed
/// `/v1/decisions`, and write the winning response.
#[allow(clippy::too_many_arguments, clippy::result_large_err)]
pub(crate) async fn execute_passive_dual_mesh_request(
    node: &mesh::Node,
    tcp_stream: ClientStream,
    request: &BufferedHttpRequest,
    descriptors: &[ServedModelDescriptor],
    general_model: &str,
    specialist_model: &str,
    track_demand: bool,
    affinity: &AffinityRouter,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::result::Result<(String, RouteDispatchOutcome), ClientStream> {
    let Some(mut gen_sub) = build_buffered_candidate_subrequest(request, general_model, 0) else {
        return Err(tcp_stream);
    };
    let Some(mut spec_sub) = build_buffered_candidate_subrequest(request, specialist_model, 1)
    else {
        return Err(tcp_stream);
    };

    let (gen_writer, gen_reader) = candidate_capture_pair();
    let (spec_writer, spec_reader) = candidate_capture_pair();

    let ((gen_ok, gen_cap), (spec_ok, spec_cap)) = tokio::join!(
        Box::pin(async {
            let ok = Box::pin(proxy::run_subrequest_on_mesh(
                node,
                gen_writer,
                &mut gen_sub,
                track_demand,
                affinity,
            ))
            .await;
            let cap = read_captured_completion(gen_reader).await;
            (ok, cap)
        }),
        Box::pin(async {
            let ok = Box::pin(proxy::run_subrequest_on_mesh(
                node,
                spec_writer,
                &mut spec_sub,
                track_demand,
                affinity,
            ))
            .await;
            let cap = read_captured_completion(spec_reader).await;
            (ok, cap)
        })
    );

    let Some((winning_model, winning_cap, combined_usage)) = select_winning_completion(
        node,
        None,
        descriptors,
        request,
        general_model,
        gen_ok.then_some(gen_cap).and_then(Result::ok),
        specialist_model,
        spec_ok.then_some(spec_cap).and_then(Result::ok),
    )
    .await
    else {
        return Err(tcp_stream);
    };

    route_observer.route_selected(Some(&winning_model));
    let outcome = deliver_dual_answer_completion(
        tcp_stream,
        request,
        winning_cap,
        combined_usage,
        &winning_model,
        general_model,
        specialist_model,
        route_observer,
    )
    .await;
    Ok((winning_model, outcome))
}

/// Given the captured responses from both candidate branches, pick the winner
/// (falling back gracefully if either branch failed, or running order-reversed
/// `/v1/decisions` arbitration when both produced 2xx assistant answers).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn select_winning_completion(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    descriptors: &[ServedModelDescriptor],
    request: &BufferedHttpRequest,
    general_model: &str,
    general_cap: Option<CapturedCompletion>,
    specialist_model: &str,
    specialist_cap: Option<CapturedCompletion>,
) -> Option<(String, CapturedCompletion, Option<TokenUsage>)> {
    let combined = combine_usage(
        general_cap.as_ref().and_then(|c| c.usage),
        specialist_cap.as_ref().and_then(|c| c.usage),
    );

    match (general_cap, specialist_cap) {
        (Some(gen_c), Some(spec_c)) => {
            let gen_good =
                (200..300).contains(&gen_c.status_code) && gen_c.assistant_text.is_some();
            let spec_good =
                (200..300).contains(&spec_c.status_code) && spec_c.assistant_text.is_some();
            match (gen_good, spec_good) {
                (true, true) => {
                    let winner = arbitrate_dual_answers(
                        node,
                        targets,
                        descriptors,
                        request,
                        general_model,
                        gen_c.assistant_text.as_deref().unwrap_or_default(),
                        specialist_model,
                        spec_c.assistant_text.as_deref().unwrap_or_default(),
                    )
                    .await;
                    match winner {
                        DualJudgeWinner::Specialist => {
                            Some((specialist_model.to_string(), spec_c, combined))
                        }
                        DualJudgeWinner::General => {
                            Some((general_model.to_string(), gen_c, combined))
                        }
                    }
                }
                (true, false) => Some((general_model.to_string(), gen_c, combined)),
                (false, true) => Some((specialist_model.to_string(), spec_c, combined)),
                (false, false) => Some((general_model.to_string(), gen_c, combined)),
            }
        }
        (Some(gen_c), None) => Some((general_model.to_string(), gen_c, combined)),
        (None, Some(spec_c)) => Some((specialist_model.to_string(), spec_c, combined)),
        (None, None) => None,
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn combine_usage_sums_token_counts_across_both_candidates() {
        let a = Some(TokenUsage {
            prompt_tokens: Some(30),
            completion_tokens: Some(15),
            total_tokens: Some(45),
            cached_prompt_tokens: Some(5),
        });
        let b = Some(TokenUsage {
            prompt_tokens: Some(28),
            completion_tokens: Some(22),
            total_tokens: Some(50),
            cached_prompt_tokens: None,
        });
        let combined = combine_usage(a, b).expect("combined usage");
        assert_eq!(combined.prompt_tokens, Some(58));
        assert_eq!(combined.completion_tokens, Some(37));
        assert_eq!(combined.total_tokens, Some(95));
        assert_eq!(combined.cached_prompt_tokens, Some(5));
    }
}
