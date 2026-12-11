//! Arbiter decision resolution and reducer escalation.

use crate::MOA_ERR_NO_USABLE_ANSWER;
use crate::arbiter;
use crate::config::GatewayConfig;
use crate::context;
use crate::normalize;
use crate::reducer::{self, hedged_reducer_call, reducer_candidates};
use crate::response::{
    chat_response, chat_response_with_finish_reason, error_response, fallback_worker_response,
    tool_call_response, tool_proposal_response,
};
use crate::tool_guard::enforce_tool_call_contract;
use crate::turn::{DecisionResolution, ResolvedDecision};
use crate::worker::WorkerRole;

// ─── Decision resolution ─────────────────────────────────────────────

pub(crate) async fn resolve_decision(
    config: &GatewayConfig,
    request: DecisionResolution<'_>,
) -> ResolvedDecision {
    let DecisionResolution {
        session,
        decision,
        outputs,
        has_tools,
        selected_tool_names,
        forced_tool,
        allowed_tools,
    } = request;

    match decision {
        arbiter::Decision::Answer(text) => {
            let response_body = if let Some(tool) = forced_tool.filter(|_| has_tools) {
                tool_call_response(&tool.name, &tool.fallback_arguments)
            } else {
                chat_response(&text)
            };
            ResolvedDecision {
                response_body,
                reducer_used: false,
                reducer_attempts: 0,
                synthesized: false,
            }
        }
        arbiter::Decision::ToolCall { name, arguments } => {
            let response_body = if has_tools {
                tool_call_response(&name, &arguments)
            } else {
                error_response(
                    "MoA selected a tool call, but tools are disabled for this turn",
                    MOA_ERR_NO_USABLE_ANSWER,
                )
            };
            ResolvedDecision {
                response_body,
                reducer_used: false,
                reducer_attempts: 0,
                synthesized: false,
            }
        }
        arbiter::Decision::NeedsReducer { reason } => {
            tracing::info!("moa: reducer — {reason}");
            let candidates = reducer_candidates(config);
            let (messages, tools) = context::pack_for_reducer_selected(
                session,
                outputs,
                &reason,
                has_tools,
                selected_tool_names,
            );

            // Hedged ladder over the ordered candidates (see hedged_reducer_call).
            let hedge_result = hedged_reducer_call(
                &config.backends,
                candidates,
                messages,
                tools,
                config.reducer_timeout,
                config.hedge_delay,
                config.enable_thinking,
            )
            .await;

            let (attempts, chosen): (u32, Option<normalize::WorkerOutput>) = match hedge_result {
                Ok(reducer::HedgedReducerOk {
                    winner,
                    text,
                    truncated,
                    attempts: spawned,
                }) => {
                    let mut reduced =
                        normalize::normalize_worker_output(&text, &winner, WorkerRole::Reducer, 0);
                    reduced.truncated = truncated;
                    enforce_tool_call_contract(
                        &mut reduced,
                        allowed_tools,
                        session.tools(),
                        &winner,
                    );
                    (spawned, Some(reduced))
                }
                Err(reducer::HedgedReducerErr {
                    err: _,
                    attempts: spawned,
                }) => (spawned, None),
            };

            match chosen {
                Some(reduced) => match reduced.kind {
                    normalize::OutputKind::ToolProposal => ResolvedDecision {
                        // Emit `tool_calls` whenever `tool_name` is present so
                        // agent harnesses stay in their tool loop.
                        response_body: tool_proposal_response(&reduced, has_tools),
                        reducer_used: true,
                        reducer_attempts: attempts,
                        synthesized: false,
                    },
                    normalize::OutputKind::Uncertainty => {
                        let response_body = if let Some(tool) = forced_tool.filter(|_| has_tools) {
                            tool_call_response(&tool.name, &tool.fallback_arguments)
                        } else {
                            fallback_worker_response(outputs)
                        };
                        ResolvedDecision {
                            response_body,
                            reducer_used: true,
                            reducer_attempts: attempts,
                            synthesized: false,
                        }
                    }
                    _ => {
                        if let Some(tool) = forced_tool.filter(|_| has_tools) {
                            ResolvedDecision {
                                response_body: tool_call_response(
                                    &tool.name,
                                    &tool.fallback_arguments,
                                ),
                                reducer_used: true,
                                reducer_attempts: attempts,
                                synthesized: false,
                            }
                        } else {
                            let finish_reason = if reduced.truncated { "length" } else { "stop" };
                            ResolvedDecision {
                                response_body: chat_response_with_finish_reason(
                                    &reduced.payload,
                                    finish_reason,
                                ),
                                reducer_used: true,
                                reducer_attempts: attempts,
                                synthesized: true,
                            }
                        }
                    }
                },
                None => {
                    tracing::warn!("moa: all reducer candidates failed, using best worker");
                    // reducer_used=false because the reducer did NOT produce
                    // the returned output; attempts still records how many
                    // reducer candidates were spawned.
                    let response_body = if let Some(tool) = forced_tool.filter(|_| has_tools) {
                        tool_call_response(&tool.name, &tool.fallback_arguments)
                    } else {
                        fallback_worker_response(outputs)
                    };
                    ResolvedDecision {
                        response_body,
                        reducer_used: false,
                        reducer_attempts: attempts,
                        synthesized: false,
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{ModelBackend, ModelEntry, SamplingParams};
    use crate::session::Session;
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::time::Duration;

    struct StaticReducerBackend {
        content: String,
        finish_reason: &'static str,
    }

    #[async_trait::async_trait]
    impl ModelBackend for StaticReducerBackend {
        async fn chat_completion(
            &self,
            _model: &str,
            _messages: &[Value],
            _tools: Option<&Value>,
            _max_tokens: u32,
            _timeout: Duration,
            _sampling: SamplingParams,
        ) -> Result<Value, String> {
            Ok(json!({
                "choices": [{
                    "message": { "role": "assistant", "content": self.content },
                    "finish_reason": self.finish_reason
                }]
            }))
        }
    }

    fn reducer_config_with_finish(content: &str, finish_reason: &'static str) -> GatewayConfig {
        GatewayConfig {
            backends: vec![Arc::new(StaticReducerBackend {
                content: content.to_string(),
                finish_reason,
            })],
            models: vec![ModelEntry::new("reducer-big", 0).with_parameter_count_b(Some(27.0))],
            worker_timeout: Duration::from_secs(1),
            reducer_timeout: Duration::from_secs(1),
            hedge_delay: Duration::from_millis(10),
            first_answer_grace: Duration::ZERO,
            strong_patience: Duration::ZERO,
            enable_thinking: Some(false),
            actor_candidates: Vec::new(),
            reference_policy: Default::default(),
            refinement_policy: Default::default(),
        }
    }

    fn reducer_config(content: &str) -> GatewayConfig {
        reducer_config_with_finish(content, "stop")
    }

    #[tokio::test]
    async fn reducer_tool_proposal_is_not_synthesized() {
        let mut session = Session::new();
        session.ingest(
            &[json!({"role": "user", "content": "Look up primary"})],
            &Some(json!([{
                "type": "function",
                "function": {"name": "lookup_probe_fact"}
            }])),
        );
        let config = reducer_config(
            r#"{"kind":"tool_proposal","confidence":0.9,"tool":"lookup_probe_fact","arguments":{"key":"primary"},"payload":""}"#,
        );
        let allowed_tools = ["lookup_probe_fact".to_string()];

        let resolved = resolve_decision(
            &config,
            DecisionResolution {
                session: &session,
                decision: arbiter::Decision::NeedsReducer {
                    reason: "tool conflict".to_string(),
                },
                outputs: &[],
                has_tools: true,
                selected_tool_names: &allowed_tools,
                forced_tool: None,
                allowed_tools: &allowed_tools,
            },
        )
        .await;

        assert!(resolved.reducer_used);
        assert!(!resolved.synthesized);
        assert_eq!(resolved.reducer_attempts, 1);
        assert_eq!(
            resolved
                .response_body
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str),
            Some("tool_calls")
        );
        assert_eq!(
            resolved
                .response_body
                .pointer("/choices/0/message/tool_calls/0/function/name")
                .and_then(Value::as_str),
            Some("lookup_probe_fact")
        );
    }

    #[tokio::test]
    async fn reducer_uncertainty_falls_back_to_worker_and_is_not_synthesized() {
        let mut session = Session::new();
        session.ingest(&[json!({"role": "user", "content": "Explain X"})], &None);
        let config = reducer_config(
            r#"{"kind":"uncertainty","confidence":0.1,"payload":"cannot determine"}"#,
        );
        let outputs = [normalize::WorkerOutput {
            kind: normalize::OutputKind::Answer,
            confidence: 0.85,
            tool_name: None,
            tool_arguments: None,
            payload: "fallback worker answer".to_string(),
            model: "worker-a".to_string(),
            role: WorkerRole::Strong,
            elapsed_ms: 10,
            truncated: false,
        }];

        let resolved = resolve_decision(
            &config,
            DecisionResolution {
                session: &session,
                decision: arbiter::Decision::NeedsReducer {
                    reason: "disagreement".to_string(),
                },
                outputs: &outputs,
                has_tools: false,
                selected_tool_names: &[],
                forced_tool: None,
                allowed_tools: &[],
            },
        )
        .await;

        assert!(resolved.reducer_used);
        assert!(!resolved.synthesized);
        assert_eq!(resolved.reducer_attempts, 1);
        assert_eq!(
            resolved
                .response_body
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str),
            Some("fallback worker answer")
        );
    }

    #[tokio::test]
    async fn reducer_truncation_preserves_length_finish_reason() {
        let mut session = Session::new();
        session.ingest(&[json!({"role": "user", "content": "Explain X"})], &None);
        let config = reducer_config_with_finish("Cut off mid-sentence", "length");

        let resolved = resolve_decision(
            &config,
            DecisionResolution {
                session: &session,
                decision: arbiter::Decision::NeedsReducer {
                    reason: "2 drafts to synthesize".to_string(),
                },
                outputs: &[],
                has_tools: false,
                selected_tool_names: &[],
                forced_tool: None,
                allowed_tools: &[],
            },
        )
        .await;

        assert!(resolved.reducer_used);
        assert!(resolved.synthesized);
        assert_eq!(
            resolved
                .response_body
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str),
            Some("length")
        );
    }
}
