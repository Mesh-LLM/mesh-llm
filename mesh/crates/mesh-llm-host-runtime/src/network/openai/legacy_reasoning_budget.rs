//! Legacy reasoning-budget behaviour for proxied requests.
//!
//! Skippy serving used to derive a reasoning-token cap from the request's
//! thinking level and then reserve half of the output allowance for the
//! visible answer: `minimal`/`low` → 1024, `medium` → 4096,
//! `high`/`xhigh`/`max` → 8192, resolved as `min(cap, max_output_tokens / 2)`,
//! with a 4096-token cap for a request that enabled thinking without naming an
//! effort. [Mesh-LLM/skippy#443] replaced that with one exact budget that
//! defaults to 8192 and never reserves output; a thinking level now only
//! steers the chat template, and the effort now also outranks the thinking
//! aliases when the runtime decides whether thinking is on at all.
//!
//! Mesh forwards requests to Skippy runtimes of either vintage, so it keeps
//! the old product behaviour by resolving the request the way the previous
//! runtime did and stating that budget explicitly as `reasoning.max_tokens`
//! whenever the two vintages disagree. Both vintages treat an explicit
//! request budget as exact, so the injected value reproduces the old wire
//! behaviour against either runtime, and requests the vintages already agree
//! on are forwarded untouched — including requests that leave thinking off,
//! where injecting a budget would turn it on.
//!
//! The output reservation uses the request's own output limit only. The old
//! runtime also halved against a deployment-configured default output limit
//! when the request stated none, and a deployment-configured reasoning budget
//! took precedence for requests without an effort; the proxy cannot see
//! either setting here, so with such a deployment configuration the new
//! runtime's own resolution stands.
//!
//! [Mesh-LLM/skippy#443]: https://github.com/Mesh-LLM/skippy/pull/443

use serde::Deserialize;
use serde_json::Value;
use skippy_inference_api::chat::ChatCompletionRequest;
use skippy_inference_api::common::{ReasoningEffort, normalize_reasoning_template_options};

/// Normalized request paths whose body is a chat-completions request. Every
/// supported API shape (chat completions, Responses, Anthropic messages) is
/// rewritten to this path by request normalization before it is forwarded.
const CHAT_COMPLETIONS_PATH: &str = "/v1/chat/completions";

/// Per-request budget fields both runtime vintages honour as an explicit
/// request budget, ahead of any effort mapping.
const LEGACY_BUDGET_FIELDS: &[&str] = &[
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
    "reasoning_budget",
    "thinking_budget",
];

/// The boolean thinking aliases the previous runtime recognized. The current
/// runtime recognizes more (`thinking_enabled`, `enable_think`,
/// `think_enabled`); a request that relies on one of those turned thinking on
/// only under the new runtime, so it is not a legacy-behaviour question.
const LEGACY_THINKING_ALIASES: &[&str] = &[
    "enable_thinking",
    "enableThinking",
    "enable_reasoning",
    "use_reasoning",
    "reasoning_enabled",
    "use_thinking",
];

/// The cap the previous runtime applied to a request that enabled thinking
/// without naming an effort (`ReasoningBudget::Capped(4_096)` from the
/// embedded request defaults).
const LEGACY_THINKING_FALLBACK_CAP: u32 = 4_096;

/// The built-in budget the current runtime falls back to
/// (`DEFAULT_REASONING_BUDGET_TOKENS`).
const CURRENT_DEFAULT_BUDGET: u32 = 8_192;

/// A reasoning budget as a serving runtime resolves it for the sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedBudget {
    Unrestricted,
    Tokens(u32),
}

/// Inject the legacy reasoning budget into a normalized request body.
///
/// Returns whether the body changed. Callers pass the request path the body
/// will be forwarded under, after path rewriting, so the three supported API
/// shapes all land here as chat-completions requests. A body this module
/// cannot parse as a chat-completions request is forwarded untouched; the
/// serving runtime still reports the problem it always did.
pub(super) fn apply_legacy_reasoning_budget(request_path: &str, body: &mut Value) -> bool {
    if path_only(request_path) != CHAT_COMPLETIONS_PATH {
        return false;
    }
    let Ok(request) = ChatCompletionRequest::deserialize(&*body) else {
        return false;
    };
    let Some(budget) = legacy_reasoning_budget(&request) else {
        return false;
    };
    let Some(object) = body.as_object_mut() else {
        return false;
    };
    let reasoning = object
        .entry("reasoning".to_string())
        .or_insert_with(|| Value::Object(Default::default()));
    let Some(reasoning) = reasoning.as_object_mut() else {
        return false;
    };
    reasoning.insert("max_tokens".to_string(), Value::from(budget));
    true
}

/// The budget the previous runtime would have put on the wire, when it
/// differs from what the current runtime resolves. `None` forwards the
/// request untouched: either the vintages agree, or the previous runtime had
/// no active budget at all (thinking off by default).
fn legacy_reasoning_budget(request: &ChatCompletionRequest) -> Option<u32> {
    let old = old_runtime_budget(request)?;
    let new = current_runtime_budget(request);
    match (old, new) {
        (ResolvedBudget::Unrestricted, _) | (_, ResolvedBudget::Unrestricted) => None,
        (ResolvedBudget::Tokens(old), ResolvedBudget::Tokens(new)) if old == new => None,
        (ResolvedBudget::Tokens(old), _) => Some(old),
    }
}

/// How the current runtime resolves the request
/// (`skippy-serving/src/frontend/request.rs` after #443).
fn current_runtime_budget(request: &ChatCompletionRequest) -> ResolvedBudget {
    let normalized = normalize_reasoning_template_options(
        request.reasoning.as_ref(),
        request.reasoning_effort,
        &request.extra,
    );
    match normalized {
        Ok(normalized) if normalized.enable_thinking != Some(false) => {
            if let Some(max_tokens) = request.reasoning.as_ref().and_then(|r| r.max_tokens) {
                return ResolvedBudget::Tokens(max_tokens);
            }
            match legacy_extra_budget(request) {
                Some(budget) => budget,
                None => ResolvedBudget::Tokens(CURRENT_DEFAULT_BUDGET),
            }
        }
        Ok(_) => ResolvedBudget::Tokens(0),
        // The current runtime rejects the request; forward it untouched so it
        // hears the same error it always did.
        Err(_) => ResolvedBudget::Unrestricted,
    }
}

/// How the previous runtime resolved the request
/// (`skippy-serving/src/frontend/request.rs` before #443). `None` means the
/// request could not be resolved (forward it untouched) or the previous
/// runtime had no active budget.
fn old_runtime_budget(request: &ChatCompletionRequest) -> Option<ResolvedBudget> {
    let enabled = old_normalized_thinking(request)?;
    if enabled == Some(false) {
        return Some(ResolvedBudget::Tokens(0));
    }
    if let Some(budget) = legacy_extra_budget(request) {
        return Some(budget);
    }
    if let Some(max_tokens) = request.reasoning.as_ref().and_then(|r| r.max_tokens) {
        return Some(ResolvedBudget::Tokens(max_tokens));
    }
    match request_effort(request) {
        Some(ReasoningEffort::None) => Some(ResolvedBudget::Tokens(0)),
        Some(effort) => Some(ResolvedBudget::Tokens(resolve_legacy_cap(
            effort_cap(effort),
            request.effective_max_tokens(),
        ))),
        None if enabled == Some(true) => Some(ResolvedBudget::Tokens(resolve_legacy_cap(
            LEGACY_THINKING_FALLBACK_CAP,
            request.effective_max_tokens(),
        ))),
        // The previous runtime kept thinking off by default; its fallback cap
        // never reached the sampler.
        None => None,
    }
}

/// Whether the previous runtime's normalization turned thinking on or off for
/// this request. It resolved the nested `reasoning` object, then the
/// top-level effort, then the boolean aliases, then `thinking_budget: 0`,
/// then `chat_template_kwargs` — so unlike the current runtime, an alias
/// outranks the effort.
fn old_normalized_thinking(request: &ChatCompletionRequest) -> Option<Option<bool>> {
    let mut enabled: Option<bool> = None;
    if let Some(reasoning) = request.reasoning.as_ref() {
        if reasoning.enabled == Some(false)
            || reasoning.effort == Some(ReasoningEffort::None)
            || reasoning.max_tokens == Some(0)
        {
            enabled = Some(false);
        } else if reasoning.enabled == Some(true)
            || reasoning.effort.is_some()
            || reasoning.max_tokens.is_some()
        {
            enabled = Some(true);
        }
    }
    if let Some(effort) = request.reasoning_effort {
        enabled = Some(effort != ReasoningEffort::None);
    }
    for field in LEGACY_THINKING_ALIASES {
        match optional_extra_bool(&request.extra, field) {
            Ok(Some(value)) => enabled = Some(value),
            Ok(None) => {}
            // A non-boolean alias is a request error; forward it untouched so
            // the serving runtime reports the problem it always did.
            Err(()) => return None,
        }
    }
    if legacy_extra_budget(request) == Some(ResolvedBudget::Tokens(0)) {
        enabled = Some(false);
    }
    if let Some(Value::Object(kwargs)) = request.extra.get("chat_template_kwargs") {
        for field in LEGACY_THINKING_ALIASES {
            match kwargs.get(*field).map(Value::as_bool) {
                Some(Some(value)) => enabled = Some(value),
                Some(None) => return None,
                None => {}
            }
        }
    }
    Some(enabled)
}

/// A boolean request extra: `Ok(None)` when absent or null, `Err(())` when
/// present but not a boolean.
fn optional_extra_bool(
    extra: &std::collections::BTreeMap<String, Value>,
    field: &str,
) -> Result<Option<bool>, ()> {
    match extra.get(field) {
        None => Ok(None),
        Some(value) if value.is_null() => Ok(None),
        Some(value) => value.as_bool().map(Some).ok_or(()),
    }
}

/// The explicit budget a legacy per-request field states, if any. `-1` is
/// unrestricted; other negatives are a request error, surfaced as `None` so
/// the request is forwarded untouched and the serving runtime rejects it.
fn legacy_extra_budget(request: &ChatCompletionRequest) -> Option<ResolvedBudget> {
    for field in LEGACY_BUDGET_FIELDS {
        let Some(value) = request.extra.get(*field) else {
            continue;
        };
        if value.is_null() {
            continue;
        }
        let tokens: i64 = serde_json::from_value(value.clone()).ok()?;
        return match tokens {
            -1 => Some(ResolvedBudget::Unrestricted),
            tokens if tokens >= 0 => Some(ResolvedBudget::Tokens(u32::try_from(tokens).ok()?)),
            _ => None,
        };
    }
    None
}

/// The thinking level the request names, from the top-level OpenAI field or
/// the nested `reasoning` object, in the order both runtimes read them.
fn request_effort(request: &ChatCompletionRequest) -> Option<ReasoningEffort> {
    request
        .reasoning_effort
        .or_else(|| request.reasoning.as_ref().and_then(|r| r.effort))
}

/// The cap the previous effort→budget mapping produced.
fn effort_cap(effort: ReasoningEffort) -> u32 {
    match effort {
        ReasoningEffort::Minimal | ReasoningEffort::Low => 1_024,
        ReasoningEffort::Medium => 4_096,
        ReasoningEffort::High | ReasoningEffort::Xhigh | ReasoningEffort::Max => 8_192,
        ReasoningEffort::None => 0,
    }
}

/// Reserve half of the request's output allowance for the visible answer, as
/// the previous `ReasoningBudget::resolve_for_output` did for derived caps.
fn resolve_legacy_cap(cap: u32, max_output_tokens: Option<u32>) -> u32 {
    match max_output_tokens {
        Some(max_output_tokens) if max_output_tokens > 0 => cap.min(max_output_tokens / 2),
        _ => cap,
    }
}

fn path_only(path: &str) -> &str {
    path.split('?').next().unwrap_or(path)
}

#[cfg(test)]
mod tests {
    use super::apply_legacy_reasoning_budget;
    use serde_json::{Value, json};

    /// Returns the injected `reasoning.max_tokens`, or `None` when the body
    /// was forwarded untouched.
    fn injected(path: &str, body: &mut Value) -> Option<Value> {
        if apply_legacy_reasoning_budget(path, body) {
            Some(body["reasoning"]["max_tokens"].clone())
        } else {
            None
        }
    }

    fn chat_body(extra: Value) -> Value {
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let extra = extra.as_object().expect("object").clone();
        body.as_object_mut().expect("object").extend(extra);
        body
    }

    #[test]
    fn incident_shape_effort_high_with_small_output_reserves_half() {
        let mut body = chat_body(json!({"reasoning_effort": "high", "max_tokens": 4096}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(2048u32))
        );
    }

    #[test]
    fn effort_levels_below_the_new_default_are_restored() {
        for (effort, expected) in [
            ("minimal", Some(1024)),
            ("low", Some(1024)),
            ("medium", Some(4096)),
            // `high` and above capped at 8192, which the new default already
            // provides when the output limit is large.
            ("high", None),
            ("xhigh", None),
            ("max", None),
        ] {
            let mut body = chat_body(json!({"reasoning_effort": effort, "max_tokens": 20_000}));
            assert_eq!(
                injected("/v1/chat/completions", &mut body),
                expected.map(|cap| json!(cap)),
                "effort {effort}"
            );
        }
    }

    #[test]
    fn effort_high_without_an_output_limit_already_matches() {
        // The old runtime capped `high` at 8192 and the new default is 8192,
        // so the request behaves identically and stays untouched.
        let mut body = chat_body(json!({"reasoning_effort": "high"}));
        assert_eq!(injected("/v1/chat/completions", &mut body), None);
        assert!(body.get("reasoning").is_none());
    }

    #[test]
    fn nested_reasoning_effort_is_honoured_and_preserved() {
        let mut body = chat_body(json!({"reasoning": {"effort": "low"}}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(1024u32))
        );
        assert_eq!(body["reasoning"]["effort"], json!("low"));
    }

    #[test]
    fn thinking_enabled_without_effort_gets_the_legacy_fallback() {
        let mut body = chat_body(json!({"reasoning": {"enabled": true}, "max_tokens": 1000}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(500u32))
        );

        let mut body = chat_body(json!({"enable_thinking": true}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(4096u32))
        );

        let mut body = chat_body(json!({"enableThinking": true, "max_tokens": 9}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(4u32))
        );
    }

    #[test]
    fn request_without_reasoning_is_forwarded_untouched() {
        let mut body = chat_body(json!({"max_tokens": 128}));
        assert_eq!(injected("/v1/chat/completions", &mut body), None);
        assert!(body.get("reasoning").is_none());
    }

    #[test]
    fn explicit_request_budgets_are_left_alone() {
        for field in [
            "reasoning_budget_tokens",
            "thinking_budget_tokens",
            "reasoning_budget",
            "thinking_budget",
        ] {
            let mut body = chat_body(json!({"reasoning_effort": "high"}));
            body[field] = json!(2048);
            assert_eq!(injected("/v1/chat/completions", &mut body), None, "{field}");
            assert!(body.get("reasoning").is_none(), "{field}");
        }

        let mut body =
            chat_body(json!({"reasoning_effort": "high", "reasoning": {"max_tokens": 3000}}));
        assert_eq!(injected("/v1/chat/completions", &mut body), None);
        assert_eq!(body["reasoning"]["max_tokens"], json!(3000u32));
    }

    #[test]
    fn legacy_budget_fields_outrank_the_effort_like_the_old_runtime() {
        let mut body = chat_body(json!({"reasoning_effort": "high", "reasoning_budget": 2048}));
        assert_eq!(injected("/v1/chat/completions", &mut body), None);
    }

    #[test]
    fn old_max_tokens_precedence_is_restored_when_fields_disagree() {
        // The previous runtime read the legacy field first; the current one
        // reads `reasoning.max_tokens` first. Restore the old choice.
        let mut body = chat_body(json!({
            "reasoning": {"max_tokens": 1000},
            "reasoning_budget": 500
        }));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(500u32))
        );
    }

    #[test]
    fn disabled_thinking_is_left_alone() {
        for extra in [
            json!({"reasoning_effort": "none"}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"enable_thinking": false}),
            json!({"reasoning_enabled": false}),
            json!({"thinking_budget": 0, "reasoning_effort": "high"}),
        ] {
            let mut body = chat_body(extra);
            assert_eq!(injected("/v1/chat/completions", &mut body), None);
            assert!(body["reasoning"].get("max_tokens").is_none());
        }
    }

    #[test]
    fn nested_disabled_with_a_nested_effort_stays_untouched() {
        // The old runtime resolved this to a zero budget from the nested
        // `enabled: false`, which the current runtime still derives on its own.
        let mut body = chat_body(json!({"reasoning": {"enabled": false, "effort": "low"}}));
        assert_eq!(injected("/v1/chat/completions", &mut body), None);
        assert!(body["reasoning"].get("max_tokens").is_none());
    }

    #[test]
    fn effort_now_outranks_a_disabling_alias_so_the_zero_budget_is_restored() {
        // The previous runtime let `enable_thinking: false` turn thinking off
        // despite the effort; the current runtime lets the effort win.
        let mut body = chat_body(json!({"reasoning_effort": "high", "enable_thinking": false}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(0u32))
        );
    }

    #[test]
    fn none_effort_with_an_enabled_alias_stays_untouched() {
        // Both vintages resolve this to a zero budget: the old one from the
        // `none` effort, the new one because the effort outranks the alias.
        let mut body = chat_body(json!({"reasoning_effort": "none", "enable_thinking": true}));
        assert_eq!(injected("/v1/chat/completions", &mut body), None);
    }

    #[test]
    fn one_token_output_reserve_resolves_to_zero_like_the_old_runtime() {
        let mut body = chat_body(json!({"reasoning_effort": "high", "max_tokens": 1}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(0u32))
        );
    }

    #[test]
    fn output_reserve_prefers_max_completion_tokens() {
        let mut body =
            chat_body(json!({"reasoning_effort": "medium", "max_completion_tokens": 8000}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(4000u32))
        );
    }

    #[test]
    fn large_output_limits_do_not_raise_the_effort_cap() {
        let mut body = chat_body(json!({"reasoning_effort": "medium", "max_tokens": 10_000}));
        assert_eq!(
            injected("/v1/chat/completions", &mut body),
            Some(json!(4096u32))
        );

        let mut body = chat_body(json!({"reasoning_effort": "high", "max_tokens": 20_000}));
        assert_eq!(injected("/v1/chat/completions", &mut body), None);
    }

    #[test]
    fn injection_is_idempotent() {
        let mut body = chat_body(json!({"reasoning_effort": "high", "max_tokens": 4096}));
        assert!(apply_legacy_reasoning_budget(
            "/v1/chat/completions",
            &mut body
        ));
        let once = body.clone();
        assert!(!apply_legacy_reasoning_budget(
            "/v1/chat/completions",
            &mut body
        ));
        assert_eq!(body, once);
    }

    #[test]
    fn non_chat_paths_are_untouched() {
        let mut body = json!({"model": "m", "prompt": "hi", "reasoning_effort": "high"});
        assert!(!apply_legacy_reasoning_budget("/v1/completions", &mut body));
        assert!(body.get("reasoning").is_none());
    }

    #[test]
    fn non_object_and_unparseable_bodies_are_untouched() {
        let mut body = json!([1, 2, 3]);
        assert!(!apply_legacy_reasoning_budget(
            "/v1/chat/completions",
            &mut body
        ));

        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        assert!(!apply_legacy_reasoning_budget(
            "/v1/chat/completions",
            &mut body
        ));
        assert!(body.get("reasoning").is_none());
    }

    #[test]
    fn request_paths_with_a_query_still_match() {
        let mut body = chat_body(json!({"reasoning_effort": "high", "max_tokens": 4096}));
        assert!(apply_legacy_reasoning_budget(
            "/v1/chat/completions?api=1",
            &mut body
        ));
    }
}
