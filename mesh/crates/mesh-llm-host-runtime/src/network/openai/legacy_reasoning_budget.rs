//! Preserve a caller's explicit legacy opt-out before the chat normalizer
//! derives template kwargs from effort. Only the serving node knows the
//! deployment budget, available context and output allowance.

use serde_json::Value;
use skippy_inference_api::common::THINKING_BOOLEAN_ALIASES;

/// A caller's own budget and canonical enabled flag retain their precedence.
/// Never turn an effort or an opt-in into an explicit token allocation.
pub(super) fn preserve_thinking_opt_out(path: &str, body: &mut Value) -> bool {
    if path.split('?').next() != Some("/v1/chat/completions")
        || !body["reasoning_effort"].is_string() && !body["reasoning"]["effort"].is_string()
        || !body["reasoning"]["enabled"].is_null()
        || !body["reasoning"]["max_tokens"].is_null()
        || [
            "reasoning_budget_tokens",
            "thinking_budget_tokens",
            "reasoning_budget",
            "thinking_budget",
        ]
        .iter()
        .any(|field| !body[*field].is_null())
    {
        return false;
    }

    let mut enabled = None;
    for source in [&*body, &body["chat_template_kwargs"]] {
        for alias in THINKING_BOOLEAN_ALIASES {
            if let Some(value) = source[*alias].as_bool() {
                enabled = Some(value);
            }
        }
    }
    if enabled != Some(false) || !(body["reasoning"].is_null() || body["reasoning"].is_object()) {
        return false;
    }
    body["reasoning"]["enabled"] = Value::Bool(false);
    true
}
