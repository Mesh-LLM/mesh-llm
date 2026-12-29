//! Context admission estimate shared by the host and the outbound client.

pub mod media;

const REQUEST_TOKEN_MARGIN: u32 = 256;
/// The host checks this against Skippy at compile time. Outbound clients
/// can budget requests without linking the serving runtime.
pub const DECODE_BATCH_HEADROOM_TOKENS: u32 = 512;

fn saturating_u32(value: usize) -> u32 {
    value.try_into().unwrap_or(u32::MAX)
}

fn ceil_div_u32(value: u32, divisor: u32) -> u32 {
    value.saturating_add(divisor - 1) / divisor
}

/// Explain a context admission failure consistently across host and client routes.
pub fn no_context_eligible_target_reason(model: &str, required_tokens: Option<u32>) -> String {
    match required_tokens {
        Some(tokens) => format!(
            "no context-compatible target for model '{model}' can fit approximately {tokens} tokens"
        ),
        None => format!("no eligible target for model '{model}'"),
    }
}

/// Read the completion ceiling from an OpenAI-compatible request.
pub fn request_budget_tokens(body_len_bytes: usize, body: &serde_json::Value) -> Option<u32> {
    let completion_tokens = [
        "max_completion_tokens",
        "max_tokens",
        "max_output_tokens",
        "n_predict",
    ]
    .into_iter()
    .find_map(|key| u32::try_from(body.get(key)?.as_u64()?).ok());
    request_budget_tokens_from_parts(body_len_bytes, completion_tokens)
}

/// Context a request needs from a target, in tokens.
///
/// The completion term is deliberately *not* the client's `max_tokens`. That
/// value is an upper bound, and clients commonly send an enormous one to mean
/// "no limit" (Buzz Agent Desktop defaults to 65,536). Skippy admission only
/// ever reserves `min(max_tokens, DECODE_BATCH_HEADROOM_TOKENS)`, so counting
/// the full ceiling here made routing refuse requests the server would have
/// served — issue #1350. Both layers now apply the same bound.
pub fn request_budget_tokens_from_parts(
    body_len_bytes: usize,
    completion_tokens: Option<u32>,
) -> Option<u32> {
    if body_len_bytes == 0 {
        return None;
    }
    let prompt_tokens = ceil_div_u32(saturating_u32(body_len_bytes), 4);
    let completion_tokens = completion_tokens
        .unwrap_or(0)
        .min(DECODE_BATCH_HEADROOM_TOKENS);
    let requested_tokens = prompt_tokens.saturating_add(completion_tokens);
    Some(requested_tokens.saturating_add(request_token_margin(requested_tokens)))
}

fn request_token_margin(requested_tokens: u32) -> u32 {
    const MIN_REQUEST_TOKEN_MARGIN: u32 = 16;
    if requested_tokens == 0 {
        return 0;
    }
    ceil_div_u32(requested_tokens, 4).clamp(MIN_REQUEST_TOKEN_MARGIN, REQUEST_TOKEN_MARGIN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_request_budget_tokens_includes_output_budget_and_scaled_margin() {
        let body = serde_json::json!({
            "model": "qwen",
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "hello world"}],
        });

        let len = serde_json::to_vec(&body).unwrap().len();
        let budget = request_budget_tokens(len, &body).unwrap();
        let prompt_tokens = ceil_div_u32(len as u32, 4);
        assert_eq!(
            budget,
            prompt_tokens + 512 + request_token_margin(prompt_tokens + 512)
        );
    }

    #[test]
    fn test_request_budget_tokens_uses_bounded_margin_for_small_requests() {
        let budget = request_budget_tokens_from_parts(128, Some(4)).unwrap();

        assert!(
            budget <= 256,
            "small smoke requests should fit a tiny CI context: {budget}"
        );
    }

    #[test]
    fn test_request_budget_tokens_keeps_full_margin_for_large_requests() {
        let budget = request_budget_tokens_from_parts(10_000, Some(512)).unwrap();

        assert_eq!(budget, 2_500 + 512 + REQUEST_TOKEN_MARGIN);
    }
    #[test]
    fn test_request_budget_tokens_bounds_generous_client_ceiling() {
        // Regression for #1350: Buzz Agent Desktop defaults max_completion_tokens
        // to 65,536, which meant a ~35.6 KB request "needed" 74,703 tokens and was
        // refused by every 65,536-context target, even though Skippy admission
        // would only have reserved prompt + 512.
        let prompt_tokens = ceil_div_u32(35_644, 4);
        let budget = request_budget_tokens_from_parts(35_644, Some(65_536)).unwrap();

        assert_eq!(
            budget,
            prompt_tokens + 512 + request_token_margin(prompt_tokens + 512)
        );
        assert!(
            budget <= 65_536,
            "generous client ceiling should still fit a 65,536-token target: {budget}"
        );
    }

    #[test]
    fn test_request_budget_tokens_still_counts_full_prompt() {
        // Only the completion term is bounded. An oversized prompt must still be
        // excluded from an undersized target.
        let budget = request_budget_tokens_from_parts(400_000, None).unwrap();

        assert!(budget > 65_536, "oversized prompt must not be bounded away");
    }

    #[test]
    fn test_request_budget_tokens_bounds_all_completion_limit_aliases() {
        let expected = request_budget_tokens_from_parts(1_024, Some(512)).unwrap();
        for key in [
            "max_completion_tokens",
            "max_tokens",
            "max_output_tokens",
            "n_predict",
        ] {
            let body = serde_json::json!({ key: 65_536u64 });
            let padded_len = 1_024;
            assert_eq!(
                request_budget_tokens(padded_len, &body).unwrap(),
                expected,
                "{key} should be bounded like every other completion alias"
            );
        }
    }

    #[test]
    fn test_request_budget_tokens_absent_completion_limit_reserves_nothing() {
        let prompt_tokens = ceil_div_u32(1_024, 4);
        let budget = request_budget_tokens_from_parts(1_024, None).unwrap();

        assert_eq!(budget, prompt_tokens + request_token_margin(prompt_tokens));
    }
}
