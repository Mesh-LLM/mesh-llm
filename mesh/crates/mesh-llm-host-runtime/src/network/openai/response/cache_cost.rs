#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::network::openai) struct CacheCostObservation {
    pub(in crate::network::openai) queue_delay_micros: u64,
    pub(in crate::network::openai) restore_micros: u64,
    pub(in crate::network::openai) prefill_micros_per_token: Option<u64>,
}

/// Fewest prefilled tokens a sample needs before it calibrates the rate. A
/// short suffix is dominated by per-request overhead and by attention over the
/// restored prefix: on a CPU node, a 48-token suffix after a 946-token hit
/// measured 29 ms/token where a 1,256-token cold prompt measured 13 ms/token.
const MIN_PREFILL_RATE_SAMPLE_TOKENS: u64 = 256;

fn timing_micros_from_value(value: Option<&serde_json::Value>) -> Option<u64> {
    let millis = value?.as_f64()?;
    if !millis.is_finite() || millis < 0.0 || millis > u64::MAX as f64 / 1_000.0 {
        return None;
    }
    Some((millis * 1_000.0).round() as u64)
}

fn cache_cost_from_lookup<'a>(
    get: impl Fn(&str) -> Option<&'a serde_json::Value>,
) -> CacheCostObservation {
    let queue_delay_micros = timing_micros_from_value(get("queue_wait_ms")).unwrap_or_default();
    let restore_micros = timing_micros_from_value(get("cache_restore_ms")).unwrap_or_default();
    let prompt_micros = timing_micros_from_value(get("prompt_ms"));
    let suffix_prefill_tokens = get("suffix_prefill_n").and_then(serde_json::Value::as_u64);
    let prefill_micros_per_token = match (prompt_micros, suffix_prefill_tokens) {
        (Some(prompt), Some(tokens)) if tokens >= MIN_PREFILL_RATE_SAMPLE_TOKENS => Some(
            prompt
                .saturating_sub(restore_micros)
                .div_ceil(tokens)
                .max(1),
        ),
        _ => None,
    };
    CacheCostObservation {
        queue_delay_micros,
        restore_micros,
        prefill_micros_per_token,
    }
}

/// Extract bounded cache cost measurements directly from a typed Skippy
/// `timings` map without re-parsing JSON.
pub(in crate::network::openai) fn parse_cache_cost_from_timings(
    timings: &std::collections::BTreeMap<String, serde_json::Value>,
) -> CacheCostObservation {
    cache_cost_from_lookup(|name| timings.get(name))
}

/// Parse bounded, provider-reported cache cost measurements. Third-party
/// providers simply omit this Skippy extension and retain conservative routing
/// defaults.
pub(in crate::network::openai) fn parse_cache_cost_from_json_body(
    body: &[u8],
) -> Option<CacheCostObservation> {
    let json = serde_json::from_slice::<serde_json::Value>(body).ok()?;
    let timings = json.get("timings")?;
    Some(cache_cost_from_lookup(|name| timings.get(name)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_separates_restore_from_suffix_prefill() {
        let response = serde_json::json!({
            "timings": {
                "prompt_ms": 12.5,
                "queue_wait_ms": 1.25,
                "cache_restore_ms": 2.5,
                "suffix_prefill_n": 5
            }
        });

        // Too short a suffix to calibrate the rate; the other costs stand.
        assert_eq!(
            parse_cache_cost_from_json_body(response.to_string().as_bytes()),
            Some(CacheCostObservation {
                queue_delay_micros: 1_250,
                restore_micros: 2_500,
                prefill_micros_per_token: None,
            })
        );
        let response = serde_json::json!({
            "timings": {
                "prompt_ms": 514.5,
                "cache_restore_ms": 2.5,
                "suffix_prefill_n": MIN_PREFILL_RATE_SAMPLE_TOKENS
            }
        });
        assert_eq!(
            parse_cache_cost_from_json_body(response.to_string().as_bytes())
                .and_then(|cost| cost.prefill_micros_per_token),
            Some(2_000)
        );
        assert_eq!(parse_cache_cost_from_json_body(br#"{}"#), None);
    }
}
