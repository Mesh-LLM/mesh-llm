//! `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV=on` runs the non-final wide draft prefill
//! chunks KV-only (`Model::forward_kv_wide`, after NInfer's `mtp_prefill_chunk`):
//! stem, K/V projections, key norm + RoPE and the K/V append, without Q/gate,
//! attention, MLP or the final norm, whose hidden output those chunks discard.
//! The cache rows match the hidden-only wide forward bit for bit, so proposals and
//! emitted tokens are unchanged. `on` is the default (w68: identical tokens, draft
//! prefill 305 -> 29 ms at 8K); `off` keeps `forward_hidden_wide`.
//! It applies only when `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS` selects wide chunks;
//! the final 1..=5 rows always take the full forward.

use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

const ENV: &str = "MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV";

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be on or off (found {other:?})"),
    }
}

/// Process-fixed KV-only draft prefill switch.
pub(super) fn enabled() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(format!("{ENV}: {error}")),
    });
    parsed.clone().map_err(|error| anyhow!(error))
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn kv_prefill_defaults_on() {
        assert!(parse(None).unwrap());
        assert!(parse(Some("on")).unwrap());
    }

    #[test]
    fn kv_prefill_accepts_off() {
        assert!(!parse(Some("off")).unwrap());
    }

    #[test]
    fn kv_prefill_rejects_other_values() {
        for junk in ["", "On", "ON", "on ", "1", "true", "yes", "batched"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?} must be rejected");
        }
    }
}
