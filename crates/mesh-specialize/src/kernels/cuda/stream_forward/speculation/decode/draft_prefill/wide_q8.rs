//! `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=on` runs the Q8 FC and the paired K/V
//! projections of every KV-only wide draft prefill chunk (`kv`) as wide GEMMs over
//! the whole chunk (`native_mtp_q8_fc_r64t128`, `native_mtp_q8_kv_c128_pair`, after
//! NInfer's `q8_a16_mma` R64T128 and `q8_pair_gemm_mma` C128) instead of 5-row
//! windows. Chunks of 1..=5 rows keep the window entries.
//!
//! Class CHANGED: the wide entries accumulate each G32 group in a different order, so
//! draft cache rows may round differently and acceptance can move; the target still
//! decides every emitted token. `off` (default) keeps whatever
//! `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL` / `MESH_SPECIALIZE_MTP_Q8_KV_PREFILL` select,
//! byte-identical to before. It has no effect on the hidden-only wide forward
//! (`MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV=off`).

use crate::kernels::mtp_q8_prefill_schedule::{self, Choices};
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

const ENV: &str = "MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8";

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be on or off (found {other:?})"),
    }
}

/// Process-fixed wide-Q8 switch.
fn enabled() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(format!("{ENV}: {error}")),
    });
    parsed.clone().map_err(|error| anyhow!(error))
}

/// Q8 schedule of the KV-only wide chunks: both wide entries when on, else the
/// process selectors exactly as before.
pub(super) fn schedule() -> Result<Choices> {
    if enabled()? {
        Ok(Choices::WIDE)
    } else {
        mtp_q8_prefill_schedule::current()
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn wide_q8_defaults_off() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some("off")).unwrap());
    }

    #[test]
    fn wide_q8_accepts_on() {
        assert!(parse(Some("on")).unwrap());
    }

    #[test]
    fn wide_q8_rejects_other_values() {
        for junk in ["", "On", "ON", "on ", "1", "true", "r64t128", "window"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?} must be rejected");
        }
    }
}
