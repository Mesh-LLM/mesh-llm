//! Observed raw-token resource and proposal-domain identity, outside request timing.
use crate::{
    kernels::stream_verify_check::speculation::mode::Mode,
    packages::qwen3_8_27b::native_source::NativeModelSource,
};
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

pub(super) fn report(source: &mut NativeModelSource, mode: Mode) -> Result<serde_json::Value> {
    let tokenizer_sha256 = source.tokenizer_sha256()?;
    let (head, domain): (&str, Vec<u32>) = match mode {
        Mode::Off => ("full", (0..248_320).collect()),
        Mode::Mtp(_) => {
            let map = &source.native_mtp_views()?.proposal_tokens;
            let tokens = (0..map.len())
                .map(|row| {
                    map.target_id(row)
                        .map(|id| id.value())
                        .context("missing proposal row")
                })
                .collect::<Result<Vec<_>>>()?;
            ("optimized", tokens)
        }
    };
    Ok(serde_json::json!({
        "tokenizer_sha256": tokenizer_sha256,
        "head": head,
        "head_domain_sha256": domain_hash(&domain),
        "head_domain_rows": domain.len(),
        "head_domain_encoding": "sha256-of-row-ordered-target-u32-little-endian",
        "prompt_transform": "raw-ids-no-transform",
    }))
}

fn domain_hash(tokens: &[u32]) -> String {
    let mut digest = Sha256::new();
    for token in tokens {
        digest.update(token.to_le_bytes());
    }
    hex::encode(digest.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domain_hash_preserves_row_order_and_little_endian_width() {
        let expected = hex::encode(Sha256::digest([1, 0, 0, 0, 0, 1, 0, 0]));
        assert_eq!(domain_hash(&[1, 256]), expected);
        assert_ne!(domain_hash(&[256, 1]), expected);
        assert_ne!(domain_hash(&[1, 0, 256]), expected);
    }
}
