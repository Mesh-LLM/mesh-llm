//! Inactive ordinary-M1 row-lift candidate. No runtime selector or dispatch is installed.
use anyhow::{Result, ensure};

#[path = "../../reference/canonical_fp8_rows.rs"]
pub mod reference;

pub const KERNEL: &str = "fp8_a16_token_rows";
pub const SHARED_KERNEL: &str = "fp8_a16_shared_tokens";
pub const SHARED_KERNEL_R80: &str = "fp8_a16_shared_tokens_r80";
pub const CONTROL: &str = "fp8_a16_decode";
pub const THREADS: u32 = 256;

/// Validate the candidate ABI before any allocation or launch.
pub fn geometry(n: usize, k: usize, tokens: usize) -> Result<[u32; 3]> {
    ensure!(
        n > 0 && k > 0 && k.is_multiple_of(256),
        "requires N>0 and K a positive multiple of 256"
    );
    ensure!((1..=5).contains(&tokens), "requires 1..=5 tokens");
    let n32 = u32::try_from(n)?;
    u32::try_from(k)?;
    Ok([n32.div_ceil(16), u32::try_from(tokens)?, 1])
}

/// Explicit operator check only. Parent-owned registration must opt into calling this.
pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_fp8_rows_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("canonical FP8 row check requires Linux CUDA");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_when_channel_tail_and_token_rows_are_present() {
        // Given a partial final channel CTA and five independent token rows.
        let shape = (17, 5120, 5);
        // When the launch geometry is resolved.
        let grid = geometry(shape.0, shape.1, shape.2).unwrap();
        // Then token concurrency does not alter ordinary block geometry.
        assert_eq!(grid, [2, 5, 1]);
        assert_eq!(THREADS, 256);
    }

    #[test]
    fn geometry_when_dimensions_violate_the_ordinary_contract() {
        // Given unsupported widths, row counts, and an empty output.
        let invalid = [
            (0, 256, 1),
            (1, 0, 1),
            (1, 257, 1),
            (1, 256, 0),
            (1, 256, 6),
        ];
        // When each launch is resolved, then none is silently redirected.
        assert!(
            invalid
                .into_iter()
                .all(|(n, k, t)| geometry(n, k, t).is_err())
        );
    }
}
