//! Inactive operator API, with explicit ordinary arithmetic policy and no dispatch.
use anyhow::{Result, ensure};

#[path = "../../reference/canonical_fp8_add_rows.rs"]
pub mod reference;

pub const THREADS: u32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Dynamic,
    Static6144,
    Static17408,
}

impl Policy {
    pub const fn symbols(self) -> [&'static str; 2] {
        match self {
            Self::Dynamic => ["fp8_a16_linear_add_decode", "fp8_a16_add_token_rows"],
            Self::Static6144 => [
                "fp8_a16_linear_add_decode_k6144",
                "fp8_a16_add_token_rows_k6144",
            ],
            Self::Static17408 => [
                "fp8_a16_linear_add_decode_k17408",
                "fp8_a16_add_token_rows_k17408",
            ],
        }
    }
}

/// Shared-weight entries, index 0 K6144 and 1 K17408.
pub const SHARED: [&str; 2] = [
    "fp8_a16_add_shared_tokens_k6144",
    "fp8_a16_add_shared_tokens_k17408",
];

pub fn geometry(n: usize, k: usize, tokens: usize, policy: Policy) -> Result<[u32; 3]> {
    ensure!(
        n > 0 && k > 0 && k.is_multiple_of(256),
        "requires N>0, K>0, K%256=0"
    );
    ensure!((1..=5).contains(&tokens), "requires T=1..5");
    let static_k = match policy {
        Policy::Dynamic => None,
        Policy::Static6144 => Some(6144),
        Policy::Static17408 => Some(17408),
    };
    if let Some(expected) = static_k {
        ensure!(
            k == expected && n.is_multiple_of(16),
            "static policy shape mismatch"
        );
    }
    u32::try_from(k)?;
    Ok([u32::try_from(n)?.div_ceil(16), u32::try_from(tokens)?, 1])
}

/// Parent registration calls this explicitly; it does not read runtime selectors.
pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_fp8_add_rows_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("canonical FP8 add requires Linux CUDA");
    }
}

/// Zero-tolerance M1 vs token-row vs shared check, both static K entries.
pub fn check_shared(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_fp8_add_rows_trial::run_shared(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("verify shared FP8 add exact check requires Linux CUDA");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_when_static_shape_is_not_admitted() {
        // Given a tail and a mismatched K, when resolved, then neither falls back.
        assert!(geometry(17, 6144, 5, Policy::Static6144).is_err());
        assert!(geometry(16, 5120, 1, Policy::Static6144).is_err());
        assert_eq!(geometry(17, 256, 5, Policy::Dynamic).unwrap(), [2, 5, 1]);
        assert!(geometry(16, 256, 6, Policy::Dynamic).is_err());
        assert!(geometry(0, 256, 1, Policy::Dynamic).is_err());
        assert!(geometry(16, 257, 1, Policy::Dynamic).is_err());
    }
}
