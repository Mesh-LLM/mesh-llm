//! Inactive ordinary NVFP4 token-row candidates. No production dispatch.
use anyhow::{Result, ensure};

#[path = "../../reference/canonical_nvfp4_rows.rs"]
pub mod reference;

pub const THREADS: u32 = 256;
pub const SWIGLU: &str = "nvfp4_swiglu_a16_token_rows_k5120";
pub const SWIGLU_CONTROL: &str = "nvfp4_swiglu_a16_act_ninfer_silu_loads_first";
pub const DOWN: &str = "nvfp4_a16_linear_add_token_rows_k17408";
pub const DOWN_CONTROL: &str = "nvfp4_a16_linear_add_decode_k17408";
pub const SHARED_DOWN: [&str; 5] = [
    "nvfp4_down_shared_t1",
    "nvfp4_down_shared_t2",
    "nvfp4_down_shared_t3",
    "nvfp4_down_shared_t4",
    "nvfp4_down_shared_t5",
];
pub const SHARED_SWIGLU: [&str; 5] = [
    "nvfp4_swiglu_shared_t1",
    "nvfp4_swiglu_shared_t2",
    "nvfp4_swiglu_shared_t3",
    "nvfp4_swiglu_shared_t4",
    "nvfp4_swiglu_shared_t5",
];

/// Two-warps-per-channel T5 entries, index 0 SwiGLU and 1 down (`Operator as usize`).
pub const SHARED_SPLIT: [&str; 2] = ["nvfp4_swiglu_shared_split_t5", "nvfp4_down_shared_split_t5"];

/// `[n / (channels_per_cta / 2), 1, 1]`: each 256-thread CTA covers half as many
/// channels because two warps share every channel (SwiGLU) or channel pair (down).
pub fn shared_split_geometry(op: Operator, n: usize, tokens: usize) -> Result<[u32; 3]> {
    let [x, _, _] = geometry(op, n, tokens)?;
    Ok([x * 2, 1, 1])
}

pub fn shared_down_geometry(n: usize, tokens: usize) -> Result<[u32; 3]> {
    let [x, _, _] = geometry(Operator::DownAdd, n, tokens)?;
    Ok([x, 1, 1])
}

pub fn shared_swiglu_geometry(n: usize, tokens: usize) -> Result<[u32; 3]> {
    let [x, _, _] = geometry(Operator::SwiGlu, n, tokens)?;
    Ok([x, 1, 1])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operator {
    SwiGlu,
    DownAdd,
}

impl Operator {
    pub const fn width(self) -> usize {
        match self {
            Self::SwiGlu => 5120,
            Self::DownAdd => 17408,
        }
    }
    pub const fn channels_per_cta(self) -> usize {
        match self {
            Self::SwiGlu => 8,
            Self::DownAdd => 16,
        }
    }
    pub const fn symbols(self) -> [&'static str; 2] {
        match self {
            Self::SwiGlu => [SWIGLU_CONTROL, SWIGLU],
            Self::DownAdd => [DOWN_CONTROL, DOWN],
        }
    }
}

pub fn geometry(op: Operator, n: usize, tokens: usize) -> Result<[u32; 3]> {
    ensure!((1..=5).contains(&tokens), "requires 1..=5 tokens");
    let rows = op.channels_per_cta();
    ensure!(
        (rows..=32768).contains(&n) && n.is_multiple_of(rows),
        "invalid ordinary NVFP4 channel geometry"
    );
    Ok([u32::try_from(n / rows)?, u32::try_from(tokens)?, 1])
}

/// Parent registers this explicit operator check, never a decode/verify selector.
pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_nvfp4_rows_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("canonical NVFP4 rows check requires Linux CUDA");
    }
}

pub fn check_shared(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_nvfp4_rows_trial::run_shared(ptx, device, Operator::DownAdd);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("shared NVFP4 down check requires Linux CUDA")
    }
}

pub fn check_shared_swiglu(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_nvfp4_rows_trial::run_shared(ptx, device, Operator::SwiGlu);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("shared NVFP4 SwiGLU check requires Linux CUDA")
    }
}

/// Zero-tolerance M1 vs token-row vs shared check for one operator family.
pub fn check_verify_shared(ptx: &str, device: i32, op: Operator) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_nvfp4_rows_trial::run_three_way(ptx, device, op);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device, op);
        anyhow::bail!("verify shared NVFP4 exact check requires Linux CUDA")
    }
}

pub fn check_verify_shared_swiglu(ptx: &str, device: i32) -> Result<serde_json::Value> {
    check_verify_shared(ptx, device, Operator::SwiGlu)
}

pub fn check_verify_shared_down(ptx: &str, device: i32) -> Result<serde_json::Value> {
    check_verify_shared(ptx, device, Operator::DownAdd)
}

pub fn check_verify_shared_split(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_nvfp4_rows_trial::run_split(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("verify shared NVFP4 split exact check requires Linux CUDA")
    }
}

pub fn check_shared_rejected(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_nvfp4_rows_trial::check_rejected(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("shared NVFP4 guard check requires Linux CUDA")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_when_tokens_are_independent() {
        // Given the real ordinary operator dimensions.
        let shapes = [
            (Operator::SwiGlu, 17408, 2176),
            (Operator::DownAdd, 5120, 320),
        ];
        // When resolving every supported row count, then x geometry stays ordinary.
        for (op, n, x) in shapes {
            for t in 1..=5 {
                assert_eq!(geometry(op, n, t).unwrap(), [x, t as u32, 1]);
            }
        }
    }

    #[test]
    fn shared_down_uses_one_cta_per_channel_group_for_all_token_counts() {
        for tokens in 1..=5 {
            assert_eq!(shared_down_geometry(5120, tokens).unwrap(), [320, 1, 1]);
            assert_eq!(
                SHARED_DOWN[tokens - 1],
                format!("nvfp4_down_shared_t{tokens}")
            );
        }
        assert!(shared_down_geometry(5120, 0).is_err());
        assert!(shared_down_geometry(5120, 6).is_err());
        assert!(shared_down_geometry(5121, 4).is_err());
    }

    #[test]
    fn geometry_when_contract_is_violated() {
        // Given unsupported channel multiples and token counts.
        let invalid = [
            (Operator::SwiGlu, 9, 1),
            (Operator::DownAdd, 24, 1),
            (Operator::SwiGlu, 0, 1),
            (Operator::DownAdd, 32784, 1),
            (Operator::SwiGlu, 8, 0),
            (Operator::DownAdd, 16, 6),
        ];
        // When resolving the ABI, then reject rather than silently fall back.
        assert!(
            invalid
                .into_iter()
                .all(|(op, n, t)| geometry(op, n, t).is_err())
        );
    }

    #[test]
    fn split_entries_double_the_channel_ctas_and_keep_one_token_row() {
        assert_eq!(
            shared_split_geometry(Operator::SwiGlu, 17408, 5).unwrap(),
            [4352, 1, 1]
        );
        assert_eq!(
            shared_split_geometry(Operator::DownAdd, 5120, 4).unwrap(),
            [640, 1, 1]
        );
        assert_eq!(
            SHARED_SPLIT[Operator::SwiGlu as usize],
            "nvfp4_swiglu_shared_split_t5"
        );
        assert_eq!(
            SHARED_SPLIT[Operator::DownAdd as usize],
            "nvfp4_down_shared_split_t5"
        );
        assert!(shared_split_geometry(Operator::DownAdd, 5121, 4).is_err());
        assert!(shared_split_geometry(Operator::SwiGlu, 17408, 6).is_err());
    }

    #[test]
    fn shared_swiglu_keeps_token_chains_inside_each_channel_cta() {
        // Given named capacities, when planning shared execution, then no token grid remains.
        for tokens in 1..=5 {
            assert_eq!(shared_swiglu_geometry(17408, tokens).unwrap(), [2176, 1, 1]);
            assert_eq!(
                SHARED_SWIGLU[tokens - 1],
                format!("nvfp4_swiglu_shared_t{tokens}")
            );
        }
        assert!(shared_swiglu_geometry(17408, 0).is_err());
        assert!(shared_swiglu_geometry(17408, 6).is_err());
        assert!(shared_swiglu_geometry(17409, 4).is_err());
    }
}
