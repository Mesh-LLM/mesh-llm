//! Inactive canonical epilogue contract. No selector or runtime registration.
use anyhow::{Result, ensure};

pub const KERNEL: &str = "gdn_canonical_conv";
pub const BLOCK: usize = 64;

pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_gdn_conv_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("canonical GDN convolution requires Linux CUDA");
    }
}

/// Validate the bounded shape and return its one-dimensional CTA count.
pub fn grid(rows: usize, channels: usize) -> Result<u32> {
    ensure!((1..=5).contains(&rows), "canonical GDN requires T1..5");
    ensure!(
        (1..=32768).contains(&channels),
        "canonical GDN channels outside 1..32768"
    );
    Ok(u32::try_from(channels.div_ceil(BLOCK))?)
}

#[cfg(any(test, target_os = "linux"))]
#[path = "../../reference/canonical_gdn_conv.rs"]
pub(crate) mod reference;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_covers_partial_channel_blocks_and_rejects_unsupported_shapes() {
        // Given bounded rows and channel tails, when planning, then cover every channel.
        for rows in 1..=5 {
            for (channels, blocks) in [(1, 1), (64, 1), (65, 2), (32768, 512)] {
                assert_eq!(grid(rows, channels).unwrap(), blocks);
            }
        }
        for (rows, channels) in [(0, 64), (6, 64), (1, 0), (1, 32769)] {
            assert!(grid(rows, channels).is_err());
        }
    }
}
