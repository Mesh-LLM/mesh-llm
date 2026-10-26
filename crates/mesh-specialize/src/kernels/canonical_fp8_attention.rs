//! Inactive canonical grouped-FP8 attention geometry. No environment or dispatch hook.
use anyhow::Result;
#[cfg(any(test, target_os = "linux"))]
use anyhow::ensure;

#[cfg(target_os = "linux")]
pub(crate) const ENTRIES: [&str; 2] = [
    "fp8_kv_grouped_mma_canonical",
    "fp8_kv_grouped_mma_canonical_position",
];
#[cfg(target_os = "linux")]
pub(crate) const SHARED_BYTES: u32 = 40_320;
#[cfg(target_os = "linux")]
pub(crate) const THREADS: u32 = 256;
#[cfg(any(test, target_os = "linux"))]
pub(crate) const RECORD: usize = 258;
#[cfg(target_os = "linux")]
pub(crate) const QUERY_ROW: usize = 24 * 256;

pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_fp8_attention_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("canonical FP8 attention check requires Linux CUDA");
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg(any(test, target_os = "linux"))]
pub(crate) struct Plan {
    pub rows: usize,
    pub past: usize,
    pub capacity: usize,
    pub slots: usize,
}

#[cfg(any(test, target_os = "linux"))]
impl Plan {
    /// `slots` is frozen by the ordinary session, not chosen from batch length.
    pub(crate) fn new(rows: usize, past: usize, capacity: usize, slots: usize) -> Result<Self> {
        ensure!(
            (1..=5).contains(&rows),
            "canonical attention requires T=1..5"
        );
        ensure!((1..=262_144).contains(&capacity), "invalid cache capacity");
        ensure!(
            past <= capacity && rows <= capacity - past,
            "invalid causal interval"
        );
        ensure!((1..=512).contains(&slots), "invalid frozen slot stride");
        Ok(Self {
            rows,
            past,
            capacity,
            slots,
        })
    }

    pub(crate) fn active(self, token: usize) -> usize {
        (self.past + token + 1)
            .div_ceil(128)
            .min(85)
            .min(self.slots)
    }

    pub(crate) fn partial_floats(self) -> usize {
        self.rows * 24 * self.slots * RECORD
    }

    pub(crate) fn grid(self) -> Result<[u32; 3]> {
        Ok([4, u32::try_from(self.slots)?, u32::try_from(self.rows)?])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_changes_per_query_when_crossing_ordinary_boundary() {
        // Given a window crossing 128, when planned, then only later rows gain a split.
        let plan = Plan::new(5, 126, 160, 9).unwrap();
        assert_eq!(
            (0..5).map(|r| plan.active(r)).collect::<Vec<_>>(),
            [1, 1, 2, 2, 2]
        );
        assert_eq!(plan.grid().unwrap(), [4, 9, 5]);
        assert_eq!(plan.capacity, 160);
        assert_eq!(plan.partial_floats(), 5 * 24 * 9 * 258);
    }

    #[test]
    fn partition_caps_when_length_or_frozen_slots_limit_splits() {
        // Given lengths around the cap, when planned, then retain the ordinary min rule.
        for (past, slots, expected) in [
            (10751, 512, 84),
            (10752, 512, 85),
            (10880, 512, 85),
            (32767, 7, 7),
        ] {
            assert_eq!(
                Plan::new(1, past, 40000, slots).unwrap().active(0),
                expected
            );
        }
    }

    #[test]
    fn admission_rejects_when_rows_or_storage_are_invalid() {
        // Given invalid intervals and strides, when parsed, then reject without fallback.
        for args in [
            (0, 0, 16, 1),
            (6, 0, 16, 1),
            (5, 12, 16, 1),
            (1, usize::MAX, 16, 1),
            (1, 0, 262145, 1),
            (1, 0, 16, 0),
            (1, 0, 16, 513),
        ] {
            assert!(Plan::new(args.0, args.1, args.2, args.3).is_err());
        }
    }
}
