//! Inactive canonical grouped-BF16 attention geometry. No environment or dispatch hook.
use anyhow::Result;
#[cfg(any(test, target_os = "linux"))]
use anyhow::ensure;

#[cfg(target_os = "linux")]
pub(crate) const ENTRIES: [&str; 2] = [
    "attention_split_canonical_bf16_v2",
    "attention_split_canonical_bf16_v2_position",
];
/// Exact shared-cache entries (by value, device position), grid `[4, slots, 1]`.
#[cfg(target_os = "linux")]
pub(crate) const SHARED_ENTRIES: [&str; 2] = [
    "attention_split_shared_bf16_v2",
    "attention_split_shared_bf16_v2_position",
];
#[cfg(target_os = "linux")]
pub(crate) const SHARED_BYTES: u32 = 0;
#[cfg(target_os = "linux")]
pub(crate) const THREADS: u32 = 192;
#[cfg(any(test, target_os = "linux"))]
pub(crate) const RECORD: usize = 258;
#[cfg(target_os = "linux")]
pub(crate) const QUERY_ROW: usize = 24 * 256;

pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_bf16_attention_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("canonical BF16 attention check requires Linux CUDA");
    }
}

/// Zero-tolerance M1 vs canonical lift vs shared-cache check of every partial record.
pub fn check_shared(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_bf16_attention_trial::run_shared(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("verify shared BF16 attention check requires Linux CUDA");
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
        ensure!(
            (1..=85).contains(&slots),
            "invalid ordinary BF16 frozen slot stride"
        );
        Ok(Self {
            rows,
            past,
            capacity,
            slots,
        })
    }

    pub(crate) fn active(self, token: usize) -> usize {
        (self.past + token + 1).div_ceil(32).min(self.slots)
    }

    pub(crate) fn partial_floats(self) -> usize {
        self.rows * 24 * self.slots * RECORD
    }

    pub(crate) fn grid(self) -> Result<[u32; 3]> {
        Ok([4, u32::try_from(self.slots)?, u32::try_from(self.rows)?])
    }

    /// The shared-cache entry stages K/V once per (head, split) for all rows.
    pub(crate) fn shared_grid(self) -> Result<[u32; 3]> {
        Ok([4, u32::try_from(self.slots)?, 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_partition_matches_when_ordinary_replay_plan_is_frozen() {
        use crate::kernels::decode_attention_plan::{Kernel, Plan as Ordinary, ReplayInterval};
        // Given one frozen ordinary interval, when lifted, then all rows keep its policy.
        for capacity in [16, 65, 2048, 8192, 32768] {
            let ordinary = Ordinary::new(
                Kernel::V2,
                ReplayInterval {
                    past: 0,
                    capacity,
                    max_length: capacity,
                },
            )
            .unwrap();
            let slots = ordinary.launch_plan().split_slots;
            let lift = Plan::new(5, capacity - 5, capacity, slots).unwrap();
            for token in 0..5 {
                assert_eq!(
                    lift.active(token),
                    ordinary.active_splits(lift.past + token).unwrap()
                );
            }
        }
    }

    #[test]
    fn partition_changes_per_query_when_crossing_ordinary_boundary() {
        // Given a window crossing 32, when planned, then only later rows gain a split.
        let plan = Plan::new(5, 30, 64, 9).unwrap();
        assert_eq!(
            (0..5).map(|r| plan.active(r)).collect::<Vec<_>>(),
            [1, 1, 2, 2, 2]
        );
        assert_eq!(plan.grid().unwrap(), [4, 9, 5]);
        assert_eq!(plan.shared_grid().unwrap(), [4, 9, 1]);
        assert_eq!(plan.capacity, 64);
        assert_eq!(plan.partial_floats(), 5 * 24 * 9 * 258);
    }

    #[test]
    fn partition_caps_when_length_or_frozen_slots_limit_splits() {
        // Given lengths around the cap, when planned, then retain the ordinary min rule.
        for (past, slots, expected) in [
            (2687, 85, 84),
            (2688, 85, 85),
            (2720, 85, 85),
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
            (1, 0, 16, 86),
        ] {
            assert!(Plan::new(args.0, args.1, args.2, args.3).is_err());
        }
    }
}
