//! Private qcache contract/oracle. No dependency on candidate device arithmetic.
//! Registration and execution belong to the parent. CPU tests cannot certify PTX.
use crate::attention_online_reference as oracle;
pub use crate::attention_v2_reference::{HEAD_RELATIVE_L2, compare};
use anyhow::{Result, ensure};

#[path = "attention_verify_qcache/mapping.rs"]
pub mod mapping;
#[cfg(test)]
#[path = "attention_verify_qcache/oracle_tests.rs"]
mod oracle_tests;
#[path = "attention_verify_qcache/partials.rs"]
pub mod partials;
#[cfg(test)]
#[path = "attention_verify_qcache/tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug)]
pub enum Position {
    Value(u32),
    DeviceSnapshot(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct Launch {
    pub rows: usize,
    pub past: usize,
    pub capacity: usize,
    pub slots: usize,
    pub scale: f32,
}

impl Launch {
    /// Device admission, independent of the proposed host long-context selector.
    pub fn validate(self, position: Position, bases: [usize; 3]) -> Result<Self> {
        let past = match position {
            Position::Value(value) | Position::DeviceSnapshot(value) => usize::try_from(value)?,
        };
        ensure!(past == self.past && past > 0, "invalid position snapshot");
        ensure!((2..=8).contains(&self.rows), "qcache requires rows 2..8");
        ensure!((1..=262144).contains(&self.capacity), "invalid capacity");
        ensure!(
            past <= self.capacity && self.rows <= self.capacity - past,
            "interval exceeds capacity"
        );
        ensure!((1..=512).contains(&self.slots), "invalid slots");
        ensure!(
            self.slots >= 85.min((past + self.rows).div_ceil(16)),
            "insufficient conservative slots"
        );
        ensure!(self.scale.is_finite() && self.scale > 0.0, "invalid scale");
        ensure!(
            bases.iter().all(|base| base.is_multiple_of(16)),
            "BF16 base misaligned"
        );
        Ok(self)
    }

    pub const fn host_long_regime(self) -> bool {
        self.past >= 4096
    }

    pub fn interval(self, split: usize) -> Result<std::ops::Range<usize>> {
        self.validate(Position::Value(u32::try_from(self.past)?), [0; 3])?;
        ensure!(split < self.slots, "split outside workspace");
        let tiles = (self.past + self.rows).div_ceil(32);
        let active = tiles.min(self.slots);
        if split >= active {
            return Ok(0..0);
        }
        Ok(tiles * split / active * 32
            ..(tiles * (split + 1) / active * 32).min(self.past + self.rows))
    }
}

/// Complete logical FP64 attention with the unchanged v2 budgets and explicit scale.
pub fn run(q: &[u16], kv: (&[u16], &[u16]), launch: Launch) -> Result<oracle::Attention> {
    launch.validate(Position::Value(u32::try_from(launch.past)?), [0; 3])?;
    oracle::run(
        q,
        kv.0,
        kv.1,
        &oracle::Shape {
            rows: launch.rows,
            past: launch.past,
            capacity: launch.capacity,
            query_heads: 24,
            kv_heads: 4,
            width: 256,
            scale: launch.scale,
        },
    )
}
