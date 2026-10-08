//! NInfer-shaped GDN gated RMSNorm for prefill: one warp per 128-wide row, FP32
//! arithmetic and FP32 SiLU rounded once to BF16. Decode and short verify forwards
//! keep `gdn_gated_rms_norm`, which rounds at the model's BF16 points and uses the
//! FP64-profile SiLU.

use super::ops::{Args, Enqueue, to_u32};
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_GDN_NORM_PREFILL_SCHEDULE";
pub(super) const KERNEL: &str = "gdn_gated_rms_norm_ninfer";
const THREADS: usize = 128;
const ROWS_PER_BLOCK: usize = THREADS / 32;
const WIDTH: usize = 128;
/// Same lower bound as the other NInfer prefill ports, so short verify forwards keep
/// the decode arithmetic.
const MIN_ROWS: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Split,
    Ninfer,
}

impl Schedule {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Ninfer => "ninfer",
        }
    }

    pub(super) fn admits(self, rows: usize, width: usize) -> bool {
        self == Self::Ninfer && rows >= MIN_ROWS && width == WIDTH
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("split") => Ok(Schedule::Split),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        Some(other) => bail!("{ENV} must be split or ninfer, got {other:?}"),
    }
}

pub(super) fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    SCHEDULE
        .get_or_init(|| match std::env::var(ENV) {
            Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
            Err(std::env::VarError::NotPresent) => parse(None).map_err(|e| e.to_string()),
            Err(error) => Err(error.to_string()),
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

/// Read the schedule and resolve the prefill gated norm kernel when it is selected.
pub(super) fn resolve<T>(get: impl Fn(&str) -> Result<T>) -> Result<(Schedule, Option<T>)> {
    let schedule = current()?;
    let function = (schedule == Schedule::Ninfer).then(|| get(KERNEL)).transpose()?;
    Ok((schedule, function))
}

impl Enqueue<'_, '_, '_, '_> {
    /// Launch the prefill gated norm when admitted; report whether it did.
    /// `[x, z, weight, output]` are BF16 buffers; `groups` is rows times value heads.
    pub(super) fn gated_norm_prefill(
        &self,
        pointers: [u64; 4],
        [rows, groups, width]: [usize; 3],
        epsilon: f32,
    ) -> Result<bool> {
        let Some(function) = &self.kernels.gated_norm_prefill else {
            return Ok(false);
        };
        if !self.kernels.gated_norm_prefill_schedule.admits(rows, width) {
            return Ok(false);
        }
        let args = Args::new()
            .ptrs(&pointers)
            .u32(to_u32(groups)?)
            .f32(epsilon);
        self.launch(
            function,
            [to_u32(groups.div_ceil(ROWS_PER_BLOCK))?, 1, 1],
            [to_u32(THREADS)?, 1, 1],
            args,
        )?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admits_prefill_rows_of_128_wide_heads() {
        assert!(Schedule::Ninfer.admits(9, 128));
        assert!(Schedule::Ninfer.admits(2048, 128));
        assert!(!Schedule::Ninfer.admits(8, 128));
        assert!(!Schedule::Ninfer.admits(512, 256));
        assert!(!Schedule::Split.admits(512, 128));
    }

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("split")).unwrap(), Schedule::Split);
        assert!(parse(Some("Ninfer")).is_err());
    }
}
