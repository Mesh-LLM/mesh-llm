//! NInfer-shaped GDN causal convolution for prefill: one thread per channel pair,
//! FP32 FMA taps and FP32 SiLU rounded once to BF16. Decode and short verify
//! forwards keep `causal_conv4_bf16`, whose BF16-rounded convolution feeds the
//! FP64-profile SiLU.

use super::ops::{Args, Enqueue, to_u32};
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_GDN_CONV_PREFILL_SCHEDULE";
pub(super) const KERNEL: &str = "causal_conv4_ninfer_prefill";
const THREADS: usize = 256;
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

    pub(super) fn admits(self, rows: usize, channels: usize) -> bool {
        self == Self::Ninfer && rows >= MIN_ROWS && channels.is_multiple_of(2)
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

/// Read the schedule and resolve the prefill conv kernel when it is selected.
pub(super) fn resolve<T>(get: impl Fn(&str) -> Result<T>) -> Result<(Schedule, Option<T>)> {
    let schedule = current()?;
    let function = (schedule == Schedule::Ninfer)
        .then(|| get(KERNEL))
        .transpose()?;
    Ok((schedule, function))
}

impl Enqueue<'_, '_, '_, '_> {
    /// Launch the prefill convolution when admitted; report whether it did.
    /// `[input, weight, history, next_history, output]` are BF16 buffers.
    pub(super) fn conv_prefill(
        &self,
        pointers: [u64; 5],
        rows: usize,
        channels: usize,
    ) -> Result<bool> {
        let Some(function) = &self.kernels.conv_prefill else {
            return Ok(false);
        };
        if !self.kernels.conv_prefill_schedule.admits(rows, channels) {
            return Ok(false);
        }
        let blocks = (channels / 2).div_ceil(THREADS) * rows;
        let args = Args::new()
            .ptrs(&pointers)
            .u32(to_u32(rows)?)
            .u32(to_u32(channels)?);
        self.launch(
            function,
            [to_u32(blocks)?, 1, 1],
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
    fn admits_prefill_rows_with_even_channels() {
        assert!(Schedule::Ninfer.admits(9, 10240));
        assert!(Schedule::Ninfer.admits(2048, 10240));
        assert!(!Schedule::Ninfer.admits(8, 10240));
        assert!(!Schedule::Ninfer.admits(512, 10241));
        assert!(!Schedule::Split.admits(512, 10240));
    }

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("split")).unwrap(), Schedule::Split);
        assert!(parse(Some("Ninfer")).is_err());
    }
}
