//! NInfer-shaped GDN gated RMSNorm for prefill: one warp per 128-wide row, FP32
//! arithmetic and FP32 SiLU rounded once to BF16. Decode and short verify forwards
//! keep `gdn_gated_rms_norm`, which rounds at the model's BF16 points and uses the
//! FP64-profile SiLU.
//!
//! `MESH_SPECIALIZE_GATED_RMSNORM=on` (default since 2026-10-11; `off` restores the
//! legacy kernel) also routes decode and verify
//! forwards (1..=8 rows) through `gdn_gated_rms_norm_ninfer`: 12 CTAs of 128 threads
//! instead of 48 CTAs of 256 per GDN layer. This changes arithmetic (one BF16 rounding,
//! FP32 SiLU, `rsqrt.approx`) and is not bit-identical to the decode control, so it
//! needs the decode-mode quality gate before any default change. Decode and verify
//! switch together, so MTP verify stays equal to ordinary greedy decode.

use super::ops::{Args, Enqueue, to_u32};
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_GDN_NORM_PREFILL_SCHEDULE";
pub(super) const DECODE_ENV: &str = "MESH_SPECIALIZE_GATED_RMSNORM";
pub(super) const KERNEL: &str = "gdn_gated_rms_norm_ninfer";
const THREADS: usize = 128;
const ROWS_PER_BLOCK: usize = THREADS / 32;
const WIDTH: usize = 128;
/// Same lower bound as the other NInfer prefill ports, so short verify forwards keep
/// the decode arithmetic.
const MIN_ROWS: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Prefill {
    Split,
    Ninfer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Schedule {
    prefill: Prefill,
    decode: bool,
}

impl Schedule {
    pub(super) const fn name(self) -> &'static str {
        match self.prefill {
            Prefill::Split => "split",
            Prefill::Ninfer => "ninfer",
        }
    }

    pub(super) const fn decode_enabled(self) -> bool {
        self.decode
    }

    const fn needs_kernel(self) -> bool {
        self.decode || matches!(self.prefill, Prefill::Ninfer)
    }

    pub(super) fn admits(self, rows: usize, width: usize) -> bool {
        let prefill = matches!(self.prefill, Prefill::Ninfer) && rows >= MIN_ROWS;
        let decode = self.decode && (1..MIN_ROWS).contains(&rows);
        width == WIDTH && (prefill || decode)
    }
}

fn parse(value: Option<&str>) -> Result<Prefill> {
    match value {
        Some("split") => Ok(Prefill::Split),
        None | Some("ninfer") => Ok(Prefill::Ninfer),
        Some(other) => bail!("{ENV} must be split or ninfer, got {other:?}"),
    }
}

fn parse_decode(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{DECODE_ENV} must be on or off, got {other:?}"),
    }
}

fn read(name: &str) -> Result<Option<String>, String> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

pub(super) fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    SCHEDULE
        .get_or_init(|| {
            let prefill = parse(read(ENV)?.as_deref()).map_err(|e| e.to_string())?;
            let decode = parse_decode(read(DECODE_ENV)?.as_deref()).map_err(|e| e.to_string())?;
            Ok(Schedule { prefill, decode })
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

/// Read the schedule and resolve the NInfer gated norm kernel when any path selects it.
pub(super) fn resolve<T>(get: impl Fn(&str) -> Result<T>) -> Result<(Schedule, Option<T>)> {
    let schedule = current()?;
    let function = schedule.needs_kernel().then(|| get(KERNEL)).transpose()?;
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
        let small = self.small();
        self.launch(
            small.map_or(function, |k| &k.norm),
            [
                to_u32(groups.div_ceil(if small.is_some() { 8 } else { ROWS_PER_BLOCK }))?,
                1,
                1,
            ],
            [to_u32(if small.is_some() { 256 } else { THREADS })?, 1, 1],
            args,
        )?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn schedule(prefill: Prefill, decode: bool) -> Schedule {
        Schedule { prefill, decode }
    }

    #[test]
    fn admits_prefill_rows_of_128_wide_heads() {
        let ninfer = schedule(Prefill::Ninfer, false);
        assert!(ninfer.admits(9, 128));
        assert!(ninfer.admits(2048, 128));
        assert!(!ninfer.admits(8, 128));
        assert!(!ninfer.admits(1, 128));
        assert!(!ninfer.admits(512, 256));
        assert!(!schedule(Prefill::Split, false).admits(512, 128));
    }

    #[test]
    fn decode_switch_admits_decode_and_verify_rows_only() {
        let decode = schedule(Prefill::Split, true);
        assert!(decode.admits(1, 128));
        assert!(decode.admits(8, 128));
        assert!(!decode.admits(9, 128));
        assert!(!decode.admits(1, 256));
        assert!(decode.needs_kernel());
        assert!(!schedule(Prefill::Split, false).needs_kernel());
    }

    #[test]
    fn defaults_to_ninfer_prefill_and_decode_on() {
        assert_eq!(parse(None).unwrap(), Prefill::Ninfer);
        assert_eq!(parse(Some("split")).unwrap(), Prefill::Split);
        assert!(parse(Some("Ninfer")).is_err());
        assert!(parse_decode(None).unwrap());
        assert!(!parse_decode(Some("off")).unwrap());
        assert!(parse_decode(Some("1")).is_err());
    }
}
