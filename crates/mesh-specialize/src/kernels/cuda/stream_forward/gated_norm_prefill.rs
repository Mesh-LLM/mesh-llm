//! NInfer-shaped GDN gated RMSNorm for prefill: one warp per 128-wide row, FP32
//! arithmetic and FP32 SiLU rounded once to BF16. Prefill uses eight warps per
//! CTA by default; `ninfer-4warp` selects the previous launch geometry.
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
const KERNEL_4WARP: &str = "gdn_gated_rms_norm_ninfer";
const KERNEL_8WARP: &str = "gdn_gated_rms_norm_ninfer_rows";
const WIDTH: usize = 128;
/// Same lower bound as the other NInfer prefill ports, so short verify forwards keep
/// the decode arithmetic.
const MIN_ROWS: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Prefill {
    Split,
    Ninfer,
    Ninfer4Warp,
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
            Prefill::Ninfer4Warp => "ninfer-4warp",
        }
    }

    pub(super) const fn decode_enabled(self) -> bool {
        self.decode
    }

    pub(super) const fn prefill_kernel(self) -> Option<&'static str> {
        match self.prefill {
            Prefill::Split => None,
            Prefill::Ninfer => Some(KERNEL_8WARP),
            Prefill::Ninfer4Warp => Some(KERNEL_4WARP),
        }
    }

    const fn needs_four_warps(self) -> bool {
        self.decode || matches!(self.prefill, Prefill::Ninfer4Warp)
    }

    pub(super) fn admits(self, rows: usize, width: usize) -> bool {
        let prefill = self.prefill_kernel().is_some() && rows >= MIN_ROWS;
        let decode = self.decode && (1..MIN_ROWS).contains(&rows);
        width == WIDTH && (prefill || decode)
    }
}

fn parse(value: Option<&str>) -> Result<Prefill> {
    match value {
        Some("split") => Ok(Prefill::Split),
        None | Some("ninfer") => Ok(Prefill::Ninfer),
        Some("ninfer-4warp") => Ok(Prefill::Ninfer4Warp),
        Some(other) => bail!("{ENV} must be split, ninfer, or ninfer-4warp, got {other:?}"),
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

/// Resolve the gated norm entries selected by the prefill and decode schedules.
pub(super) fn resolve<T>(get: impl Fn(&str) -> Result<T>) -> Result<(Schedule, [Option<T>; 2])> {
    let schedule = current()?;
    let four = schedule
        .needs_four_warps()
        .then(|| get(KERNEL_4WARP))
        .transpose()?;
    let eight = matches!(schedule.prefill, Prefill::Ninfer)
        .then(|| get(KERNEL_8WARP))
        .transpose()?;
    Ok((schedule, [four, eight]))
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
        let schedule = self.kernels.gated_norm_prefill_schedule;
        if !schedule.admits(rows, width) {
            return Ok(false);
        }
        let (function, threads) = if rows >= MIN_ROWS && matches!(schedule.prefill, Prefill::Ninfer)
        {
            (&self.kernels.gated_norm_eight_warps, 256)
        } else {
            (&self.kernels.gated_norm_four_warps, 128)
        };
        let function = function
            .as_ref()
            .ok_or_else(|| anyhow!("selected gated norm kernel was not resolved"))?;
        let args = Args::new()
            .ptrs(&pointers)
            .u32(to_u32(groups)?)
            .f32(epsilon);
        self.launch(
            function,
            [to_u32(groups.div_ceil(threads / 32))?, 1, 1],
            [to_u32(threads)?, 1, 1],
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
        assert!(decode.needs_four_warps());
        assert!(!schedule(Prefill::Split, false).needs_four_warps());
    }

    #[test]
    fn defaults_to_ninfer_prefill_and_decode_on() {
        assert_eq!(
            schedule(parse(None).unwrap(), true).prefill_kernel(),
            Some(KERNEL_8WARP)
        );
        assert_eq!(parse(Some("split")).unwrap(), Prefill::Split);
        let control = schedule(parse(Some("ninfer-4warp")).unwrap(), false);
        assert_eq!(control.prefill_kernel(), Some(KERNEL_4WARP));
        assert!(control.admits(2048, 128));
        assert!(parse(Some("Ninfer")).is_err());
        assert!(parse_decode(None).unwrap());
        assert!(!parse_decode(Some("off")).unwrap());
        assert!(parse_decode(Some("1")).is_err());
    }
}
