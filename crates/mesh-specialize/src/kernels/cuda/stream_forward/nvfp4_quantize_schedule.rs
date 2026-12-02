//! NVFP4 activation quantize schedule.
//!
//! `ninfer` (default) runs `nvfp4_quantize_ninfer`, NInfer's one-thread-per-group
//! layout with vector loads; `warp` keeps `nvfp4_quantize_bf16`, one warp per
//! group. Both write identical codes, scales and effective scales.
//!
//! E-1: `MESH_SPECIALIZE_NVFP4_QUANTIZE_PACKED=off|on` (unset = on since 2026-11-14:
//! prefill -0.86% at 8K, tokens identical) swaps the `ninfer` entry for
//! `nvfp4_quantize_ninfer_packed` (hardware `cvt.rn.satfinite.e2m1x2`, same code, scale and
//! effective bytes) and lets A4/TMA consumers, which never read the FP32 effective plane,
//! skip it (`nvfp4_quantize_codes`). It also selects the packed fused norm epilogue at
//! every fused row count. `off` restores the software encoder and the effective plane.

use super::super::driver::{Function, Module};
use super::ops::{Args, Enqueue, to_u32};
use anyhow::{Context as _, Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NVFP4_QUANTIZE_SCHEDULE";
pub(super) const KERNEL: &str = "nvfp4_quantize_ninfer";
const THREADS: usize = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Schedule {
    Warp,
    Ninfer,
}

impl Schedule {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Warp => "warp",
            Self::Ninfer => "ninfer",
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        Some("warp") => Ok(Schedule::Warp),
        Some(other) => bail!("{ENV} must be ninfer or warp, got {other:?}"),
    }
}

pub(super) fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    SCHEDULE
        .get_or_init(|| match std::env::var(ENV) {
            Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
            Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
            Err(error) => Err(error.to_string()),
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

pub(super) const WARP_KERNEL: &str = "nvfp4_quantize_bf16";
pub(super) const PACKED_ENV: &str = "MESH_SPECIALIZE_NVFP4_QUANTIZE_PACKED";
pub(super) const PACKED_KERNEL: &str = "nvfp4_quantize_ninfer_packed";

fn parse_packed(value: Option<&std::ffi::OsStr>) -> Result<bool> {
    match value.map(std::ffi::OsStr::to_str) {
        Some(Some("off")) => Ok(false),
        None | Some(Some("on")) => Ok(true),
        Some(other) => bail!("{PACKED_ENV} must be off or on, got {other:?}"),
    }
}

/// Process-fixed E-1 selection; a malformed value fails every resolution.
pub(super) fn packed() -> Result<bool> {
    static PACKED: OnceLock<Result<bool, String>> = OnceLock::new();
    PACKED
        .get_or_init(|| {
            parse_packed(std::env::var_os(PACKED_ENV).as_deref()).map_err(|e| e.to_string())
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

/// The warp quantizer plus the NInfer one when the schedule selects it.
pub(super) struct Kernels<'m, 'ctx> {
    pub(super) warp: Function<'m, 'ctx>,
    pub(super) ninfer: Option<Function<'m, 'ctx>>,
    /// `Some` under `PACKED_ENV=on` (default) with the `ninfer` schedule.
    pub(super) packed: Option<Function<'m, 'ctx>>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Self> {
        let get = |name: &str| {
            module
                .function(name)
                .with_context(|| format!("resolve NVFP4 quantize kernel {name}"))
        };
        let ninfer = current()? == Schedule::Ninfer;
        let packed = packed()?;
        Ok(Self {
            warp: get(WARP_KERNEL)?,
            ninfer: ninfer.then(|| get(KERNEL)).transpose()?,
            packed: (ninfer && packed).then(|| get(PACKED_KERNEL)).transpose()?,
        })
    }
}

impl Enqueue<'_, '_, '_, '_> {
    /// Quantize `rows x width` BF16 activations into NVFP4 codes, scales and
    /// effective scales.
    pub(super) fn nvfp4_quantize(
        &self,
        [input, codes, scales, effective]: [u64; 4],
        rows: usize,
        width: usize,
        input_scale: f32,
    ) -> Result<()> {
        if self.prefill
            && !self.canonical
            && matches!(width, 5120 | 6144 | 17408)
            && input.is_multiple_of(16)
            && codes.is_multiple_of(8)
            && let Some(k) = self
                .kernels
                .ninfer_quant
                .as_ref()
                .and_then(|k| k.full.as_ref())
        {
            return self.ninfer_nvfp4_quantize(
                k,
                [input, codes, scales, effective],
                rows * width / 16,
                input_scale,
            );
        }
        let groups = rows * width / 16;
        let args = Args::new()
            .ptrs(&[input, codes, scales, effective])
            .u32(to_u32(rows)?)
            .u32(to_u32(width)?)
            .f32(input_scale);
        let kernels = &self.kernels.nvfp4_quantize;
        match kernels.packed.as_ref().or(kernels.ninfer.as_ref()) {
            Some(function) if input % 16 == 0 && codes % 8 == 0 => self.launch(
                function,
                [to_u32(groups.div_ceil(THREADS))?, 1, 1],
                [to_u32(THREADS)?, 1, 1],
                args,
            ),
            _ => self.launch(
                &self.kernels.nvfp4_quantize.warp,
                [to_u32(groups)?, 1, 1],
                [32, 1, 1],
                args,
            ),
        }
    }

    /// As `nvfp4_quantize` for a consumer that reads only codes and scales (A4/TMA):
    /// under E-1 the packed entry skips the effective plane, otherwise it is written.
    pub(super) fn nvfp4_quantize_codes(
        &self,
        [input, codes, scales, effective]: [u64; 4],
        rows: usize,
        width: usize,
        input_scale: f32,
    ) -> Result<()> {
        let packed =
            self.kernels.nvfp4_quantize.packed.is_some() && input % 16 == 0 && codes % 8 == 0;
        let effective = if packed { 0 } else { effective };
        self.nvfp4_quantize([input, codes, scales, effective], rows, width, input_scale)
    }
}

#[cfg(test)]
mod tests {
    use super::{Schedule, parse, parse_packed};

    #[test]
    fn packed_defaults_on_and_rejects_junk() {
        use std::ffi::OsStr;
        assert!(parse_packed(None).unwrap());
        assert!(!parse_packed(Some(OsStr::new("off"))).unwrap());
        assert!(parse_packed(Some(OsStr::new("on"))).unwrap());
        for junk in ["", "ON", "1", "packed"] {
            assert!(parse_packed(Some(OsStr::new(junk))).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("warp")).unwrap(), Schedule::Warp);
        assert!(parse(Some("Ninfer")).is_err());
    }
}
