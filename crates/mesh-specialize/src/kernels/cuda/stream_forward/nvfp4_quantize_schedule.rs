//! NVFP4 activation quantize schedule.
//!
//! `ninfer` (default) runs `nvfp4_quantize_ninfer`, NInfer's one-thread-per-group
//! layout with vector loads; `warp` keeps `nvfp4_quantize_bf16`, one warp per
//! group. Both write identical codes, scales and effective scales.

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
            Err(std::env::VarError::NotPresent) => {
                parse(None).map_err(|error| error.to_string())
            }
            Err(error) => Err(error.to_string()),
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

pub(super) const WARP_KERNEL: &str = "nvfp4_quantize_bf16";

/// The warp quantizer plus the NInfer one when the schedule selects it.
pub(super) struct Kernels<'m, 'ctx> {
    pub(super) warp: Function<'m, 'ctx>,
    pub(super) ninfer: Option<Function<'m, 'ctx>>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Self> {
        let get = |name: &str| {
            module
                .function(name)
                .with_context(|| format!("resolve NVFP4 quantize kernel {name}"))
        };
        Ok(Self {
            warp: get(WARP_KERNEL)?,
            ninfer: (current()? == Schedule::Ninfer)
                .then(|| get(KERNEL))
                .transpose()?,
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
        let groups = rows * width / 16;
        let args = Args::new()
            .ptrs(&[input, codes, scales, effective])
            .u32(to_u32(rows)?)
            .u32(to_u32(width)?)
            .f32(input_scale);
        match &self.kernels.nvfp4_quantize.ninfer {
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
}

#[cfg(test)]
mod tests {
    use super::{Schedule, parse};

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("warp")).unwrap(), Schedule::Warp);
        assert!(parse(Some("Ninfer")).is_err());
    }
}
