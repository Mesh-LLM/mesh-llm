//! Tensor-map (TMA) form of the fused FP8 A8 SwiGLU prefill (`fp8_a8_swiglu_prefill`).
//!
//! `MESH_SPECIALIZE_FP8_SWIGLU_TMA=on` (default `off`) launches
//! `fp8_a8_swiglu_prefill_tma` wherever the `ninfer` SwiGLU schedule is admitted. The
//! kernel keeps that tile, K order and epilogue and replaces only the cp.async staging
//! with three TMA stages, so outputs are expected to be bit-identical. Unmeasured until
//! `KNOWLEDGE/findings/fp8-swiglu-tma-20261012.md` is filled in.
//!
//! `MESH_SPECIALIZE_FP8_SWIGLU_MMA=mxf8` (default; `legacy` opts out) loads
//! `fp8_a8_swiglu_prefill_tma_mxf8` instead: the same kernel issuing the block-scaled
//! `kind::mxf8f6f4` MMA at unit UE8M0 scales, as `MESH_SPECIALIZE_FP8_MMA` already does for
//! the projections. The same switch selects `fp8_a8_swiglu_prefill_mxf8` on the default
//! cp.async path (`fp8_swiglu_prefill::kernel`).
//!
//! Maps are encoded on first use per (address, rows, width, box rows) and cached;
//! prefill forwards run eagerly, never under graph capture.

use super::super::driver::{
    Buffer, Context, Function, Module,
    graph::tensor_map::{Promotion, Swizzle, Tiled2d},
};
use super::fp8_swiglu_prefill::Schedule;
use anyhow::{Result, bail};
use std::{cell::RefCell, collections::HashMap, sync::OnceLock};

pub(super) const ENV: &str = "MESH_SPECIALIZE_FP8_SWIGLU_TMA";
pub(super) const KERNEL: &str = "fp8_a8_swiglu_prefill_tma";
pub(super) const MMA_ENV: &str = "MESH_SPECIALIZE_FP8_SWIGLU_MMA";
const MXF8_KERNEL: &str = "fp8_a8_swiglu_prefill_tma_mxf8";
/// 1,024 alignment slack + three 24,576-byte stages + 64 bytes of mbarriers.
const SHARED_BYTES: u32 = 74_816;
/// Activation box rows (tokens).
pub(super) const ACTIVATION_BOX_ROWS: u32 = 64;
/// Weight box rows: 16 channels of one warp block, gate and up as separate boxes.
pub(super) const WEIGHT_BOX_ROWS: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
}

impl Mode {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
        }
    }
}

fn parse(value: Option<&str>) -> Result<Mode> {
    match value {
        None | Some("off") => Ok(Mode::Off),
        Some("on") => Ok(Mode::On),
        Some(other) => bail!("{ENV} must be off or on, got {other:?}"),
    }
}

/// MMA instruction of both SwiGLU kernels. `Legacy` is `kind::f8f6f4`;
/// `Mxf8` (default) is the block-scaled `kind::mxf8f6f4` form at unit UE8M0 scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mma {
    Legacy,
    Mxf8,
}

impl Mma {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Mxf8 => "mxf8",
        }
    }

    /// TMA kernel symbol for this MMA form.
    pub(super) const fn kernel(self) -> &'static str {
        match self {
            Self::Legacy => KERNEL,
            Self::Mxf8 => MXF8_KERNEL,
        }
    }
}

fn parse_mma(value: Option<&str>) -> Result<Mma> {
    match value {
        Some("legacy") => Ok(Mma::Legacy),
        None | Some("mxf8") => Ok(Mma::Mxf8),
        Some(other) => bail!("{MMA_ENV} must be legacy or mxf8, got {other:?}"),
    }
}

pub(super) fn current_mma() -> Result<Mma> {
    static VALUE: OnceLock<std::result::Result<Mma, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_mma(std::env::var(MMA_ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

pub(super) fn current() -> Result<Mode> {
    static VALUE: OnceLock<std::result::Result<Mode, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse(std::env::var(ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// TMA SwiGLU kernel handle plus the lazily encoded maps.
pub(super) struct SwigluTma<'m, 'ctx> {
    pub(super) function: Function<'m, 'ctx>,
    /// Loaded symbol: `KERNEL` or its mxf8 sibling, per `MESH_SPECIALIZE_FP8_SWIGLU_MMA`.
    pub(super) kernel: &'static str,
    context: &'ctx Context,
    maps: RefCell<HashMap<[u64; 4], Buffer<'ctx>>>,
}

impl<'m, 'ctx> SwigluTma<'m, 'ctx> {
    /// `None` unless the switch is `on` and the fused `ninfer` SwiGLU schedule is selected.
    /// The MMA switch is validated either way so a junk value never passes silently.
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        schedule: Schedule,
    ) -> Result<Option<Self>> {
        let mma = current_mma()?;
        if current()? != Mode::On || schedule != Schedule::Ninfer {
            return Ok(None);
        }
        let kernel = mma.kernel();
        let function = module.function(kernel)?;
        function.set_max_dynamic_shared(SHARED_BYTES)?;
        Ok(Some(Self {
            function,
            kernel,
            context,
            maps: RefCell::new(HashMap::new()),
        }))
    }

    pub(super) const fn shared(&self) -> u32 {
        SHARED_BYTES
    }

    /// Device address of the map for a row-major `[rows, width]` FP8 matrix at
    /// `address`, with a `[128, box_rows]` box and 128-byte swizzle.
    pub(super) fn map(
        &self,
        address: u64,
        rows: usize,
        width: usize,
        box_rows: u32,
    ) -> Result<u64> {
        let key = [address, rows as u64, width as u64, u64::from(box_rows)];
        if let Some(buffer) = self.maps.borrow().get(&key) {
            return Ok(buffer.pointer());
        }
        let descriptor = Tiled2d {
            address,
            rows: rows as u64,
            columns: width as u64,
            row_bytes: width as u64,
            box_rows,
            box_columns: 128,
            swizzle: Swizzle::Bytes128,
            promotion: Promotion::None,
        };
        let encoded = descriptor.encode(self.context)?;
        let buffer = Buffer::new(self.context, encoded.0.len())?;
        buffer.upload(&encoded.0)?;
        let pointer = buffer.pointer();
        self.maps.borrow_mut().insert(key, buffer);
        Ok(pointer)
    }
}

#[cfg(test)]
mod tests {
    use super::{KERNEL, Mma, Mode, parse, parse_mma};

    #[test]
    fn tma_is_off_by_default_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Mode::Off);
        assert_eq!(parse(Some("off")).unwrap(), Mode::Off);
        assert_eq!(parse(Some("on")).unwrap(), Mode::On);
        for junk in ["", "ON", "tma", "1", "true", "ninfer"] {
            assert!(parse(Some(junk)).is_err());
        }
    }

    #[test]
    fn mma_is_mxf8_by_default_and_rejects_junk() {
        assert_eq!(parse_mma(None).unwrap(), Mma::Mxf8);
        assert_eq!(parse_mma(Some("legacy")).unwrap(), Mma::Legacy);
        assert_eq!(parse_mma(Some("mxf8")).unwrap(), Mma::Mxf8);
        for junk in ["", "on", "off", "MXF8", "mxf8f6f4", "f8f6f4", "1"] {
            assert!(parse_mma(Some(junk)).is_err());
        }
    }

    #[test]
    fn mma_selects_the_matching_entry() {
        assert_eq!(Mma::Legacy.kernel(), KERNEL);
        assert_eq!(Mma::Legacy.kernel(), "fp8_a8_swiglu_prefill_tma");
        assert_eq!(Mma::Mxf8.kernel(), "fp8_a8_swiglu_prefill_tma_mxf8");
        assert_eq!((Mma::Legacy.name(), Mma::Mxf8.name()), ("legacy", "mxf8"));
    }
}
