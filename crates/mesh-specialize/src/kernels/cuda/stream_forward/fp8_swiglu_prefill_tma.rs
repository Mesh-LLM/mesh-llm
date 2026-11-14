//! Tensor-map (TMA) form of the fused FP8 A8 SwiGLU prefill (`fp8_a8_swiglu_prefill`).
//!
//! `MESH_SPECIALIZE_FP8_SWIGLU_TMA=on` retains the original 64-token, 128-weight-row
//! TMA experiment with three stages and the MMA form selected by
//! `MESH_SPECIALIZE_FP8_SWIGLU_MMA`. `off` retains cp.async as the explicit control.
//!
//! `MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk` (default) launches
//! `fp8_a8_swiglu_prefill_tma_t128r256` for admitted rows >192. The 128-token,
//! 256-weight-row tile uses two TMA stages and gathers separate gate/up tensors
//! into 32 gate then 32 up rows per warp. Smaller rows retain the cp.async path.
//!
//! `MESH_SPECIALIZE_FP8_SWIGLU_MMA` still selects the cp.async reference form.
//! The Bulk experiment always issues block-scaled mxf8 at unit UE8M0 scales.
//!
//! Maps are encoded on first use per (address, rows, width, box rows) and cached;
//! prefill forwards run eagerly, never under graph capture.

use super::super::driver::{
    Buffer, Context, Function, Module,
    graph::tensor_map::{Promotion, Swizzle, Tiled2d},
};
use super::fp8_swiglu_prefill::Schedule;
use anyhow::{Result, bail, ensure};
use std::{cell::RefCell, collections::HashMap, sync::OnceLock};

pub(super) const ENV: &str = "MESH_SPECIALIZE_FP8_SWIGLU_TMA";
pub(super) const KERNEL: &str = "fp8_a8_swiglu_prefill_tma";
pub(super) const MMA_ENV: &str = "MESH_SPECIALIZE_FP8_SWIGLU_MMA";
const MXF8_KERNEL: &str = "fp8_a8_swiglu_prefill_tma_mxf8";
/// Original three-stage TMA experiment.
const SHARED_BYTES: u32 = 74_816;
/// Activation box rows (tokens).
pub(super) const ACTIVATION_BOX_ROWS: u32 = 64;
/// Original weight box rows, gate and up as separate boxes.
pub(super) const WEIGHT_BOX_ROWS: u32 = 16;
const BULK_KERNEL: &str = "fp8_a8_swiglu_prefill_tma_t128r256";
const BULK_SHARED_BYTES: u32 = 99_392;
/// B-1 (`prefill-wave2-20261114`): `on` launches the Bulk tile on the producer-warp mainloop
/// (`fp8_a8_swiglu_prefill_tma_t128r256_producer`, 288 threads, same bits); `hint` also adds
/// NInfer's suspend-time hint to its waits (B-2). Default `off`; needs `ENV=bulk`.
pub(super) const PRODUCER_ENV: &str = "MESH_SPECIALIZE_FP8_SWIGLU_PRODUCER";
use crate::kernels::ptx_launch_bounds::fp8_mainloop::{
    MAX_REGISTERS as PRODUCER_MAX_REGISTERS, SWIGLU_HINT_KERNEL, SWIGLU_KERNEL,
    THREADS as PRODUCER_THREADS,
};
/// Block of the 256-thread SwiGLU entries.
const THREADS: u32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Producer {
    Off,
    On,
    Hint,
}

impl Producer {
    const fn kernel(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::On => Some(SWIGLU_KERNEL),
            Self::Hint => Some(SWIGLU_HINT_KERNEL),
        }
    }
}

fn parse_producer(value: Option<&str>) -> Result<Producer> {
    match value {
        None | Some("off") => Ok(Producer::Off),
        Some("on") => Ok(Producer::On),
        Some("hint") => Ok(Producer::Hint),
        Some(other) => bail!("{PRODUCER_ENV} must be off, on or hint, got {other:?}"),
    }
}

fn producer() -> Result<Producer> {
    static VALUE: OnceLock<std::result::Result<Producer, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_producer(std::env::var(PRODUCER_ENV).ok().as_deref())
                .map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

pub(super) const fn takes_bulk(rows: usize) -> bool {
    rows > 192 && rows <= 2048
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Bulk,
}

impl Mode {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Bulk => "bulk",
        }
    }

    pub(super) const fn admits(self, rows: usize) -> bool {
        match self {
            Self::Off => false,
            Self::On => true,
            Self::Bulk => takes_bulk(rows),
        }
    }

    const fn shared(self) -> u32 {
        match self {
            Self::Off | Self::On => SHARED_BYTES,
            Self::Bulk => BULK_SHARED_BYTES,
        }
    }
}

fn parse(value: Option<&str>) -> Result<Mode> {
    match value {
        None | Some("bulk") => Ok(Mode::Bulk),
        Some("off") => Ok(Mode::Off),
        Some("on") => Ok(Mode::On),
        Some(other) => bail!("{ENV} must be off, on or bulk, got {other:?}"),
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
    /// Loaded symbol for profiling attribution.
    pub(super) kernel: &'static str,
    pub(super) mode: Mode,
    /// Block size of `function` (288 for the B-1 producer entries).
    pub(super) threads: u32,
    context: &'ctx Context,
    maps: RefCell<HashMap<[u64; 4], Buffer<'ctx>>>,
}

impl<'m, 'ctx> SwigluTma<'m, 'ctx> {
    /// `None` when off or the fused `ninfer` SwiGLU schedule is not selected.
    /// The MMA switch is validated either way so a junk value never passes silently.
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        schedule: Schedule,
    ) -> Result<Option<Self>> {
        let mma = current_mma()?;
        let mode = current()?;
        let producer = producer()?;
        if producer != Producer::Off && mode != Mode::Bulk {
            bail!("{PRODUCER_ENV}=on|hint needs {ENV}=bulk");
        }
        if mode == Mode::Off || schedule != Schedule::Ninfer {
            return Ok(None);
        }
        let (kernel, threads) = match (mode, producer.kernel()) {
            (Mode::Off, _) => return Ok(None),
            (Mode::On, _) => (mma.kernel(), THREADS),
            (Mode::Bulk, Some(kernel)) => (kernel, PRODUCER_THREADS),
            (Mode::Bulk, None) => (BULK_KERNEL, THREADS),
        };
        let function = module.function(kernel)?;
        function.set_max_dynamic_shared(mode.shared())?;
        if threads == PRODUCER_THREADS {
            let r = function.resources()?;
            ensure!(
                r.local_bytes == 0
                    && u32::try_from(r.registers).is_ok_and(|g| g <= PRODUCER_MAX_REGISTERS)
                    && u32::try_from(r.max_threads_per_block).is_ok_and(|t| t >= threads),
                "{PRODUCER_ENV} needs <= {PRODUCER_MAX_REGISTERS} registers, zero local bytes \
                 and {threads} threads, got {r:?}"
            );
        }
        Ok(Some(Self {
            function,
            kernel,
            mode,
            threads,
            context,
            maps: RefCell::new(HashMap::new()),
        }))
    }

    pub(super) const fn shared(&self) -> u32 {
        self.mode.shared()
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
    use super::{KERNEL, Mma, Mode, Producer, parse, parse_mma, parse_producer, takes_bulk};

    #[test]
    fn producer_swiglu_is_opt_in_and_names_the_bounded_entries() {
        assert_eq!(parse_producer(None).unwrap(), Producer::Off);
        assert_eq!(parse_producer(Some("off")).unwrap(), Producer::Off);
        assert_eq!(parse_producer(Some("on")).unwrap(), Producer::On);
        assert_eq!(parse_producer(Some("hint")).unwrap(), Producer::Hint);
        for junk in ["", "ON", "1", "bulk"] {
            assert!(parse_producer(Some(junk)).is_err());
        }
        assert_eq!(Producer::Off.kernel(), None);
        let bounded = crate::kernels::ptx_launch_bounds::fp8_mainloop::KERNELS;
        for producer in [Producer::On, Producer::Hint] {
            assert!(bounded.contains(&producer.kernel().unwrap()));
        }
        assert!(!bounded.contains(&super::BULK_KERNEL));
    }

    #[test]
    fn bulk_admission_preserves_small_rows_and_verify() {
        for rows in [1, 5, 8, 9, 128, 192, 2049] {
            assert!(!takes_bulk(rows));
            assert!(!Mode::Bulk.admits(rows));
        }
        for rows in [193, 512, 2048] {
            assert!(takes_bulk(rows));
            assert!(Mode::Bulk.admits(rows));
        }
        for rows in [9, 128, 192, 193, 512, 2048] {
            assert!(Mode::On.admits(rows));
            assert!(!Mode::Off.admits(rows));
        }
        assert_eq!(Mode::On.shared(), 74_816);
        assert_eq!(Mode::Bulk.shared(), 99_392);
    }

    #[test]
    fn tma_is_bulk_by_default_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Mode::Bulk);
        assert_eq!(parse(Some("off")).unwrap(), Mode::Off);
        assert_eq!(parse(Some("on")).unwrap(), Mode::On);
        assert_eq!(parse(Some("bulk")).unwrap(), Mode::Bulk);
        assert_eq!(Mode::Bulk.name(), "bulk");
        for junk in ["", "ON", "BULK", "tma", "1", "true", "ninfer"] {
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
