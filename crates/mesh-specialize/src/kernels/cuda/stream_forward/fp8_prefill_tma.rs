//! Tensor-map (TMA) form of the FP8 A8 prefill projection, after NInfer
//! d44ab584 `Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>` (three TMA stages).
//!
//! `MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=tma` (default) launches
//! `fp8_a8_prefill_tma` wherever `fp8_a8_prefill_ninfer` is admitted; the kernel
//! keeps that tile, K order and epilogue, so outputs are bit-identical (tokens
//! checked 2026-10-09). `cp-async` keeps the cooperative-copy kernel. Activation buffers differ between
//! projections, so maps are encoded on first use per (address, rows, width)
//! and cached; prefill forwards run eagerly, never under graph capture.
//!
//! `MESH_SPECIALIZE_FP8_PREFILL_TMA_TILE` picks one of NInfer's other TMA tile
//! shapes for every admitted projection (`t64r128` default; `t32r64`,
//! `t64r256`, `t96r256`, `t192r128`). Same K order and epilogue, so outputs
//! stay bit-identical; it exists to measure each shape per projection.
//!
//! `MESH_SPECIALIZE_FP8_MMA=mxf8f6f4` (default since 2026-10-11; `legacy` restores the old MMA) swaps the `t64r128` kernel for
//! `fp8_a8_prefill_tma_mxf8`, which issues the block-scaled `kind::mxf8f6f4` MMA at unit
//! UE8M0 scales; other tiles reject it. Unqualified, see
//! `KNOWLEDGE/findings/prefill-gemm-regs-20261011.md`.
//!
//! `MESH_SPECIALIZE_FP8_PREFILL_SPLITK=<2..=8>` (default `off`) runs N=5120
//! projections as NInfer-style split-K: `fp8_a8_prefill_splitk_partial` writes
//! FP32 slices, `fp8_a8_prefill_splitk_reduce` sums them in split order. The sum
//! order changes, so it stays opt-in until a quality score passes.

use super::super::driver::{
    Buffer, Context, Function, Module,
    graph::tensor_map::{Promotion, Swizzle, Tiled2d},
};
use super::fp8_prefill_schedule::Mma;
use anyhow::{Result, bail};
use std::{cell::RefCell, collections::HashMap, sync::OnceLock};

const ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE";
const KERNEL: &str = "fp8_a8_prefill_tma";
const SHARED_BYTES: u32 = 74_816;
const TILE_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_TMA_TILE";
const SPLITK_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_SPLITK";
const SPLITK_SHARED: u32 = 99_392;
const RAW_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_RAW";
const STAGES_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_STAGES";
const S4_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_s4";
const S4_SHARED: u32 = 99_392;
const S2_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_s2";
const S2_SHARED: u32 = 49_216;
const PAIR_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_PAIR";
const PAIR_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_pair";
const TRIPLE_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_TRIPLE";
const TRIPLE_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_triple";

/// `on` launches attention Q|gate, K and V as one grid; `off` (default) keeps
/// Q separate and pairs K with V.
fn parse_triple(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{TRIPLE_ENV} must be on or off, got {other:?}"),
    }
}

/// `on` (default since 2026-10-12, token-identical, +1-3% prefill) pairs
/// shared-input projections; `off` launches them separately.
fn parse_pair(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{PAIR_ENV} must be on or off, got {other:?}"),
    }
}

/// `3` (default) keeps three TMA stages; `4` deepens the mxf8 `t64r128` pipeline; `2`
/// halves it so two CTAs fit one SM.
fn parse_stages(value: Option<&str>) -> Result<u32> {
    match value {
        None | Some("3") => Ok(3),
        Some("4") => Ok(4),
        Some("2") => Ok(2),
        Some(other) => bail!("{STAGES_ENV} must be 2, 3 or 4, got {other:?}"),
    }
}

/// `off` (default) skips the FP32 plane (no default-path reader); `on` keeps it.
fn parse_raw(value: Option<&str>) -> Result<bool> {
    match value {
        Some("on") => Ok(true),
        None | Some("off") => Ok(false),
        Some(other) => bail!("{RAW_ENV} must be on or off, got {other:?}"),
    }
}
/// Output channels routed to split-K (the hidden-width projections).
pub(super) const SPLITK_CHANNELS: usize = 5120;

fn parse_splits(value: Option<&str>) -> Result<Option<u32>> {
    match value {
        None | Some("off") => Ok(None),
        Some(text) => match text.parse::<u32>() {
            Ok(splits @ 2..=8) => Ok(Some(splits)),
            _ => bail!("{SPLITK_ENV} must be off or 2..=8, got {text:?}"),
        },
    }
}

/// Split-K partial and reduce kernels plus the grown FP32 workspace.
pub(super) struct SplitK<'m, 'ctx> {
    pub(super) partial: Function<'m, 'ctx>,
    pub(super) reduce: Function<'m, 'ctx>,
    pub(super) splits: u32,
    workspace: RefCell<Option<Buffer<'ctx>>>,
}

/// One TMA tile: kernel, shared bytes, tokens, weight rows, threads.
const TILES: [(&str, &str, u32, usize, usize, u32); 5] = [
    ("t64r128", KERNEL, SHARED_BYTES, 64, 128, 256),
    ("t32r64", "fp8_a8_prefill_tma_t32r64", 37_952, 32, 64, 64),
    (
        "t64r256",
        "fp8_a8_prefill_tma_t64r256",
        83_008,
        64,
        256,
        256,
    ),
    (
        "t96r256",
        "fp8_a8_prefill_tma_t96r256",
        91_200,
        96,
        256,
        384,
    ),
    (
        "t192r128",
        "fp8_a8_prefill_tma_t192r128",
        83_008,
        192,
        128,
        384,
    ),
];

fn parse_tile(value: Option<&str>) -> Result<usize> {
    let name = value.unwrap_or("t64r128");
    match TILES.iter().position(|tile| tile.0 == name) {
        Some(index) => Ok(index),
        None => {
            bail!("{TILE_ENV} must be t64r128, t32r64, t64r256, t96r256 or t192r128, got {name:?}")
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    CpAsync,
    Tma,
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("cp-async") => Ok(Schedule::CpAsync),
        None | Some("tma") => Ok(Schedule::Tma),
        Some(other) => bail!("{ENV} must be cp-async or tma, got {other:?}"),
    }
}

fn current() -> Result<Schedule> {
    static VALUE: OnceLock<std::result::Result<Schedule, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse(std::env::var(ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// TMA kernel handle plus the lazily encoded maps.
pub(super) struct Fp8Tma<'m, 'ctx> {
    pub(super) function: Function<'m, 'ctx>,
    pub(super) shared: u32,
    pub(super) tokens: usize,
    pub(super) rows: usize,
    pub(super) threads: u32,
    pub(super) splitk: Option<SplitK<'m, 'ctx>>,
    pub(super) raw: bool,
    /// Two-matrix entry (`MESH_SPECIALIZE_FP8_PREFILL_PAIR=on`, mxf8 `t64r128`, 3 stages).
    pub(super) pair: Option<Function<'m, 'ctx>>,
    /// Three-matrix entry (`MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on`, same constraints as `pair`).
    pub(super) triple: Option<Function<'m, 'ctx>>,
    context: &'ctx Context,
    maps: RefCell<HashMap<[u64; 3], Buffer<'ctx>>>,
}

impl<'m, 'ctx> Fp8Tma<'m, 'ctx> {
    /// `None` under `MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=cp-async`.
    pub(super) fn new(context: &'ctx Context, module: &'m Module<'ctx>) -> Result<Option<Self>> {
        if current()? != Schedule::Tma {
            return Ok(None);
        }
        let tile = parse_tile(std::env::var(TILE_ENV).ok().as_deref())?;
        let (_, name, shared, tokens, rows, threads) = TILES[tile];
        let mut mma = super::fp8_prefill_schedule::current_mma()?;
        let explicit = std::env::var_os(super::fp8_prefill_schedule::MMA_ENV).is_some();
        if mma != Mma::Legacy && tile != 0 && !explicit {
            // The default block-scaled MMA only exists for t64r128; other tiles keep legacy.
            mma = Mma::Legacy;
        }
        if mma != Mma::Legacy && tile != 0 {
            bail!(
                "{} needs the t64r128 tile, got {TILE_ENV}={:?}",
                super::fp8_prefill_schedule::MMA_ENV,
                TILES[tile].0
            );
        }
        let stages = parse_stages(std::env::var(STAGES_ENV).ok().as_deref())?;
        if stages != 3 && (mma == Mma::Legacy || tile != 0) {
            bail!("{STAGES_ENV}={stages} needs the mxf8f6f4 MMA and the t64r128 tile");
        }
        let (name, shared) = match stages {
            4 => (S4_KERNEL, S4_SHARED),
            2 => (S2_KERNEL, S2_SHARED),
            _ => (mma.kernel(name), shared),
        };
        let function = module.function(name)?;
        function.set_max_dynamic_shared(shared)?;
        let pair_env = std::env::var(PAIR_ENV).ok();
        let pair_supported = mma != Mma::Legacy && tile == 0 && stages == 3;
        if pair_env.as_deref() == Some("on") && !pair_supported {
            bail!("{PAIR_ENV}=on needs the mxf8f6f4 MMA, the t64r128 tile and 3 stages");
        }
        let pair = if parse_pair(pair_env.as_deref())? && pair_supported {
            let pair = module.function(PAIR_KERNEL)?;
            pair.set_max_dynamic_shared(shared)?;
            Some(pair)
        } else {
            None
        };
        let triple_env = std::env::var(TRIPLE_ENV).ok();
        let triple_on = parse_triple(triple_env.as_deref())?;
        if triple_on && !pair_supported {
            bail!("{TRIPLE_ENV}=on needs the mxf8f6f4 MMA, the t64r128 tile and 3 stages");
        }
        let triple = if triple_on {
            let triple = module.function(TRIPLE_KERNEL)?;
            triple.set_max_dynamic_shared(shared)?;
            Some(triple)
        } else {
            None
        };
        let splitk = match parse_splits(std::env::var(SPLITK_ENV).ok().as_deref())? {
            Some(splits) => {
                let partial = module.function("fp8_a8_prefill_splitk_partial")?;
                partial.set_max_dynamic_shared(SPLITK_SHARED)?;
                Some(SplitK {
                    partial,
                    reduce: module.function("fp8_a8_prefill_splitk_reduce")?,
                    splits,
                    workspace: RefCell::new(None),
                })
            }
            None => None,
        };
        Ok(Some(Self {
            function,
            shared,
            tokens,
            rows,
            threads,
            splitk,
            raw: parse_raw(std::env::var(RAW_ENV).ok().as_deref())?,
            pair,
            triple,
            context,
            maps: RefCell::new(HashMap::new()),
        }))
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
        let key = [address, rows as u64, width as u64];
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

impl<'m, 'ctx> SplitK<'m, 'ctx> {
    /// Workspace of at least `bytes`, grown on demand (eager prefill only).
    pub(super) fn workspace(&self, context: &'ctx Context, bytes: usize) -> Result<u64> {
        let mut slot = self.workspace.borrow_mut();
        if slot.as_ref().is_none_or(|buffer| buffer.len() < bytes) {
            *slot = None;
            *slot = Some(Buffer::new(context, bytes)?);
        }
        Ok(slot.as_ref().map_or(0, Buffer::pointer))
    }

    pub(super) const fn shared(&self) -> u32 {
        SPLITK_SHARED
    }
}

impl<'ctx> Fp8Tma<'_, 'ctx> {
    pub(super) const fn context(&self) -> &'ctx Context {
        self.context
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn stages_default_three_and_reject_junk() {
        assert_eq!(parse_stages(None).unwrap(), 3);
        assert_eq!(parse_stages(Some("4")).unwrap(), 4);
        assert_eq!(parse_stages(Some("2")).unwrap(), 2);
        assert!(parse_stages(Some("5")).is_err());
    }

    #[test]
    fn triple_defaults_off_and_rejects_junk() {
        assert!(!super::parse_triple(None).unwrap());
        assert!(super::parse_triple(Some("on")).unwrap());
        assert!(super::parse_triple(Some("1")).is_err());
    }

    #[test]
    fn pair_defaults_on_and_rejects_junk() {
        assert!(super::parse_pair(None).unwrap());
        assert!(!super::parse_pair(Some("off")).unwrap());
        assert!(super::parse_pair(Some("1")).is_err());
    }

    #[test]
    fn raw_plane_defaults_off_and_rejects_junk() {
        assert!(!super::parse_raw(None).unwrap());
        assert!(super::parse_raw(Some("on")).unwrap());
        assert!(super::parse_raw(Some("x")).is_err());
    }

    use super::{Schedule, parse, parse_splits, parse_stages, parse_tile};

    #[test]
    fn splitk_is_opt_in_and_bounded() {
        assert_eq!(parse_splits(None).unwrap(), None);
        assert_eq!(parse_splits(Some("off")).unwrap(), None);
        assert_eq!(parse_splits(Some("4")).unwrap(), Some(4));
        for junk in ["1", "9", "", "on"] {
            assert!(parse_splits(Some(junk)).is_err());
        }
    }

    #[test]
    fn tile_defaults_to_t64r128_and_rejects_junk() {
        assert_eq!(parse_tile(None).unwrap(), 0);
        assert_eq!(parse_tile(Some("t192r128")).unwrap(), 4);
        assert!(parse_tile(Some("t128r128")).is_err());
    }

    #[test]
    fn tma_is_default_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Tma);
        assert_eq!(parse(Some("cp-async")).unwrap(), Schedule::CpAsync);
        assert_eq!(parse(Some("tma")).unwrap(), Schedule::Tma);
        for junk in ["", "TMA", "cp_async", "ninfer"] {
            assert!(parse(Some(junk)).is_err());
        }
    }
}
