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

use super::super::driver::{
    Buffer, Context, Function, Module,
    graph::tensor_map::{Promotion, Swizzle, Tiled2d},
};
use anyhow::{Result, bail};
use std::{cell::RefCell, collections::HashMap, sync::OnceLock};

const ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE";
const KERNEL: &str = "fp8_a8_prefill_tma";
const SHARED_BYTES: u32 = 74_816;
const TILE_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_TMA_TILE";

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
        let function = module.function(name)?;
        function.set_max_dynamic_shared(shared)?;
        Ok(Some(Self {
            function,
            shared,
            tokens,
            rows,
            threads,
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

#[cfg(test)]
mod tests {
    use super::{Schedule, parse, parse_tile};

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
