//! NInfer-shaped NVFP4 A4 linear-add prefill for the MLP down projection: one
//! activation quantize, then one MMA launch whose epilogue adds the BF16
//! residual to the scaled FP32 accumulator and rounds once. It replaces the
//! separate down GEMM (BF16 values plus FP32 raw) and `residual_add_bf16`.

use super::{
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
    weights::{Arithmetic, ProjectionWeights},
};
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NVFP4_LINEAR_ADD_PREFILL_SCHEDULE";
pub(super) const KERNEL: &str = "nvfp4_a4_linear_add_prefill";
const THREADS: u32 = 256;
const TILE_TOKENS: usize = 256;
const TILE_CHANNELS: usize = 128;
const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 17408;
const ROWS: std::ops::RangeInclusive<usize> = 9..=2048;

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

    pub(super) fn admits(self, rows: usize, channels: usize, width: usize) -> bool {
        self == Self::Ninfer && ROWS.contains(&rows) && channels == HIDDEN && width == INTERMEDIATE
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

impl Enqueue<'_, '_, '_, '_> {
    /// Quantize `input` and launch the fused down projection writing
    /// `out = residual + down(input)` when the schedule admits this forward;
    /// report whether it did.
    pub(super) fn nvfp4_linear_add_prefill(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        [residual, out]: [u64; 2],
        rows: usize,
    ) -> Result<bool> {
        let Arithmetic::Nvfp4 {
            input_scale,
            factor,
            ..
        } = w.arithmetic
        else {
            return Ok(false);
        };
        let Some(function) = &self.kernels.nvfp4_linear_add_prefill else {
            return Ok(false);
        };
        if !self
            .kernels
            .nvfp4_linear_add_prefill_schedule
            .admits(rows, w.channels, w.width)
        {
            return Ok(false);
        }
        self.nvfp4_quantize(
            [input, s.codes, s.scales, s.effective],
            rows,
            w.width,
            input_scale,
        )?;
        let args = Args::new()
            .ptrs(&[s.codes, w.weight, s.scales, w.scale, residual, out])
            .u32(to_u32(rows)?)
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .f32(factor);
        if let Some(tma) = self.tma
            && let Some(function) = &tma.linear_add
            && let Some(maps) = tma.linear_add_maps(w.weight, rows)?
        {
            use super::nvfp4_swiglu_tma::TILE_TOKENS as TMA_TOKENS;
            let grid = [
                to_u32(w.channels / TILE_CHANNELS)?,
                to_u32(rows.div_ceil(TMA_TOKENS))?,
                1,
            ];
            let args = args.ptrs(&maps);
            self.launch_shared(
                function,
                [grid, [tma.linear_add_threads, 1, 1]],
                tma.linear_add_shared,
                args,
            )?;
            return Ok(true);
        }
        if let Some(tma) = self.tma
            && let Some(function) = &tma.linear_add_128
            && let Some(maps) = tma.linear_add_128_maps(w.weight, rows)?
        {
            use super::nvfp4_swiglu_tma::{
                SHARED_BYTES_128, THREADS as TMA_THREADS, TILE_TOKENS_128,
            };
            let grid = [
                to_u32(w.channels / TILE_CHANNELS)?,
                to_u32(rows.div_ceil(TILE_TOKENS_128))?,
                1,
            ];
            let args = args.ptrs(&maps);
            self.launch_shared(
                function,
                [grid, [TMA_THREADS, 1, 1]],
                SHARED_BYTES_128,
                args,
            )?;
            return Ok(true);
        }
        let tile = &self.kernels.nvfp4_a4_tile;
        let small = tile
            .select_small(&tile.small_linear_add, tile.small_linear_add_shared, rows)
            .or_else(|| tile.select_down_t32(rows));
        let (function, tile_tokens, shared_bytes) =
            match (small, tile.select(&tile.linear_add, rows)) {
                (Some(small), _) => small,
                (None, Some(t128)) => (t128, 128, super::nvfp4_a4_tile::SHARED_BYTES_T128),
                (None, None) => (
                    function,
                    TILE_TOKENS,
                    super::nvfp4_prefill_schedule::SHARED_BYTES,
                ),
            };
        let grid = [
            to_u32(w.channels / TILE_CHANNELS)?,
            to_u32(rows.div_ceil(tile_tokens))?,
            1,
        ];
        self.launch_shared(function, [grid, [THREADS, 1, 1]], shared_bytes, args)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admits_prefill_rows_of_the_27b_down_projection() {
        for rows in [9, 16, 512, 2048] {
            assert!(Schedule::Ninfer.admits(rows, 5120, 17408));
        }
        for (rows, channels, width) in [(8, 5120, 17408), (2049, 5120, 17408), (64, 5120, 6144)] {
            assert!(!Schedule::Ninfer.admits(rows, channels, width));
        }
        assert!(!Schedule::Split.admits(64, 5120, 17408));
    }

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("split")).unwrap(), Schedule::Split);
        assert!(parse(Some("Ninfer")).is_err());
    }
}
