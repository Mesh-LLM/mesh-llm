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
/// Opt-in candidate (`off` default): load the t32 r128 linear-add slot as
/// `nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408`, NInfer's
/// `Nvfp4ScheduleInstance<M32N128, 17408>` (compile-time K, stage-unrolled K256 loop). Same grid,
/// block, shared window and per-accumulator K order, so output is bit-identical. Applies only
/// where `t32ldm_r128` would run (small ldm and r128 on, hoist off); every launch through
/// `nvfp4_linear_add_prefill` already has K = 17,408 (`Schedule::admits`). `ua` selects
/// `..._k17408_ua` instead: the same static-K tile with per-thread `[base+imm]` operand addresses
/// and NInfer's in-tile operand pipeline (step `k + 1` loaded before step `k`'s MMAs).
const DOWN_NINFER_ENV: &str = "MESH_SPECIALIZE_NVFP4_DOWN_NINFER";
const DOWN_NINFER_T32: &str = "nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408";
const DOWN_NINFER_T32_UA: &str = "nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_ua";
/// Address folding with the original load/MMA order (no next-K64 prefetch).
const DOWN_NINFER_T32_FOLD: &str = "nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_fold";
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

/// The selected candidate entry, or `None` for the default.
fn parse_down_ninfer(value: Option<&str>) -> Result<Option<&'static str>> {
    match value {
        None | Some("off") => Ok(None),
        Some("on") => Ok(Some(DOWN_NINFER_T32)),
        Some("ua") => Ok(Some(DOWN_NINFER_T32_UA)),
        Some("fold") => Ok(Some(DOWN_NINFER_T32_FOLD)),
        Some(other) => bail!("{DOWN_NINFER_ENV} must be on, ua, fold or off, got {other:?}"),
    }
}

fn down_ninfer_selected() -> Result<Option<&'static str>> {
    static ENABLED: OnceLock<Result<Option<&'static str>, String>> = OnceLock::new();
    ENABLED
        .get_or_init(|| match std::env::var(DOWN_NINFER_ENV) {
            Ok(value) => parse_down_ninfer(Some(&value)).map_err(|error| error.to_string()),
            Err(std::env::VarError::NotPresent) => {
                parse_down_ninfer(None).map_err(|error| error.to_string())
            }
            Err(error) => Err(error.to_string()),
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

/// The t32 r128 linear-add slot name: the static-K candidate under `DOWN_NINFER_ENV`, else
/// `default`. The candidate replaces only the plain r128 entry, so the hoisted form conflicts.
pub(super) fn r128_t32_name(default: &'static str, hoist: bool) -> Result<&'static str> {
    let Some(candidate) = down_ninfer_selected()? else {
        return Ok(default);
    };
    if hoist {
        bail!("{DOWN_NINFER_ENV} conflicts with MESH_SPECIALIZE_NVFP4_SMALL_R128_HOIST=on");
    }
    Ok(candidate)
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
        let args = Args::new()
            .ptrs(&[s.codes, w.weight, s.scales, w.scale, residual, out])
            .u32(to_u32(rows)?)
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .f32(factor);
        if let Some(tma) = self.tma
            && let Some(function) = &tma.linear_add
            && let Some(mut maps) = tma.linear_add_maps(w.weight, rows)?
        {
            use super::nvfp4_swiglu_tma::TILE_TOKENS as TMA_TOKENS;
            let grid = [
                to_u32(w.channels / TILE_CHANNELS)?,
                to_u32(rows.div_ceil(TMA_TOKENS))?,
                1,
            ];
            let function = if let Some(tiled) = &tma.tiled_down
                && let Some(map) = tiled.scale_map(rows)
                && self.packed_tiled_quantize()
                && input.is_multiple_of(16)
                && s.codes.is_multiple_of(8)
            {
                self.quantize_tiled_scales(
                    tiled,
                    [input, s.codes, s.scales],
                    [rows, w.width],
                    input_scale,
                )?;
                maps[1] = map;
                &tiled.projection
            } else {
                self.nvfp4_quantize_codes(
                    [input, s.codes, s.scales, s.effective],
                    rows,
                    w.width,
                    input_scale,
                )?;
                function
            };
            let args = args.ptrs(&maps);
            self.launch_shared(
                function,
                [grid, [tma.linear_add_threads, 1, 1]],
                tma.linear_add_shared,
                args,
            )?;
            return Ok(true);
        }
        self.nvfp4_quantize_codes(
            [input, s.codes, s.scales, s.effective],
            rows,
            w.width,
            input_scale,
        )?;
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
    fn down_ninfer_defaults_off_and_rejects_junk() {
        assert_eq!(parse_down_ninfer(None).unwrap(), None);
        assert_eq!(parse_down_ninfer(Some("off")).unwrap(), None);
        assert_eq!(
            parse_down_ninfer(Some("on")).unwrap(),
            Some(DOWN_NINFER_T32)
        );
        assert_eq!(
            parse_down_ninfer(Some("ua")).unwrap(),
            Some(DOWN_NINFER_T32_UA)
        );
        assert!(parse_down_ninfer(Some("1")).is_err());
        assert!(parse_down_ninfer(Some("UA")).is_err());
        assert_eq!(
            parse_down_ninfer(Some("fold")).unwrap(),
            Some(DOWN_NINFER_T32_FOLD)
        );
        assert!(parse_down_ninfer(Some("FOLD")).is_err());
        assert!(parse_down_ninfer(Some("fold ")).is_err());
    }

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("split")).unwrap(), Schedule::Split);
        assert!(parse(Some("Ninfer")).is_err());
    }
}
