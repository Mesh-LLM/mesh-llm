//! NInfer 2c94555b's short-prompt FP8 TMA schedule for the grouped prefill projections.
//!
//! NInfer launches every short-prompt FP8 TMA projection on `Fp8A8TmaMmaSchedule<64, 128, 128,
//! 2, 4, 2, 1>`: TokenFast raster (`Fp8MmaRaster::TokenFast`, enum value 1, group rows 1 unused),
//! 288 threads with a producer warp, two TMA stages (two CTAs per SM) and `mbarrier.try_wait`
//! with a suspend-time hint (`pipeline.cuh` `cta_mbarrier_wait`). Its raster, CTA-to-tile order,
//! TMA boxes, swizzle and epilogue already equal ours.
//!
//! `MESH_SPECIALIZE_FP8_PREFILL_RASTER=ninfer` (default `off`) swaps the pair entry for
//! `fp8_a8_prefill_tma_mxf8_pair_ninfer` at 65..=128 rows, where NInfer's GDN input projection
//! runs `Tma64x128` (`gated_delta_net/input_conv/fp8/projection_a8.cu:35`). The raster stays
//! TokenFast because NInfer's is TokenFast; the name follows the request that introduced it.
//!
//! `MESH_SPECIALIZE_FP8_PREFILL_N_TILE=ninfer` (default `off`, needs
//! `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on` for its arena lifetimes) swaps the triple entry for
//! `fp8_a8_prefill_tma_mxf8_triple_ninfer` at 97..=128 rows: attention Q|gate, K and V as one
//! 14,336-row grid, NInfer's `linear/split/fp8/shapes/n14336_k5120/a8.cu:41` (224 CTAs at 106).
//!
//! Both entries keep the tile, fragments, per-output K order, MMA and epilogue of the default
//! `t64r128` entries, so outputs are bit-identical; neither is measured.

use super::{Function, Module, PRODUCER_THREADS, S2_SHARED, Tile};
use crate::kernels::ptx_launch_bounds::fp8_mainloop::NINFER_KERNELS;
use anyhow::{Result, bail};
use std::{ffi::OsStr, ops::RangeInclusive};

const RASTER_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_RASTER";
const N_TILE_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_N_TILE";
const PAIR_KERNEL: &str = NINFER_KERNELS[0];
const TRIPLE_KERNEL: &str = NINFER_KERNELS[1];
/// NInfer's `Tma64x128` window for the GDN input projection (33..=64 runs a cp.async tile).
const PAIR_ROWS: RangeInclusive<usize> = 65..=128;
/// NInfer's `Tma64x128` window for the fused attention split (65..=96 runs a cp.async tile).
const TRIPLE_ROWS: RangeInclusive<usize> = 97..=128;

/// `off` (default when unset) or `ninfer`; non-Unicode and every other value are errors.
fn parse(env: &str, value: Option<&OsStr>) -> Result<bool> {
    match value.map(OsStr::to_str) {
        None | Some(Some("off")) => Ok(false),
        Some(Some("ninfer")) => Ok(true),
        Some(other) => bail!("{env} must be Unicode off or ninfer, got {other:?}"),
    }
}

/// Loads `kernel` at the two-stage shared size when `enabled`; `available` is whether the entry
/// it replaces is loaded, `needs` names that requirement in the error.
fn load<'m, 'ctx>(
    module: &'m Module<'ctx>,
    [env, kernel, needs]: [&str; 3],
    enabled: bool,
    available: bool,
) -> Result<Option<Function<'m, 'ctx>>> {
    if !enabled {
        return Ok(None);
    }
    if !available {
        bail!("{env}=ninfer needs {needs}");
    }
    let function = module.function(kernel)?;
    function.set_max_dynamic_shared(S2_SHARED)?;
    Ok(Some(function))
}

/// The NInfer-schedule pair and triple entries, each `None` when its switch is off.
pub(super) struct Ninfer<'m, 'ctx> {
    pair: Option<Function<'m, 'ctx>>,
    triple: Option<Function<'m, 'ctx>>,
}

impl<'m, 'ctx> Ninfer<'m, 'ctx> {
    /// `[pair, triple]` are the loaded default pair and triple entries; `pair_s2` whether the
    /// pair entry is already swapped for the S2 producer (a conflicting swap).
    pub(super) fn load(
        module: &'m Module<'ctx>,
        [pair, triple]: [&Option<Function<'m, 'ctx>>; 2],
        pair_s2: bool,
    ) -> Result<Self> {
        let raster = parse(RASTER_ENV, std::env::var_os(RASTER_ENV).as_deref())?;
        let n_tile = parse(N_TILE_ENV, std::env::var_os(N_TILE_ENV).as_deref())?;
        let pair_needs = "the t64r128 pair entry and PAIR_PRODUCER_S2 off";
        let triple_needs = "MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on and the t64r128 triple entry";
        Ok(Self {
            pair: load(
                module,
                [RASTER_ENV, PAIR_KERNEL, pair_needs],
                raster,
                pair.is_some() && !pair_s2,
            )?,
            triple: load(
                module,
                [N_TILE_ENV, TRIPLE_KERNEL, triple_needs],
                n_tile,
                triple.is_some(),
            )?,
        })
    }

    /// The pair tile for a `rows`-token chunk, `None` outside [`PAIR_ROWS`] or when off.
    pub(super) fn pair(&self, rows: usize) -> Option<Tile<'_, 'm, 'ctx>> {
        tile(self.pair.as_ref(), PAIR_ROWS.contains(&rows))
    }

    /// The triple tile for a `rows`-token chunk: this schedule inside [`TRIPLE_ROWS`] when on,
    /// else `default`.
    pub(super) fn triple<'f>(
        &'f self,
        rows: usize,
        default: Tile<'f, 'm, 'ctx>,
    ) -> Tile<'f, 'm, 'ctx> {
        tile(self.triple.as_ref(), TRIPLE_ROWS.contains(&rows)).unwrap_or(default)
    }
}

/// The 64x128 tile at NInfer's 288 threads and two-stage shared bytes.
fn tile<'f, 'm, 'ctx>(
    function: Option<&'f Function<'m, 'ctx>>,
    routed: bool,
) -> Option<Tile<'f, 'm, 'ctx>> {
    let function = function.filter(|_| routed)?;
    Some(Tile {
        function,
        shared: S2_SHARED,
        tokens: 64,
        rows: 128,
        threads: PRODUCER_THREADS,
    })
}

#[cfg(test)]
mod tests {
    use super::{N_TILE_ENV, PAIR_ROWS, RASTER_ENV, TRIPLE_ROWS, parse};
    use std::ffi::OsStr;

    #[test]
    fn switches_default_off_and_reject_junk() {
        for env in [RASTER_ENV, N_TILE_ENV] {
            assert!(!parse(env, None).unwrap());
            assert!(!parse(env, Some(OsStr::new("off"))).unwrap());
            assert!(parse(env, Some(OsStr::new("ninfer"))).unwrap());
            for junk in ["", "on", "NINFER", "1", "ninfer ", "token-fast"] {
                assert!(parse(env, Some(OsStr::new(junk))).is_err(), "{junk:?}");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn switches_reject_non_unicode() {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse(RASTER_ENV, Some(OsStr::from_bytes(b"ninfer\xff"))).is_err());
    }

    #[test]
    fn windows_match_ninfer_tma64x128_and_grids_match_its_launches() {
        assert_eq!([*PAIR_ROWS.start(), *PAIR_ROWS.end()], [65, 128]);
        assert_eq!([*TRIPLE_ROWS.start(), *TRIPLE_ROWS.end()], [97, 128]);
        for rows in [1, 64, 96, 129, 192, 512, 2048] {
            assert!(!TRIPLE_ROWS.contains(&rows), "{rows}");
        }
        // 106 rows: GDN qkv+z 256 CTAs and attention Q|gate+K+V 224 CTAs, as NInfer's trace.
        let grid = |channels: usize| 106_usize.div_ceil(64) * channels / 128;
        assert_eq!(grid(10_240 + 6144), 256);
        assert_eq!(grid(12_288 + 1024 + 1024), 224);
        assert_eq!(grid(12_288), 192);
    }
}
