//! Process-fixed token tile for the NVFP4 A4 prefill, linear-add and SwiGLU
//! kernels.
//! NInfer picks smaller token tiles below its TMA route (1024 tokens), so
//! `auto` (default) runs the 128-token variants up to 1024 rows and the
//! 256-token kernels above; `t128` and `t256` pin one tile.
use super::super::driver::Function;
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NVFP4_A4_TILE";
pub(super) const PREFILL_T128: &str = "nvfp4_a4_prefill_t128";
pub(super) const LINEAR_ADD_T128: &str = "nvfp4_a4_linear_add_prefill_t128";
pub(super) const SWIGLU_T128: &str = "nvfp4_a4_swiglu_prefill_t128";
pub(super) const SHARED_BYTES_T128: u32 = 55_296;
const AUTO_T128_MAX_ROWS: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tile {
    Auto,
    T128,
    T256,
}

impl Tile {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::T128 => "t128",
            Self::T256 => "t256",
        }
    }

    /// Token rows per CTA for a forward of `rows` tokens.
    pub(super) const fn tokens(self, rows: usize) -> usize {
        match self {
            Self::Auto if rows <= AUTO_T128_MAX_ROWS => 128,
            Self::T128 => 128,
            Self::Auto | Self::T256 => 256,
        }
    }
}

fn parse(value: Option<&str>) -> Result<Tile> {
    match value {
        None | Some("auto") => Ok(Tile::Auto),
        Some("t128") => Ok(Tile::T128),
        Some("t256") => Ok(Tile::T256),
        _ => bail!("{ENV} must be auto, t128 or t256"),
    }
}

pub(super) fn current() -> Result<Tile> {
    static TILE: OnceLock<Result<Tile, String>> = OnceLock::new();
    match TILE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(tile) => Ok(*tile),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// The 128-token prefill, linear-add and SwiGLU functions, resolved only when the
/// tile can select them and their 256-token counterparts are enabled.
pub(super) struct Kernels<'m, 'ctx> {
    pub(super) tile: Tile,
    pub(super) prefill: Option<Function<'m, 'ctx>>,
    pub(super) linear_add: Option<Function<'m, 'ctx>>,
    pub(super) swiglu: Option<Function<'m, 'ctx>>,
}

pub(super) fn resolve<'m, 'ctx>(
    get: impl Fn(&str) -> Result<Function<'m, 'ctx>>,
    [prefill, linear_add, swiglu]: [bool; 3],
) -> Result<Kernels<'m, 'ctx>> {
    let tile = current()?;
    let load = |enabled: bool, name: &str| -> Result<Option<Function<'m, 'ctx>>> {
        if !enabled || tile == Tile::T256 {
            return Ok(None);
        }
        let function = get(name)?;
        function.set_max_dynamic_shared(SHARED_BYTES_T128)?;
        Ok(Some(function))
    };
    Ok(Kernels {
        tile,
        prefill: load(prefill, PREFILL_T128)?,
        linear_add: load(linear_add, LINEAR_ADD_T128)?,
        swiglu: load(swiglu, SWIGLU_T128)?,
    })
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    /// The 128-token function and its dynamic shared bytes when this forward
    /// selects the 128-token tile.
    pub(super) fn select<'a>(
        &'a self,
        t128: &'a Option<Function<'m, 'ctx>>,
        rows: usize,
    ) -> Option<&'a Function<'m, 'ctx>> {
        (self.tile.tokens(rows) == 128).then_some(t128.as_ref()).flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::{Tile, parse};

    #[test]
    fn defaults_to_auto_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Tile::Auto);
        assert_eq!(parse(Some("t128")).unwrap(), Tile::T128);
        assert_eq!(parse(Some("t256")).unwrap(), Tile::T256);
        for value in ["", "Auto", "128", "t64"] {
            assert!(parse(Some(value)).is_err(), "{value:?}");
        }
    }

    #[test]
    fn auto_uses_the_smaller_tile_below_the_tma_route() {
        assert_eq!(Tile::Auto.tokens(9), 128);
        assert_eq!(Tile::Auto.tokens(1024), 128);
        assert_eq!(Tile::Auto.tokens(1025), 256);
        assert_eq!(Tile::T128.tokens(2048), 128);
        assert_eq!(Tile::T256.tokens(9), 256);
    }
}
