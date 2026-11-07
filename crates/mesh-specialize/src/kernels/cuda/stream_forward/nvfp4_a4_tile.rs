//! Process-fixed token tile for the NVFP4 A4 prefill, linear-add and SwiGLU
//! kernels.
//! NInfer picks smaller token tiles below its TMA route (1024 tokens), so
//! `auto` (default) runs the 128-token variants up to 1024 rows and the
//! 256-token kernels above; `t128` and `t256` pin one tile.
//! `MESH_SPECIALIZE_NVFP4_A4_SMALL=on` additionally routes linear-add and
//! SwiGLU forwards of at most 32 or 64 rows to NInfer's M32/M64 tiles (default
//! `on`, token-identical and sanitizer-clean on 2026-10-10; `off` is the control). The M96 kernel measured 5.7% slower than
//! the 128-token tile at 96 rows on 2026-10-10, so it is not routed.
use super::super::driver::Function;
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NVFP4_A4_TILE";
pub(super) const PREFILL_T128: &str = "nvfp4_a4_prefill_t128";
pub(super) const LINEAR_ADD_T128: &str = "nvfp4_a4_linear_add_prefill_t128";
pub(super) const SWIGLU_T128: &str = "nvfp4_a4_swiglu_prefill_t128";
pub(super) const SHARED_BYTES_T128: u32 = 55_296;
const AUTO_T128_MAX_ROWS: usize = 1024;
const SMALL_ENV: &str = "MESH_SPECIALIZE_NVFP4_A4_SMALL";
/// Default `on` (`off` is the control): route linear-add (MLP down) forwards of
/// 65..`DOWN_T32_MAX_ROWS` rows to the 32-token tile, NInfer's `M32N128`
/// token-tiled schedule (`n5120_k17408.cu:55-57`). At 106 rows the t128 tile
/// runs 40 CTAs on 170 SMs; t32 runs `40 x ceil(rows/32)`. Token-identical and
/// sanitizer-clean on 2026-10-31; prefill -9.3% at 106 rows (BF16 and FP8) and
/// faster at every swept size 65..=255 (findings/nvfp4-down-t32-20261031.md).
const DOWN_T32_ENV: &str = "MESH_SPECIALIZE_NVFP4_DOWN_T32";
const DOWN_T32_MAX_ROWS: usize = 255;
/// Opt-in candidate (`off` default, `t32` or `t64`): route SwiGLU (MLP gate/up)
/// forwards of 65..=255 rows to the small token tile with grid
/// `[channels/8, ceil(rows/tile)]`, as the down route does. At 106 rows the t128
/// SwiGLU tile runs 272 CTAs at 107.8 us per launch; NInfer's gate/up runs 272
/// CTAs of 512 threads at 73.6 us (prefill106-nsys-5e82392666).
const SWIGLU_SMALL_ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_SMALL_TILE";
/// Opt-in candidate (`off` default): run the 128-token SwiGLU tile as
/// `nvfp4_a4_swiglu_prefill_t128w16`, 512 threads (16 warps of one 16-token fragment
/// row) instead of 256 (8 warps of two), NInfer's `M128N128` gate/up warp count
/// (`swiglu/nvfp4/shapes/n34816_k5120/a4.cu`). Same grid, shared window and
/// per-element arithmetic.
const SWIGLU_W16_ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_T128_W16";
const SWIGLU_T128_W16: &str = "nvfp4_a4_swiglu_prefill_t128w16";
/// Threads of the 16-warp SwiGLU tile.
pub(super) const SWIGLU_W16_THREADS: u32 = 512;
/// Default `on` (`off` is the control): run the 128-token SwiGLU tile (65..255 rows) as
/// `nvfp4_a4_swiglu_prefill_t128ldm`: column-outer `ldmatrix.x4`/`x2` code operands,
/// branch-free scales and 64B-swizzled staging instead of scalar `ld.shared.b32` words.
/// ncu at 106 rows: 152.5 -> 123.9 us per launch, bank conflicts 5.03 M -> 0.82 M.
/// Token-identical, sanitizer-clean, prefill 0.945..0.983 across 65..255 rows
/// (findings/nvfp4-swiglu-t128-w16-20261101.md). Same grid, block, shared window and
/// per-element arithmetic.
const SWIGLU_LDM_ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_T128_LDM";
const SWIGLU_T128_LDM: &str = "nvfp4_a4_swiglu_prefill_t128ldm";
/// `on` (default since 2026-11-02, bit-identical, prefill 0.975 / 0.984 at 106 / 192 rows; `off`
/// is the explicit control; requires `SWIGLU_LDM_ENV`): load the t128 gate/up slot as
/// `nvfp4_a4_swiglu_prefill_t128ldm_r128`, NInfer's `nvfp4_a4_mma` K256 layout for a paired
/// `RowPolicy` (two stages, 73,728 B). Same grid, operands and per-element arithmetic.
const SWIGLU_R128_ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128";
const SWIGLU_T128_LDM_R128: &str = "nvfp4_a4_swiglu_prefill_t128ldm_r128";
/// `on` (default since 2026-11-02, bit-identical, prefill 0.987 / 0.981 at 106 / 192 rows; `off`
/// is the explicit control; requires `SWIGLU_R128_ENV`): load the t128 gate/up slot as
/// `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16`, the r128 layout on NInfer's 4 x 4 warp grid
/// (512 threads, 73,728 B, `.maxnreg 128`). Same grid and per-element arithmetic.
const SWIGLU_R128_W16_ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128_W16";
const SWIGLU_T128_LDM_R128_W16: &str = "nvfp4_a4_swiglu_prefill_t128ldm_r128_w16";
const SHARED_T128_R128: u32 = 73_728;
const SMALL_TOKENS: [usize; 2] = [32, 64];
const SMALL_SHARED: [u32; 2] = [34_560, 41_472];
const SMALL_LINEAR_ADD: [&str; 2] = [
    "nvfp4_a4_linear_add_prefill_t32",
    "nvfp4_a4_linear_add_prefill_t64",
];
const SMALL_SWIGLU: [&str; 2] = ["nvfp4_a4_swiglu_prefill_t32", "nvfp4_a4_swiglu_prefill_t64"];
/// Default `on` (`off` is the control): load the `ldmatrix` forms of the four M32/M64
/// entries (column-outer operands, branch-free scales, 64B-swizzled staging), as the
/// promoted t128ldm SwiGLU tile. Covers every small-tile route, including the
/// 65..255-row down route. Token-identical; BF16 prefill 0.953/0.943/0.958/0.950 at
/// 32/64/106/192 rows (findings/nvfp4-small-ldm-20261102.md). Same grids, shared windows
/// and per-token arithmetic.
const SMALL_LDM_ENV: &str = "MESH_SPECIALIZE_NVFP4_SMALL_LDM";
const SMALL_LINEAR_ADD_LDM: [&str; 2] = [
    "nvfp4_a4_linear_add_prefill_t32ldm",
    "nvfp4_a4_linear_add_prefill_t64ldm",
];
/// Opt-in candidate (`off` default, requires the ldm small tiles): load the t32 linear-add
/// slot as `nvfp4_a4_linear_add_prefill_t32ldm_k256`, which stages K256 in two stages
/// (NInfer M32N128 `BlockK 256, Stages 2`) instead of K128 in three: half the mainloop
/// iterations and barriers per launch. Same grid and per-element arithmetic; 46,080 B
/// dynamic shared.
const SMALL_K256_ENV: &str = "MESH_SPECIALIZE_NVFP4_SMALL_K256";
const LINEAR_ADD_T32_K256: &str = "nvfp4_a4_linear_add_prefill_t32ldm_k256";
const SHARED_T32_K256: u32 = 46_080;
/// `on` (default since 2026-11-02, bit-identical, prefill 0.88-0.955 at 32..192 rows; `off` is
/// the explicit control; requires the ldm small tiles; takes precedence over `SMALL_K256_ENV`,
/// which therefore applies only with `off`): load the t32 and t64 linear-add slots as
/// `nvfp4_a4_linear_add_prefill_t32ldm_r128` / `_t64ldm_r128`, NInfer's `nvfp4_a4_mma` K256 layout
/// (128-byte code rows, chunk XOR `row & 7`, 16-byte scale copies, two stages). Same grid and
/// per-element arithmetic; 46,080 / 55,296 B dynamic shared.
const SMALL_R128_ENV: &str = "MESH_SPECIALIZE_NVFP4_SMALL_R128";
const LINEAR_ADD_T32_R128: &str = "nvfp4_a4_linear_add_prefill_t32ldm_r128";
const SHARED_T32_R128: u32 = 46_080;
/// The t64 linear-add slot under the same switch (33..64-row prefill).
const LINEAR_ADD_T64_R128: &str = "nvfp4_a4_linear_add_prefill_t64ldm_r128";
/// Opt-in (`off` default, applies with `SMALL_R128_ENV` on): the r128 down entries with each K64
/// step's A and W fragments loaded before its MMAs (NInfer's order). Same shared bytes.
const SMALL_R128_HOIST_ENV: &str = "MESH_SPECIALIZE_NVFP4_SMALL_R128_HOIST";
const LINEAR_ADD_R128_HOIST: [&str; 2] = [
    "nvfp4_a4_linear_add_prefill_t32ldm_r128h",
    "nvfp4_a4_linear_add_prefill_t64ldm_r128h",
];
const SHARED_T64_R128: u32 = 55_296;
const SMALL_SWIGLU_LDM: [&str; 2] = [
    "nvfp4_a4_swiglu_prefill_t32ldm",
    "nvfp4_a4_swiglu_prefill_t64ldm",
];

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

fn parse_small(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        _ => bail!("{SMALL_ENV} must be on or off"),
    }
}

fn down_t32_enabled() -> Result<bool> {
    static DOWN_T32: OnceLock<Result<bool, String>> = OnceLock::new();
    match DOWN_T32.get_or_init(|| match std::env::var(DOWN_T32_ENV) {
        Ok(value) => parse_down_t32(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_down_t32(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn swiglu_small_tile() -> Result<Option<usize>> {
    static TILE: OnceLock<Result<Option<usize>, String>> = OnceLock::new();
    match TILE.get_or_init(|| match std::env::var(SWIGLU_SMALL_ENV) {
        Ok(value) => parse_swiglu_small(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_swiglu_small(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(index) => Ok(*index),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Index into `SMALL_TOKENS` of the selected SwiGLU small tile, if any.
fn parse_swiglu_small(value: Option<&str>) -> Result<Option<usize>> {
    match value {
        None | Some("off") => Ok(None),
        Some("t32") => Ok(Some(0)),
        Some("t64") => Ok(Some(1)),
        _ => bail!("{SWIGLU_SMALL_ENV} must be off, t32 or t64"),
    }
}

fn swiglu_w16_enabled() -> Result<bool> {
    static W16: OnceLock<Result<bool, String>> = OnceLock::new();
    match W16.get_or_init(|| match std::env::var(SWIGLU_W16_ENV) {
        Ok(value) => parse_swiglu_w16(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_swiglu_w16(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn small_r128_enabled() -> Result<bool> {
    static SMALL_R128: OnceLock<Result<bool, String>> = OnceLock::new();
    match SMALL_R128.get_or_init(|| match std::env::var(SMALL_R128_ENV) {
        Ok(value) => parse_small_r128(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_small_r128(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_small_r128(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        _ => bail!("{SMALL_R128_ENV} must be on or off"),
    }
}

fn small_r128_hoist_enabled() -> Result<bool> {
    static HOIST: OnceLock<Result<bool, String>> = OnceLock::new();
    match HOIST.get_or_init(|| match std::env::var(SMALL_R128_HOIST_ENV) {
        Ok(value) => parse_small_r128_hoist(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_small_r128_hoist(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_small_r128_hoist(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        _ => bail!("{SMALL_R128_HOIST_ENV} must be on or off"),
    }
}

fn small_k256_enabled() -> Result<bool> {
    static SMALL_K256: OnceLock<Result<bool, String>> = OnceLock::new();
    match SMALL_K256.get_or_init(|| match std::env::var(SMALL_K256_ENV) {
        Ok(value) => parse_small_k256(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_small_k256(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_small_k256(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        _ => bail!("{SMALL_K256_ENV} must be on or off"),
    }
}

fn small_ldm_enabled() -> Result<bool> {
    static SMALL_LDM: OnceLock<Result<bool, String>> = OnceLock::new();
    match SMALL_LDM.get_or_init(|| match std::env::var(SMALL_LDM_ENV) {
        Ok(value) => parse_small_ldm(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_small_ldm(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_small_ldm(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        _ => bail!("{SMALL_LDM_ENV} must be on or off"),
    }
}

fn swiglu_ldm_enabled() -> Result<bool> {
    static LDM: OnceLock<Result<bool, String>> = OnceLock::new();
    match LDM.get_or_init(|| match std::env::var(SWIGLU_LDM_ENV) {
        Ok(value) => parse_swiglu_ldm(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_swiglu_ldm(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn swiglu_r128_enabled() -> Result<bool> {
    static SWIGLU_R128: OnceLock<Result<bool, String>> = OnceLock::new();
    match SWIGLU_R128.get_or_init(|| match std::env::var(SWIGLU_R128_ENV) {
        Ok(value) => parse_swiglu_r128(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_swiglu_r128(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn swiglu_r128_w16_enabled() -> Result<bool> {
    static SWIGLU_R128_W16: OnceLock<Result<bool, String>> = OnceLock::new();
    match SWIGLU_R128_W16.get_or_init(|| match std::env::var(SWIGLU_R128_W16_ENV) {
        Ok(value) => parse_swiglu_r128_w16(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_swiglu_r128_w16(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_swiglu_r128_w16(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        _ => bail!("{SWIGLU_R128_W16_ENV} must be on or off"),
    }
}

fn parse_swiglu_r128(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        _ => bail!("{SWIGLU_R128_ENV} must be on or off"),
    }
}

fn parse_swiglu_ldm(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        _ => bail!("{SWIGLU_LDM_ENV} must be on or off"),
    }
}

fn parse_swiglu_w16(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        _ => bail!("{SWIGLU_W16_ENV} must be on or off"),
    }
}

fn parse_down_t32(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        _ => bail!("{DOWN_T32_ENV} must be on or off"),
    }
}

fn small_enabled() -> Result<bool> {
    static SMALL: OnceLock<Result<bool, String>> = OnceLock::new();
    match SMALL.get_or_init(|| match std::env::var(SMALL_ENV) {
        Ok(value) => parse_small(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse_small(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => Err(anyhow!(error.clone())),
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
    /// M32/M64 linear-add and SwiGLU functions under the small-tile switch.
    pub(super) small_linear_add: [Option<Function<'m, 'ctx>>; 2],
    /// Dynamic shared bytes of each `small_linear_add` slot (the K256 t32 entry differs).
    pub(super) small_linear_add_shared: [u32; 2],
    pub(super) small_swiglu: [Option<Function<'m, 'ctx>>; 2],
    /// Route of 65..=255-row linear-add forwards to the t32 tile (default on).
    pub(super) down_t32: bool,
    /// `SMALL_TOKENS` index for 65..=255-row SwiGLU forwards (default none).
    pub(super) swiglu_small: Option<usize>,
    /// 512-thread form of the 128-token SwiGLU tile, when its switch is on.
    pub(super) swiglu_w16: Option<Function<'m, 'ctx>>,
    /// `ldmatrix`-operand form of the 128-token SwiGLU tile, when its switch is on.
    pub(super) swiglu_ldm: Option<Function<'m, 'ctx>>,
    /// Dynamic shared bytes of `swiglu_ldm` (73,728 for the r128 forms, else 55,296).
    pub(super) swiglu_ldm_shared: u32,
    /// Block threads of `swiglu_ldm` (512 for the r128 w16 form, else 256).
    pub(super) swiglu_ldm_threads: u32,
}

pub(super) fn resolve<'m, 'ctx>(
    get: impl Fn(&str) -> Result<Function<'m, 'ctx>>,
    [prefill, linear_add, swiglu]: [bool; 3],
) -> Result<Kernels<'m, 'ctx>> {
    let tile = current()?;
    let load_with =
        |enabled: bool, name: &str, shared: u32| -> Result<Option<Function<'m, 'ctx>>> {
            if !enabled || tile == Tile::T256 {
                return Ok(None);
            }
            let function = get(name)?;
            function.set_max_dynamic_shared(shared)?;
            Ok(Some(function))
        };
    let load = |enabled: bool, name: &str| load_with(enabled, name, SHARED_BYTES_T128);
    let swiglu_r128 = swiglu && swiglu_ldm_enabled()? && swiglu_r128_enabled()?;
    let (swiglu_ldm_name, swiglu_ldm_shared, swiglu_ldm_threads) =
        if swiglu_r128 && swiglu_r128_w16_enabled()? {
            (
                super::nvfp4_swiglu_prefill::r128_w16_name(SWIGLU_T128_LDM_R128_W16)?,
                SHARED_T128_R128,
                SWIGLU_W16_THREADS,
            )
        } else if swiglu_r128 {
            (SWIGLU_T128_LDM_R128, SHARED_T128_R128, 256)
        } else {
            (SWIGLU_T128_LDM, SHARED_BYTES_T128, 256)
        };
    let small = small_enabled()?;
    let small_ldm = small_ldm_enabled()?;
    let small_names = if small_ldm {
        (SMALL_LINEAR_ADD_LDM, SMALL_SWIGLU_LDM)
    } else {
        (SMALL_LINEAR_ADD, SMALL_SWIGLU)
    };
    let (linear_add_names, linear_add_shared) = if small_ldm && small_r128_enabled()? {
        let hoist = small_r128_hoist_enabled()?;
        let t32 = super::nvfp4_linear_add_prefill::r128_t32_name(LINEAR_ADD_T32_R128, hoist)?;
        (
            if hoist {
                LINEAR_ADD_R128_HOIST
            } else {
                [t32, LINEAR_ADD_T64_R128]
            },
            [SHARED_T32_R128, SHARED_T64_R128],
        )
    } else if small_ldm && small_k256_enabled()? {
        (
            [LINEAR_ADD_T32_K256, SMALL_LINEAR_ADD_LDM[1]],
            [SHARED_T32_K256, SMALL_SHARED[1]],
        )
    } else {
        (small_names.0, SMALL_SHARED)
    };
    let load_small = |enabled: bool,
                      names: [&str; 2],
                      shared: [u32; 2]|
     -> Result<[Option<Function<'m, 'ctx>>; 2]> {
        let mut functions = [None, None];
        if enabled && small {
            for (slot, (name, bytes)) in functions.iter_mut().zip(names.into_iter().zip(shared)) {
                let function = get(name)?;
                function.set_max_dynamic_shared(bytes)?;
                *slot = Some(function);
            }
        }
        Ok(functions)
    };
    Ok(Kernels {
        tile,
        prefill: load(prefill, PREFILL_T128)?,
        linear_add: load(linear_add, LINEAR_ADD_T128)?,
        swiglu: load(swiglu, SWIGLU_T128)?,
        small_linear_add: load_small(linear_add, linear_add_names, linear_add_shared)?,
        small_linear_add_shared: linear_add_shared,
        small_swiglu: load_small(swiglu, small_names.1, SMALL_SHARED)?,
        down_t32: down_t32_enabled()?,
        swiglu_small: swiglu_small_tile()?,
        swiglu_w16: load(swiglu && swiglu_w16_enabled()?, SWIGLU_T128_W16)?,
        swiglu_ldm: load_with(
            swiglu && swiglu_ldm_enabled()?,
            swiglu_ldm_name,
            swiglu_ldm_shared,
        )?,
        swiglu_ldm_shared,
        swiglu_ldm_threads,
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
        (self.tile.tokens(rows) == 128)
            .then_some(t128.as_ref())
            .flatten()
    }

    /// The smallest resolved M32/M64 function covering `rows` from `small` (whose slots
    /// need `shared` dynamic bytes), with its token tile and dynamic shared bytes.
    pub(super) fn select_small<'a>(
        &'a self,
        small: &'a [Option<Function<'m, 'ctx>>; 2],
        shared: [u32; 2],
        rows: usize,
    ) -> Option<(&'a Function<'m, 'ctx>, usize, u32)> {
        let index = SMALL_TOKENS.iter().position(|&tokens| rows <= tokens)?;
        let function = small[index].as_ref()?;
        Some((function, SMALL_TOKENS[index], shared[index]))
    }

    /// Dynamic shared bytes of the M32/M64 SwiGLU slots.
    pub(super) const fn small_swiglu_shared(&self) -> [u32; 2] {
        SMALL_SHARED
    }

    /// The t32 linear-add function for 65..=255 rows when the down-t32
    /// route is on; the kernel's grid is `[n/128, ceil(rows/32), 1]`.
    pub(super) fn select_down_t32<'a>(
        &'a self,
        rows: usize,
    ) -> Option<(&'a Function<'m, 'ctx>, usize, u32)> {
        if !self.down_t32 || !(SMALL_TOKENS[1] + 1..=DOWN_T32_MAX_ROWS).contains(&rows) {
            return None;
        }
        let function = self.small_linear_add[0].as_ref()?;
        Some((function, SMALL_TOKENS[0], self.small_linear_add_shared[0]))
    }

    /// The selected small SwiGLU function for 65..=255 rows under the opt-in
    /// route; the kernel's grid is `[channels/8, ceil(rows/tile), 1]`.
    pub(super) fn select_swiglu_small_tile<'a>(
        &'a self,
        rows: usize,
    ) -> Option<(&'a Function<'m, 'ctx>, usize, u32)> {
        let index = self.swiglu_small?;
        if !(SMALL_TOKENS[1] + 1..=DOWN_T32_MAX_ROWS).contains(&rows) {
            return None;
        }
        let function = self.small_swiglu[index].as_ref()?;
        Some((function, SMALL_TOKENS[index], SMALL_SHARED[index]))
    }
}

#[cfg(test)]
mod tests {
    use super::{Tile, parse, parse_small};

    #[test]
    fn down_t32_defaults_on() {
        assert!(super::parse_down_t32(None).unwrap());
        assert!(!super::parse_down_t32(Some("off")).unwrap());
        assert!(super::parse_down_t32(Some("on")).unwrap());
        assert!(super::parse_down_t32(Some("1")).is_err());
    }

    #[test]
    fn small_r128_hoist_defaults_off() {
        assert!(!super::parse_small_r128_hoist(None).unwrap());
        assert!(super::parse_small_r128_hoist(Some("on")).unwrap());
        assert!(super::parse_small_r128_hoist(Some("1")).is_err());
    }

    #[test]
    fn small_r128_defaults_on() {
        assert!(super::parse_small_r128(None).unwrap());
        assert!(!super::parse_small_r128(Some("off")).unwrap());
        assert!(super::parse_small_r128(Some("on")).unwrap());
        assert!(super::parse_small_r128(Some("1")).is_err());
    }

    #[test]
    fn small_k256_defaults_off() {
        assert!(!super::parse_small_k256(None).unwrap());
        assert!(!super::parse_small_k256(Some("off")).unwrap());
        assert!(super::parse_small_k256(Some("on")).unwrap());
        assert!(super::parse_small_k256(Some("1")).is_err());
    }

    #[test]
    fn small_ldm_defaults_on() {
        assert!(super::parse_small_ldm(None).unwrap());
        assert!(!super::parse_small_ldm(Some("off")).unwrap());
        assert!(super::parse_small_ldm(Some("on")).unwrap());
        assert!(super::parse_small_ldm(Some("1")).is_err());
    }

    #[test]
    fn swiglu_r128_w16_defaults_on() {
        assert!(super::parse_swiglu_r128_w16(None).unwrap());
        assert!(!super::parse_swiglu_r128_w16(Some("off")).unwrap());
        assert!(super::parse_swiglu_r128_w16(Some("on")).unwrap());
        assert!(super::parse_swiglu_r128_w16(Some("1")).is_err());
    }

    #[test]
    fn swiglu_r128_defaults_on() {
        assert!(super::parse_swiglu_r128(None).unwrap());
        assert!(!super::parse_swiglu_r128(Some("off")).unwrap());
        assert!(super::parse_swiglu_r128(Some("on")).unwrap());
        assert!(super::parse_swiglu_r128(Some("1")).is_err());
    }

    #[test]
    fn swiglu_ldm_defaults_on() {
        assert!(super::parse_swiglu_ldm(None).unwrap());
        assert!(!super::parse_swiglu_ldm(Some("off")).unwrap());
        assert!(super::parse_swiglu_ldm(Some("on")).unwrap());
        assert!(super::parse_swiglu_ldm(Some("1")).is_err());
    }

    #[test]
    fn swiglu_w16_defaults_off() {
        assert!(!super::parse_swiglu_w16(None).unwrap());
        assert!(!super::parse_swiglu_w16(Some("off")).unwrap());
        assert!(super::parse_swiglu_w16(Some("on")).unwrap());
        assert!(super::parse_swiglu_w16(Some("1")).is_err());
    }

    #[test]
    fn swiglu_small_tile_defaults_off() {
        assert_eq!(super::parse_swiglu_small(None).unwrap(), None);
        assert_eq!(super::parse_swiglu_small(Some("off")).unwrap(), None);
        assert_eq!(super::parse_swiglu_small(Some("t32")).unwrap(), Some(0));
        assert_eq!(super::parse_swiglu_small(Some("t64")).unwrap(), Some(1));
        assert!(super::parse_swiglu_small(Some("on")).is_err());
    }

    #[test]
    fn small_tiles_default_on() {
        assert!(parse_small(None).unwrap());
        assert!(parse_small(Some("on")).unwrap());
        assert!(!parse_small(Some("off")).unwrap());
        assert!(parse_small(Some("1")).is_err());
    }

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
