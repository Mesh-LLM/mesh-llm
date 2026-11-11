//! Tensor-map (TMA) form of the FP8 A8 prefill projection, after NInfer
//! d44ab584 `Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>` (three TMA stages).
//!
//! `MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=tma` (default) launches
//! `fp8_a8_prefill_tma` wherever `fp8_a8_prefill_ninfer` is admitted; the kernel
//! keeps that tile, K order and epilogue, so outputs are bit-identical (tokens
//! checked 2026-10-09). `cp-async` keeps the cooperative-copy kernel. Activation buffers differ between
//! projections, so maps are encoded on first use per (address, rows, width,
//! box rows) and cached; prefill forwards run eagerly, never under graph capture.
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
//!
//! `MESH_SPECIALIZE_FP8_PREFILL_LARGE=t128r256` (default; `off` disables it) launches NInfer's "Bulk"
//! 128x256 tile (`fp8_a8_prefill_tma_mxf8_t128r256`, 64x64 warp tiles, two stages, and its
//! `_pair` entry) for chunks of at least `MESH_SPECIALIZE_FP8_PREFILL_LARGE_ROWS` rows
//! (default 512) whose output widths are multiples of 256; other chunks keep the default
//! tile. Same MMA, but NOT bit-identical to `t64r128`: on 2026-11-07 (RTX 5090, evidence
//! `fp8-triple-diagnostic-ab-galaxy-20261107-v2`) the default and `LARGE=off` generated
//! different tokens at 512 rows (bf16 KV from index 24, fp8 KV from index 0). The triple
//! entry has only the `t64r128` form, so `triple_tile` declines every chunk where a default
//! Q, K or V launch would take this tile. It needs the mxf8f6f4 MMA and the `t64r128` base
//! tile: by default it steps aside when another MMA or tile is selected, and an explicit
//! `t128r256` there is an error. w71 measured identical tokens at its 1,024-row threshold
//! and prefill 163.7 -> 144.8 ms at 2K, 736.9 -> 660.5 ms at 8K.
//!
//! `MESH_SPECIALIZE_FP8_PREFILL_N5120_T64R64=k6144|on` (default `off`) launches the 64x64 tile
//! `fp8_a8_prefill_tma_mxf8_t64r64` (NInfer 2c94555b `Fp8A8T64R64K128`) for N=5120 projections
//! at 65..=128 rows: 160 CTAs instead of 80 at 106 rows. `k6144` routes only K=6144 (NInfer's
//! choice); `on` also routes K=17408, where NInfer splits K and this keeps the full K loop. Same
//! warp tile, fragments, MMA, K order and epilogue as the mxf8 `t64r128` entry: bit-identical.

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
use super::fp8_prefill_triple::ENV as TRIPLE_ENV;
#[cfg(test)]
use super::fp8_prefill_triple::parse as parse_triple;
const TRIPLE_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_triple";
/// Opt-in producer-warp form of the mxf8 `t64r128` single, pair and triple entries
/// (NInfer `fp8_a8_tma_mma` with `kProducerThreads = 32`): bit-identical, 288 threads.
const T64_MAINLOOP_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP";
const PRODUCER_KERNELS: [&str; 3] = [
    "fp8_a8_prefill_tma_mxf8_producer",
    "fp8_a8_prefill_tma_mxf8_pair_producer",
    "fp8_a8_prefill_tma_mxf8_triple_producer",
];
const PRODUCER_THREADS: u32 = 288;
const N5120_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_N5120_T64R64";
const N5120_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_t64r64";
/// 1,024 of alignment slack, three stages of 64x128 + 64x128 bytes, 64 of mbarriers.
const N5120_SHARED: u32 = 1024 + 3 * (64 * 128 + 64 * 128) + 64;
const _: () = assert!(N5120_SHARED == 50_240 && N5120_SHARED > 48 * 1024);
/// Tokens and weight rows of the 64x64 tile; 2x2 warps.
const N5120_TILE: [usize; 2] = [64, 64];
const N5120_THREADS: u32 = 128;
const LARGE_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_LARGE";
const LARGE_ROWS_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_LARGE_ROWS";
const LARGE_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_t128r256";
const LARGE_PAIR_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_t128r256_pair";
/// Tokens and weight rows of the large tile (the TMA boxes `[128, 128]` and `[128, 256]`).
const LARGE_TOKENS: usize = 128;
const LARGE_TILE_ROWS: usize = 256;
const LARGE_THREADS: u32 = 256;
/// 1,024 of alignment slack, two stages of 128x128 + 256x128 bytes, 64 of mbarriers.
const LARGE_SHARED: u32 = 1024 + 2 * (128 * 128 + 256 * 128) + 64;
const _: () = assert!(LARGE_SHARED == 99_392 && LARGE_SHARED <= 101_376);
/// Smallest chunk the large tile takes by default; chunks are capped at 2,048 rows.
const LARGE_DEFAULT_ROWS: usize = 512;

/// Large-tile setting: the row threshold, and whether `t128r256` was set explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LargeSetting {
    threshold: usize,
    explicit: bool,
}

/// `t128r256` (the default when unset) enables the large tile for chunks of at least
/// `rows` rows (default 512, bounded by the 9..=2048 A8 admission range); `off`
/// returns `None`.
fn parse_large(value: Option<&str>, rows: Option<&str>) -> Result<Option<LargeSetting>> {
    let explicit = match value {
        Some("off") => return Ok(None),
        None => false,
        Some("t128r256") => true,
        Some(other) => bail!("{LARGE_ENV} must be off or t128r256, got {other:?}"),
    };
    let threshold = match rows {
        None => LARGE_DEFAULT_ROWS,
        Some(text) => match text.parse::<usize>() {
            Ok(threshold @ 9..=2048) => threshold,
            _ => bail!("{LARGE_ROWS_ENV} must be 9..=2048, got {text:?}"),
        },
    };
    Ok(Some(LargeSetting {
        threshold,
        explicit,
    }))
}

fn current_large() -> Result<Option<LargeSetting>> {
    static VALUE: OnceLock<std::result::Result<Option<LargeSetting>, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let value = std::env::var(LARGE_ENV).ok();
            let rows = std::env::var(LARGE_ROWS_ENV).ok();
            parse_large(value.as_deref(), rows.as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Whether a `rows`-token chunk with these output widths takes the large tile: the switch
/// is on, the chunk reaches the threshold and every width fills whole 256-row tiles.
fn takes_large(threshold: Option<usize>, rows: usize, channels: &[usize]) -> bool {
    threshold.is_some_and(|threshold| rows >= threshold)
        && !channels.is_empty()
        && channels
            .iter()
            .all(|&width| width > 0 && width.is_multiple_of(LARGE_TILE_ROWS))
}

/// Whether the triple must decline a chunk: some default Q single or K/V launch takes the
/// large tile. A K/V pair takes it only when both widths would alone, so checking each
/// width separately covers the single (`tile`) and pair (`pair_tile`) paths.
fn triple_declines(threshold: Option<usize>, rows: usize, channels: [usize; 3]) -> bool {
    channels
        .iter()
        .any(|&width| takes_large(threshold, rows, &[width]))
}

/// CTAs of a TokenFast grid over `channels` output rows (one 1-D block per tile).
const fn tiles(rows: usize, channels: usize, tokens: usize, tile_rows: usize) -> usize {
    channels / tile_rows * rows.div_ceil(tokens)
}

/// Cache key of a tensor map; the box rows separate the 64/128 and 128/256 boxes that one
/// buffer can need within a process.
fn map_key(address: u64, rows: usize, width: usize, box_rows: u32) -> [u64; 4] {
    [address, rows as u64, width as u64, u64::from(box_rows)]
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

/// `off` (default) keeps the 256-thread `t64r128` entries; `on` loads their producer-warp forms.
fn parse_t64_mainloop(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{T64_MAINLOOP_ENV} must be on or off, got {other:?}"),
    }
}

/// Input widths the 64x64 N=5120 tile takes: `off` (default) none, `k6144` the K=6144
/// projections only, `on` K=6144 and K=17408.
fn parse_n5120(value: Option<&str>) -> Result<&'static [usize]> {
    match value {
        None | Some("off") => Ok(&[]),
        Some("k6144") => Ok(&[6144]),
        Some("on") => Ok(&[6144, 17_408]),
        Some(other) => bail!("{N5120_ENV} must be off, k6144 or on, got {other:?}"),
    }
}

/// N=5120 at 65..=128 rows with an enabled input width: NInfer 2c94555b runs K=6144 there on
/// `Fp8A8T64R64K128` (`projection/fp8/shapes/n5120_k6144.cu:36-37`).
fn takes_n5120(widths: &[usize], rows: usize, channels: usize, width: usize) -> bool {
    channels == 5120 && matches!(rows, 65..=128) && widths.contains(&width)
}

/// The 64x64 entry and its widths, `None` when the switch is off. `supported` is the mxf8f6f4
/// MMA on the `t64r128` base tile, whose arithmetic the 64x64 tile reproduces.
fn load_n5120<'m, 'ctx>(
    module: &'m Module<'ctx>,
    supported: bool,
) -> Result<Option<(Function<'m, 'ctx>, &'static [usize])>> {
    let widths = parse_n5120(std::env::var(N5120_ENV).ok().as_deref())?;
    if widths.is_empty() {
        return Ok(None);
    }
    if !supported {
        bail!("{N5120_ENV} needs the mxf8f6f4 MMA and the t64r128 tile");
    }
    let function = module.function(N5120_KERNEL)?;
    function.set_max_dynamic_shared(N5120_SHARED)?;
    Ok(Some((function, widths)))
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

/// Large-tile entries (`MESH_SPECIALIZE_FP8_PREFILL_LARGE=t128r256`) and their threshold.
pub(super) struct Large<'m, 'ctx> {
    function: Function<'m, 'ctx>,
    /// Loaded only when the default pair entry is on.
    pair: Option<Function<'m, 'ctx>>,
    threshold: usize,
}

impl<'m, 'ctx> Large<'m, 'ctx> {
    /// `None` when `MESH_SPECIALIZE_FP8_PREFILL_LARGE=off`, or when the default setting
    /// meets an unsupported base. `supported` is the mxf8f6f4 MMA on the `t64r128` base
    /// tile (the large tile's bit-identity control); `pair` loads the two-matrix entry
    /// alongside the default pair.
    fn load(module: &'m Module<'ctx>, supported: bool, pair: bool) -> Result<Option<Self>> {
        let Some(LargeSetting {
            threshold,
            explicit,
        }) = current_large()?
        else {
            return Ok(None);
        };
        if !supported {
            if explicit {
                bail!("{LARGE_ENV}=t128r256 needs the mxf8f6f4 MMA and the t64r128 tile");
            }
            return Ok(None);
        }
        let function = module.function(LARGE_KERNEL)?;
        function.set_max_dynamic_shared(LARGE_SHARED)?;
        let pair = if pair {
            let pair = module.function(LARGE_PAIR_KERNEL)?;
            pair.set_max_dynamic_shared(LARGE_SHARED)?;
            Some(pair)
        } else {
            None
        };
        Ok(Some(Self {
            function,
            pair,
            threshold,
        }))
    }
}

/// One launchable tile: kernel, dynamic shared bytes, tokens, weight rows, threads.
#[derive(Clone, Copy)]
pub(super) struct Tile<'f, 'm, 'ctx> {
    pub(super) function: &'f Function<'m, 'ctx>,
    pub(super) shared: u32,
    pub(super) tokens: usize,
    pub(super) rows: usize,
    pub(super) threads: u32,
}

impl Tile<'_, '_, '_> {
    /// CTAs covering `rows` tokens over `channels` output rows.
    pub(super) const fn tiles(&self, rows: usize, channels: usize) -> usize {
        tiles(rows, channels, self.tokens, self.rows)
    }
}

/// TMA kernel handle plus the lazily encoded maps.
pub(super) struct Fp8Tma<'m, 'ctx> {
    pub(super) tail: Option<super::fp8_gemm_tail::Tail<'m, 'ctx>>,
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
    /// 128x256 tile for large chunks (`MESH_SPECIALIZE_FP8_PREFILL_LARGE=t128r256`).
    large: Option<Large<'m, 'ctx>>,
    /// 64x64 tile and its input widths for N=5120 short chunks
    /// (`MESH_SPECIALIZE_FP8_PREFILL_N5120_T64R64`).
    n5120: Option<(Function<'m, 'ctx>, &'static [usize])>,
    context: &'ctx Context,
    maps: RefCell<HashMap<[u64; 4], Buffer<'ctx>>>,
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
        let pair_supported = mma != Mma::Legacy && tile == 0 && stages == 3;
        let producer = parse_t64_mainloop(std::env::var(T64_MAINLOOP_ENV).ok().as_deref())?;
        if producer && !pair_supported {
            bail!("{T64_MAINLOOP_ENV}=on needs the mxf8f6f4 MMA, the t64r128 tile and 3 stages");
        }
        let wait_hint = crate::kernels::fp8_prefill_wait_hint::process_flag()?;
        if wait_hint && (producer || !pair_supported) {
            bail!(
                "{}=on needs the 256-thread mxf8f6f4 t64r128 3-stage pair ({T64_MAINLOOP_ENV} off)",
                crate::kernels::fp8_prefill_wait_hint::ENV
            );
        }
        let [name, pair_kernel, triple_kernel] = if producer {
            PRODUCER_KERNELS
        } else if wait_hint {
            [
                name,
                crate::kernels::fp8_prefill_wait_hint::KERNEL,
                TRIPLE_KERNEL,
            ]
        } else {
            [name, PAIR_KERNEL, TRIPLE_KERNEL]
        };
        let threads = if producer { PRODUCER_THREADS } else { threads };
        let function = module.function(name)?;
        function.set_max_dynamic_shared(shared)?;
        let pair_env = std::env::var(PAIR_ENV).ok();
        if pair_env.as_deref() == Some("on") && !pair_supported {
            bail!("{PAIR_ENV}=on needs the mxf8f6f4 MMA, the t64r128 tile and 3 stages");
        }
        let pair = if parse_pair(pair_env.as_deref())? && pair_supported {
            let pair = module.function(pair_kernel)?;
            pair.set_max_dynamic_shared(shared)?;
            Some(pair)
        } else {
            None
        };
        let triple_on = super::fp8_prefill_triple::current()?;
        if triple_on && !pair_supported {
            bail!("{TRIPLE_ENV}=on needs the mxf8f6f4 MMA, the t64r128 tile and 3 stages");
        }
        let triple = if triple_on {
            let triple = module.function(triple_kernel)?;
            triple.set_max_dynamic_shared(shared)?;
            Some(triple)
        } else {
            None
        };
        let large = Large::load(module, mma != Mma::Legacy && tile == 0, pair.is_some())?;
        let n5120 = load_n5120(module, mma != Mma::Legacy && tile == 0)?;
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
            tail: super::fp8_gemm_tail::Tail::load(module)?,
            function,
            shared,
            tokens,
            rows,
            threads,
            splitk,
            raw: parse_raw(std::env::var(RAW_ENV).ok().as_deref())?,
            pair,
            triple,
            large,
            n5120,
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
        let key = map_key(address, rows, width, box_rows);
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

impl<'m, 'ctx> Fp8Tma<'m, 'ctx> {
    const fn default_tile<'f>(&self, function: &'f Function<'m, 'ctx>) -> Tile<'f, 'm, 'ctx> {
        Tile {
            function,
            shared: self.shared,
            tokens: self.tokens,
            rows: self.rows,
            threads: self.threads,
        }
    }

    fn large_tile<'f>(
        &self,
        function: &'f Function<'m, 'ctx>,
        rows: usize,
        channels: &[usize],
    ) -> Option<Tile<'f, 'm, 'ctx>> {
        let large = self.large.as_ref()?;
        takes_large(Some(large.threshold), rows, channels).then_some(Tile {
            function,
            shared: LARGE_SHARED,
            tokens: LARGE_TOKENS,
            rows: LARGE_TILE_ROWS,
            threads: LARGE_THREADS,
        })
    }

    /// The 64x64 tile when it is loaded and the projection is [`takes_n5120`].
    fn n5120_tile(&self, rows: usize, channels: usize, width: usize) -> Option<Tile<'_, 'm, 'ctx>> {
        let (function, widths) = self.n5120.as_ref()?;
        takes_n5120(widths, rows, channels, width).then_some(Tile {
            function,
            shared: N5120_SHARED,
            tokens: N5120_TILE[0],
            rows: N5120_TILE[1],
            threads: N5120_THREADS,
        })
    }

    /// Single-matrix tile for a `rows`-token chunk with `channels` outputs over `width` inputs:
    /// the large tile when it applies, then the opt-in 64x64 N=5120 tile, else the configured
    /// tile when `channels` fills its rows.
    pub(super) fn tile(
        &self,
        rows: usize,
        channels: usize,
        width: usize,
    ) -> Option<Tile<'_, 'm, 'ctx>> {
        if let Some(large) = &self.large
            && let Some(tile) = self.large_tile(&large.function, rows, &[channels])
        {
            return Some(tile);
        }
        if let Some(tile) = self.n5120_tile(rows, channels, width) {
            return Some(tile);
        }
        channels
            .is_multiple_of(self.rows)
            .then(|| self.default_tile(&self.function))
    }

    /// Two-matrix tile, `None` when the pair entry is off. The caller still checks that
    /// every width fills the returned tile's rows.
    pub(super) fn pair_tile(
        &self,
        rows: usize,
        channels: [usize; 2],
    ) -> Option<Tile<'_, 'm, 'ctx>> {
        let pair = self.pair.as_ref()?;
        if let Some(large) = self.large.as_ref().and_then(|large| large.pair.as_ref())
            && let Some(tile) = self.large_tile(large, rows, &channels)
        {
            return Some(tile);
        }
        Some(self.default_tile(pair))
    }

    /// Three-matrix tile (default geometry only) for Q, K and V widths `channels`; `None` when
    /// the triple entry is off or [`triple_declines`] the chunk, so the default path runs.
    pub(super) fn triple_tile(
        &self,
        rows: usize,
        channels: [usize; 3],
    ) -> Option<Tile<'_, 'm, 'ctx>> {
        let triple = self.triple.as_ref()?;
        let threshold = self.large.as_ref().map(|large| large.threshold);
        let tile = self.default_tile(triple);
        (!triple_declines(threshold, rows, channels)).then_some(tile)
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

    /// Execution-report record of the N=5120 64x64 switch (`[registers, local bytes]` when on).
    pub(super) fn n5120_report(&self) -> serde_json::Value {
        let resources = self.n5120.as_ref().map(|(function, _)| {
            function
                .resources()
                .map(|r| [r.registers, r.local_bytes])
                .ok()
        });
        let widths = self.n5120.as_ref().map_or(&[][..], |(_, widths)| *widths);
        serde_json::json!({
            "env": N5120_ENV,
            "kernel": N5120_KERNEL,
            "channels": 5120,
            "rows": [65, 128],
            "widths": widths,
            "resources": resources,
        })
    }
}

#[cfg(test)]
#[path = "fp8_prefill_tma/triple_large_tests.rs"]
mod triple_large_tests;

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
    fn t64_mainloop_defaults_off_and_rejects_junk() {
        assert!(!super::parse_t64_mainloop(None).unwrap());
        assert!(!super::parse_t64_mainloop(Some("off")).unwrap());
        assert!(super::parse_t64_mainloop(Some("on")).unwrap());
        assert!(super::parse_t64_mainloop(Some("1")).is_err());
    }

    #[test]
    fn n5120_defaults_off_and_rejects_junk() {
        use super::parse_n5120;
        assert!(parse_n5120(None).unwrap().is_empty());
        assert!(parse_n5120(Some("off")).unwrap().is_empty());
        assert_eq!(parse_n5120(Some("k6144")).unwrap(), &[6144]);
        assert_eq!(parse_n5120(Some("on")).unwrap(), &[6144, 17_408]);
        for junk in ["", "1", "ON", "t64r64", "k17408"] {
            assert!(parse_n5120(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn n5120_routes_only_enabled_widths_at_65_to_128_rows() {
        use super::{parse_n5120, takes_n5120};
        let [k6144, on] = [Some("k6144"), Some("on")].map(|v| parse_n5120(v).unwrap());
        for rows in [65, 106, 128] {
            assert!(takes_n5120(k6144, rows, 5120, 6144), "{rows}");
            assert!(!takes_n5120(k6144, rows, 5120, 17_408), "{rows}");
            assert!(takes_n5120(on, rows, 5120, 17_408), "{rows}");
            assert!(!takes_n5120(&[], rows, 5120, 6144), "{rows}");
        }
        for rows in [1, 9, 25, 64, 129, 512, 2048] {
            assert!(!takes_n5120(on, rows, 5120, 6144), "{rows}");
        }
        for (channels, width) in [(10_240, 5120), (6144, 5120), (14_336, 5120), (17_408, 5120)] {
            assert!(!takes_n5120(on, 106, channels, width), "{channels}/{width}");
        }
    }

    #[test]
    fn n5120_tile_doubles_the_grid_without_launch_bounds() {
        use super::{N5120_KERNEL, N5120_SHARED, N5120_THREADS, N5120_TILE};
        let [tokens, rows] = N5120_TILE;
        // 106 rows: 80 CTAs on t64r128, 160 on the 64x64 tile (NInfer's 160-CTA launch).
        assert_eq!(tiles(106, 5120, 64, 128), 80);
        for m in [65, 106, 128] {
            assert_eq!(tiles(m, 5120, tokens, rows), 160, "{m}");
        }
        // 2x2 warps of 32x32 (the t64r128 warp tile); no 288-thread transform touches it.
        assert_eq!(N5120_THREADS, 4 * 32);
        assert_eq!([tokens / 2, rows / 2], [32, 32]);
        let bounded = crate::kernels::ptx_launch_bounds::fp8_mainloop::KERNELS;
        assert!(!bounded.contains(&N5120_KERNEL));
        // The 64 x (64 + 8) BF16 epilogue tile aliases the three stages.
        let stages = N5120_SHARED - 1024 - 64;
        assert_eq!(stages, 3 * (64 * 128 + 64 * 128));
        assert!((64 * (64 + 8) * 2..=101_376).contains(&stages));
    }

    #[test]
    fn raw_plane_defaults_off_and_rejects_junk() {
        assert!(!super::parse_raw(None).unwrap());
        assert!(super::parse_raw(Some("on")).unwrap());
        assert!(super::parse_raw(Some("x")).is_err());
    }

    use super::{LARGE_SHARED, LargeSetting, map_key, parse_large, takes_large, tiles};
    use super::{Schedule, parse, parse_splits, parse_stages, parse_tile};

    #[test]
    fn large_is_default_with_bounded_threshold() {
        let setting = |threshold, explicit| {
            Some(LargeSetting {
                threshold,
                explicit,
            })
        };
        assert_eq!(parse_large(None, None).unwrap(), setting(512, false));
        assert_eq!(parse_large(None, Some("512")).unwrap(), setting(512, false));
        assert_eq!(parse_large(Some("off"), Some("4096")).unwrap(), None);
        assert_eq!(
            parse_large(Some("t128r256"), None).unwrap(),
            setting(512, true)
        );
        assert_eq!(
            parse_large(Some("t128r256"), Some("9")).unwrap(),
            setting(9, true)
        );
        assert_eq!(
            parse_large(Some("t128r256"), Some("2048")).unwrap(),
            setting(2048, true)
        );
        for junk in ["", "on", "T128R256", "t128r128", "t64r256"] {
            assert!(parse_large(Some(junk), None).is_err(), "{junk:?}");
        }
        for rows in ["0", "8", "2049", "-1", "", "1k"] {
            assert!(
                parse_large(Some("t128r256"), Some(rows)).is_err(),
                "{rows:?}"
            );
        }
    }

    #[test]
    fn large_tile_needs_threshold_rows_and_whole_256_row_tiles() {
        assert!(!takes_large(None, 2048, &[17_408]));
        assert!(!takes_large(Some(1024), 1023, &[17_408]));
        assert!(takes_large(Some(1024), 1024, &[17_408]));
        assert!(takes_large(Some(1024), 2048, &[10_240, 6144]));
        // Every admitted A8 width is a multiple of 256; anything else keeps the default.
        for width in [
            14_336, 12_288, 1024, 16_384, 10_240, 6144, 34_816, 17_408, 5120,
        ] {
            assert!(takes_large(Some(9), 9, &[width]), "{width}");
        }
        assert!(!takes_large(Some(1024), 2048, &[128 * 3]));
        assert!(!takes_large(Some(1024), 2048, &[1024, 640]));
        assert!(!takes_large(Some(1024), 2048, &[0]));
        assert!(!takes_large(Some(1024), 2048, &[]));
    }

    #[test]
    fn grid_covers_token_tails_with_token_fast_tiles() {
        assert_eq!(tiles(2048, 17_408, 128, 256), 16 * 68);
        assert_eq!(tiles(1025, 5120, 128, 256), 9 * 20);
        assert_eq!(tiles(1500, 1024, 128, 256), 12 * 4);
        assert_eq!(tiles(2048, 17_408, 64, 128), 32 * 136);
        assert_eq!(tiles(9, 5120, 64, 128), 40);
    }

    #[test]
    fn large_shared_bytes_fit_the_sm120_opt_in_limit() {
        let stage: u32 = 128 * 128 + 256 * 128;
        assert_eq!(stage, 49_152);
        assert_eq!(LARGE_SHARED, 1024 + 2 * stage + 64);
        assert!((1..=101_376).contains(&LARGE_SHARED));
        // The 128 x (256 + 8) BF16 epilogue tile aliases the two stages.
        assert!((1..=2 * stage).contains(&(128 * (256 + 8) * 2)));
    }

    #[test]
    fn map_keys_differ_by_box_rows() {
        let address = 0x7f00_0000_0000;
        assert_ne!(
            map_key(address, 2048, 5120, 64),
            map_key(address, 2048, 5120, 128)
        );
        assert_ne!(
            map_key(address, 17_408, 5120, 128),
            map_key(address, 17_408, 5120, 256)
        );
        assert_eq!(
            map_key(address, 2048, 5120, 128),
            map_key(address, 2048, 5120, 128)
        );
    }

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
