//! Tensor-map (TMA) route for the fused NVFP4 A4 SwiGLU prefill, after NInfer
//! d44ab584 `nvfp4_linear_swiglu_plan.cpp`, which sends 256 or more tokens to
//! `Nvfp4A4TmaMmaSchedule<256, 3, 1>`.
//!
//! `MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE=tma` (default) launches
//! `nvfp4_a4_swiglu_prefill_tma` for forwards of at least 256 rows; it is
//! token-identical to the cooperative-copy kernels, which `cp-async` keeps. Tensor maps are static: the
//! activation maps describe the planned `mlp4.gate.codes`/`.scales` slots for
//! `max_rows` rows (masked rows past the forward's `m` are never stored), and
//! every NVFP4 layer gets gate/up code and scale maps, all encoded once at
//! construction into one device buffer.
//!
//! `MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE=tma` (default; `cp-async`
//! keeps the cooperative-copy kernel) routes forwards of at least 1024 rows'
//! NVFP4 down projection plus residual to `nvfp4_a4_linear_add_prefill_tma`
//! (token-identical), with maps for the planned
//! `mlp4.down.codes`/`.scales` slots and each layer's down weights.

use super::{
    super::driver::{
        Buffer, Context, Function, Module,
        graph::tensor_map::{Promotion, Swizzle, TensorMap, Tiled2d},
    },
    program::MlpSlots,
    weights::{Arithmetic, ModelWeights, ProjectionWeights},
};
use crate::kernels::ptx_launch_bounds::nvfp4_down_ws2 as ws2_bounds;
use anyhow::{Result, bail, ensure};
use std::sync::OnceLock;

mod tiled_scales;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE";
pub(super) const KERNEL: &str = "nvfp4_a4_swiglu_prefill_tma";
const LINEAR_ADD_ENV: &str = "MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE";
const LINEAR_ADD_KERNEL: &str = "nvfp4_a4_linear_add_prefill_tma";
/// `on` (default; token-identical, sanitizer-clean 2026-10-10) routes
/// 256..=1023-row down projections to NInfer's 128-token TMA schedule; `off`
/// keeps the cooperative-copy tiles.
const LINEAR_ADD_128_ENV: &str = "MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA128";
const LINEAR_ADD_128_KERNEL: &str = "nvfp4_a4_linear_add_prefill_tma128";
/// C-1/D-1 (`prefill-wave2-20261114`): `on` swaps the 256-token SwiGLU and down TMA kernels
/// for NInfer's warp-specialized variants (producer warpgroup, `setmaxnreg` 40/232, `ldmatrix`;
/// 384 threads, `.maxntid 384` / `.maxnreg 168` from `ptx_launch_bounds::nvfp4_tma_ws`);
/// `down` / `swiglu` swap only that kernel (the other keeps its `_ldm` default). Default `off`.
/// Construction fails unless the driver reports <= 168 registers and zero local bytes.
const WS_ENV: &str = "MESH_SPECIALIZE_NVFP4_TMA_WS";
/// C-2: `on` loads the `_ws_hint` forms, whose mbarrier waits carry NInfer's suspend-time
/// hint (same operands, order and epilogue). Needs `WS_ENV` other than `off`. Default `off`.
const WS_HINT_ENV: &str = "MESH_SPECIALIZE_NVFP4_TMA_WS_HINT";
use crate::kernels::ptx_launch_bounds::nvfp4_tma_ws::{
    MAX_REGISTERS as WS_MAX_REGISTERS, THREADS as WS_THREADS,
};
/// Down-only experiment: eleven consumers and one producer, no setmaxnreg.
/// Takes precedence over LDM for the 256-token down tile, never for SwiGLU.
const WS2_ENV: &str = "MESH_SPECIALIZE_NVFP4_DOWN_TMA_WS2";
pub(super) const SHARED_BYTES_128: u32 = 83_008;
pub(super) const TILE_TOKENS_128: usize = 128;
pub(super) const THREADS: u32 = 256;
pub(super) const TILE_TOKENS: usize = 256;
/// The SwiGLU kernel's 91,200 bytes; linear+add uses 87,104 of it.
pub(super) const SHARED_BYTES: u32 = 91_200;
/// NInfer routes 256 or more tokens to the TMA schedule.
const MIN_ROWS: usize = 256;
/// NInfer routes linear projections to TMA from 1024 tokens; at 512 rows the
/// TMA down projection measured 3.8% slower than the cooperative-copy kernel.
const LINEAR_ADD_MIN_ROWS: usize = 1024;
const MAP_BYTES: usize = 128;
/// Gate-input codes and scales, down-input codes and scales (256-row boxes),
/// down-input codes and scales (128-row boxes), then per layer gate codes,
/// gate scales, up codes, up scales, down codes, down scales.
const ACTIVATION_MAPS: usize = 6;
const LAYER_MAPS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    CpAsync,
    Tma,
}

#[cfg(test)]
impl Schedule {
    const fn name(self) -> &'static str {
        match self {
            Self::CpAsync => "cp-async",
            Self::Tma => "tma",
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("cp-async") => Ok(Schedule::CpAsync),
        None | Some("tma") => Ok(Schedule::Tma),
        Some(other) => bail!("{ENV} must be cp-async or tma, got {other:?}"),
    }
}

fn parse_linear_add(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("cp-async") => Ok(Schedule::CpAsync),
        None | Some("tma") => Ok(Schedule::Tma),
        Some(other) => bail!("{LINEAR_ADD_ENV} must be cp-async or tma, got {other:?}"),
    }
}

pub(super) fn current() -> Result<Schedule> {
    static VALUE: OnceLock<std::result::Result<Schedule, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse(std::env::var(ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

fn parse_linear_add_128(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{LINEAR_ADD_128_ENV} must be on or off, got {other:?}"),
    }
}

fn linear_add_128() -> Result<bool> {
    static VALUE: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_linear_add_128(std::env::var(LINEAR_ADD_128_ENV).ok().as_deref())
                .map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Which 256-token TMA kernels take the 384-thread warp-specialized entry, and whether
/// those entries use the suspend-hinted waits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Ws {
    swiglu: bool,
    down: bool,
    hint: bool,
}

impl Ws {
    const fn any(self) -> bool {
        self.swiglu || self.down
    }

    const fn suffix(self) -> &'static str {
        if self.hint { "_ws_hint" } else { "_ws" }
    }
}

fn parse_ws(value: Option<&str>, hint: Option<&str>) -> Result<Ws> {
    let (swiglu, down) = match value {
        None | Some("off") => (false, false),
        Some("on") => (true, true),
        Some("down") => (false, true),
        Some("swiglu") => (true, false),
        Some(other) => bail!("{WS_ENV} must be off, on, down or swiglu, got {other:?}"),
    };
    let hint = match hint {
        None | Some("off") => false,
        Some("on") => true,
        Some(other) => bail!("{WS_HINT_ENV} must be on or off, got {other:?}"),
    };
    ensure!(
        !hint || swiglu || down,
        "{WS_HINT_ENV}=on needs {WS_ENV}=on, down or swiglu"
    );
    Ok(Ws { swiglu, down, hint })
}

fn ws() -> Result<Ws> {
    static VALUE: OnceLock<std::result::Result<Ws, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_ws(
                std::env::var(WS_ENV).ok().as_deref(),
                std::env::var(WS_HINT_ENV).ok().as_deref(),
            )
            .map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

fn parse_ws2(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{WS2_ENV} must be on or off, got {other:?}"),
    }
}

fn ws2() -> Result<bool> {
    static VALUE: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_ws2(std::env::var(WS2_ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// `MESH_SPECIALIZE_NVFP4_TMA_LDM`: `off` keeps the `ld.shared.b32` kernels;
/// `on` (default) swaps in the 256-thread `_ldm` kernels (hoisted offsets, `ldmatrix`, no register
/// cap); `split` also runs the SwiGLU gate and up fragment groups one after the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ldm {
    Off,
    On,
    Split,
}

const LDM_ENV: &str = "MESH_SPECIALIZE_NVFP4_TMA_LDM";

fn parse_ldm(value: Option<&str>) -> Result<Ldm> {
    match value {
        Some("off") => Ok(Ldm::Off),
        None | Some("on") => Ok(Ldm::On),
        Some("split") => Ok(Ldm::Split),
        Some(other) => bail!("{LDM_ENV} must be off, on or split, got {other:?}"),
    }
}

fn ldm() -> Result<Ldm> {
    static VALUE: OnceLock<std::result::Result<Ldm, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_ldm(std::env::var(LDM_ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

fn current_linear_add() -> Result<Schedule> {
    static VALUE: OnceLock<std::result::Result<Schedule, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_linear_add(std::env::var(LINEAR_ADD_ENV).ok().as_deref())
                .map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Encoded maps and the TMA kernel handle for one stream forward.
pub(super) struct Tma<'m, 'ctx> {
    pub(super) swiglu: Option<Function<'m, 'ctx>>,
    pub(super) linear_add: Option<Function<'m, 'ctx>>,
    pub(super) linear_add_128: Option<Function<'m, 'ctx>>,
    /// Block size of `swiglu`.
    pub(super) threads: u32,
    /// Down-only launch geometry can differ from SwiGLU with ws2 enabled.
    pub(super) linear_add_threads: u32,
    pub(super) linear_add_shared: u32,
    pub(super) tiled_down: Option<tiled_scales::Tiled<'m, 'ctx>>,
    pub(super) tiled_gate: Option<tiled_scales::Tiled<'m, 'ctx>>,
    maps: Buffer<'ctx>,
    /// Gate and down weight addresses of each mapped layer, in map order.
    layers: Vec<[u64; 2]>,
    max_rows: usize,
}

fn codes(address: u64, rows: usize, width: usize, box_rows: u32) -> Tiled2d {
    let row_bytes = (width / 2) as u64;
    Tiled2d {
        address,
        rows: rows as u64,
        columns: row_bytes,
        row_bytes,
        box_rows,
        box_columns: 64,
        swizzle: Swizzle::Bytes64,
        promotion: Promotion::None,
    }
}

fn scales(address: u64, rows: usize, width: usize, box_rows: u32) -> Tiled2d {
    let row_bytes = (width / 16) as u64;
    Tiled2d {
        address,
        rows: rows as u64,
        columns: row_bytes,
        row_bytes,
        box_rows,
        box_columns: 16,
        swizzle: Swizzle::None,
        promotion: Promotion::None,
    }
}

/// NInfer's M128x4 weight-scale plane viewed as 256-byte rows: each box of
/// eight rows is the four 512-byte tiles of one 128-row block and K128 pair.
fn swizzled_scales(w: &ProjectionWeights) -> Tiled2d {
    Tiled2d {
        address: w.scale,
        rows: (2 * w.channels.div_ceil(128) * (w.width / 64)) as u64,
        columns: 256,
        row_bytes: 256,
        box_rows: 8,
        box_columns: 256,
        swizzle: Swizzle::None,
        promotion: Promotion::None,
    }
}

fn weight_maps(w: &ProjectionWeights, box_rows: u32, promotion: Promotion) -> [Tiled2d; 2] {
    let mut code_map = codes(w.weight, w.channels, w.width, box_rows);
    code_map.promotion = promotion;
    [code_map, swizzled_scales(w)]
}

impl<'m, 'ctx> Tma<'m, 'ctx> {
    /// `None` unless a `tma` schedule is selected and the model has NVFP4 MLPs.
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        bound: &ModelWeights,
        slots: &MlpSlots,
        max_rows: usize,
    ) -> Result<Option<Self>> {
        let swiglu = current()? == Schedule::Tma;
        let linear_add = current_linear_add()? == Schedule::Tma;
        let linear_add_128 = linear_add && linear_add_128()?;
        if !(swiglu || linear_add) || max_rows < MIN_ROWS {
            return Ok(None);
        }
        let mut layers = Vec::new();
        let mut descriptors = Vec::new();
        for layer in &bound.layers {
            let (gate, up, down) = (&layer.mlp.gate, &layer.mlp.up, &layer.mlp.down);
            let nvfp4 = [gate, up, down]
                .iter()
                .all(|w| matches!(w.arithmetic, Arithmetic::Nvfp4 { .. }));
            if !layer.mlp.nvfp4 || !nvfp4 {
                continue;
            }
            if layers.is_empty() {
                descriptors.push(codes(slots.gate.codes, max_rows, gate.width, 256));
                descriptors.push(scales(slots.gate.scales, max_rows, gate.width, 256));
                descriptors.push(codes(slots.down.codes, max_rows, down.width, 256));
                descriptors.push(scales(slots.down.scales, max_rows, down.width, 256));
                descriptors.push(codes(slots.down.codes, max_rows, down.width, 128));
                descriptors.push(scales(slots.down.scales, max_rows, down.width, 128));
            }
            layers.push([gate.weight, down.weight]);
            // NInfer promotes the N34816/K5120 weight-code loads to 128-byte L2 lines.
            descriptors.extend(weight_maps(gate, 64, Promotion::Bytes128));
            descriptors.extend(weight_maps(up, 64, Promotion::Bytes128));
            descriptors.extend(weight_maps(down, 128, Promotion::None));
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let mut bytes = Vec::with_capacity(descriptors.len() * MAP_BYTES);
        for descriptor in &descriptors {
            bytes.extend_from_slice(&descriptor.encode(context)?.0);
        }
        let maps = Buffer::new(context, bytes.len())?;
        maps.upload(&bytes)?;
        let resolve =
            |enabled: bool, name: &str, shared: u32| -> Result<Option<Function<'m, 'ctx>>> {
                if !enabled {
                    return Ok(None);
                }
                let function = module.function(name)?;
                function.set_max_dynamic_shared(shared)?;
                Ok(Some(function))
            };
        let ws = ws()?;
        let ws2 = ws2()?;
        let ldm = ldm()?;
        ensure!(
            !(ws.down && ws2),
            "{WS_ENV}=on|down and {WS2_ENV}=on are mutually exclusive"
        );
        ensure!(
            !(ws.any() && ldm != Ldm::Off && std::env::var_os(LDM_ENV).is_some()),
            "{WS_ENV} and {LDM_ENV} are mutually exclusive"
        );
        let [suffix, swiglu_suffix] = match ldm {
            Ldm::Off => ["", ""],
            Ldm::On => ["_ldm", "_ldm"],
            Ldm::Split => ["_ldm", "_ldm_split"],
        };
        // `on` keeps its original routing: the 128-token down entry without `_ldm`.
        let ldm_active = !(ws.swiglu && ws.down) && ldm != Ldm::Off;
        let (threads, swiglu_suffix) = if ws.swiglu {
            (WS_THREADS, ws.suffix())
        } else {
            (THREADS, swiglu_suffix)
        };
        let tiled_gate = (swiglu && swiglu_suffix == "_ldm")
            .then(|| {
                tiled_scales::Tiled::resolve(
                    context,
                    module,
                    &descriptors[1],
                    max_rows,
                    tiled_scales::Role::Gate,
                )
            })
            .transpose()?
            .flatten();
        let swiglu = resolve(swiglu, &format!("{KERNEL}{swiglu_suffix}"), SHARED_BYTES)?;
        let (linear_add_name, linear_add_threads, linear_add_shared) = if ws2 {
            (
                ws2_bounds::KERNEL.to_owned(),
                ws2_bounds::THREADS,
                ws2_bounds::SHARED_BYTES,
            )
        } else if ws.down {
            (
                format!("{LINEAR_ADD_KERNEL}{}", ws.suffix()),
                WS_THREADS,
                SHARED_BYTES,
            )
        } else {
            (
                format!("{LINEAR_ADD_KERNEL}{suffix}"),
                THREADS,
                SHARED_BYTES,
            )
        };
        let linear_add = resolve(linear_add, &linear_add_name, linear_add_shared)?;
        let tiled_down = (linear_add_name == "nvfp4_a4_linear_add_prefill_tma_ldm"
            && linear_add.is_some())
        .then(|| {
            tiled_scales::Tiled::resolve(
                context,
                module,
                &descriptors[3],
                max_rows,
                tiled_scales::Role::Down,
            )
        })
        .transpose()?
        .flatten();
        if ws2 && let Some(function) = &linear_add {
            let resources = function.resources()?;
            ensure!(
                resources.registers <= i32::try_from(ws2_bounds::MAX_REGISTERS)?
                    && resources.local_bytes == 0
                    && resources.max_threads_per_block >= i32::try_from(ws2_bounds::THREADS)?,
                "{WS2_ENV}=on requires <=168 registers, zero local bytes and 384 threads, got {resources:?}"
            );
        }
        let ws_functions = [
            swiglu.as_ref().filter(|_| ws.swiglu),
            linear_add.as_ref().filter(|_| ws.down),
        ];
        for function in ws_functions.into_iter().flatten() {
            let resources = function.resources()?;
            ensure!(
                u32::try_from(resources.registers).is_ok_and(|r| r <= WS_MAX_REGISTERS)
                    && resources.local_bytes == 0
                    && u32::try_from(resources.max_threads_per_block)
                        .is_ok_and(|t| t >= WS_THREADS),
                "{WS_ENV} needs <= {WS_MAX_REGISTERS} registers, zero local bytes and \
                 {WS_THREADS} threads, got {resources:?}"
            );
        }
        Ok(Some(Self {
            swiglu,
            linear_add,
            linear_add_128: resolve(
                linear_add_128,
                &format!(
                    "{LINEAR_ADD_128_KERNEL}{}",
                    if ldm_active { "_ldm" } else { "" }
                ),
                SHARED_BYTES_128,
            )?,
            threads,
            linear_add_threads,
            linear_add_shared,
            tiled_down,
            tiled_gate,
            maps,
            layers,
            max_rows,
        }))
    }

    /// Map addresses at `indices` for the layer whose weight `slot` (0 gate,
    /// 1 down) is `weight`, when a forward of `rows` rows takes the TMA route.
    fn select<const N: usize>(
        &self,
        [slot, weight]: [u64; 2],
        rows: usize,
        indices: [usize; N],
    ) -> Result<Option<[u64; N]>> {
        if !(MIN_ROWS..=self.max_rows).contains(&rows) {
            return Ok(None);
        }
        let slot = usize::try_from(slot)?;
        let Some(layer) = self.layers.iter().position(|pair| pair[slot] == weight) else {
            return Ok(None);
        };
        let base = ACTIVATION_MAPS + layer * LAYER_MAPS;
        ensure!(
            (base + LAYER_MAPS) * MAP_BYTES <= self.maps.len(),
            "tensor map index past the encoded buffer"
        );
        let mut addresses = [0; N];
        for (address, index) in addresses.iter_mut().zip(indices) {
            let index = if index < ACTIVATION_MAPS {
                index
            } else {
                base + index - ACTIVATION_MAPS
            };
            let offset = u64::try_from(index * MAP_BYTES)?;
            *address = self
                .maps
                .pointer()
                .checked_add(offset)
                .ok_or_else(|| anyhow::anyhow!("tensor map address overflow"))?;
        }
        Ok(Some(addresses))
    }

    /// The six map addresses (activation codes, activation scales, gate codes,
    /// gate scales, up codes, up scales) for the SwiGLU of the layer whose gate
    /// weight is `gate`, when the TMA route admits it.
    pub(super) fn swiglu_maps(&self, gate: u64, rows: usize) -> Result<Option<[u64; 6]>> {
        if self.swiglu.is_none() {
            return Ok(None);
        }
        self.select([0, gate], rows, [0, 1, 6, 7, 8, 9])
    }

    /// The four map addresses (activation codes, activation scales, weight
    /// codes, weight scales) for the down projection whose weight is `down`.
    pub(super) fn linear_add_maps(&self, down: u64, rows: usize) -> Result<Option<[u64; 4]>> {
        if self.linear_add.is_none() || rows < LINEAR_ADD_MIN_ROWS {
            return Ok(None);
        }
        self.select([1, down], rows, [2, 3, 10, 11])
    }

    /// The same four maps with 128-row activation boxes for the 128-token
    /// kernel, for down projections of 256..1024 rows.
    pub(super) fn linear_add_128_maps(&self, down: u64, rows: usize) -> Result<Option<[u64; 4]>> {
        if self.linear_add_128.is_none() || rows >= LINEAR_ADD_MIN_ROWS {
            return Ok(None);
        }
        self.select([1, down], rows, [4, 5, 10, 11])
    }
}

/// `TensorMap` is the 128-byte driver object this module packs back to back.
const _: () = assert!(std::mem::size_of::<TensorMap>() == MAP_BYTES);

#[cfg(test)]
mod tests {
    use super::{
        KERNEL, LINEAR_ADD_KERNEL, Ldm, Schedule, Ws, parse, parse_ldm, parse_linear_add,
        parse_linear_add_128, parse_ws, parse_ws2,
    };

    #[test]
    fn down_ws2_is_default_off_and_rejects_unknown_values() {
        // Given selector values, when parsed, then only explicit on enables ws2.
        assert!(!parse_ws2(None).unwrap());
        assert!(!parse_ws2(Some("off")).unwrap());
        assert!(parse_ws2(Some("on")).unwrap());
        for value in ["", "1", "ON", "ws2", "auto"] {
            assert!(parse_ws2(Some(value)).is_err());
        }
    }

    #[test]
    fn ldm_kernels_are_opt_in() {
        assert_eq!(parse_ldm(None).unwrap(), Ldm::On);
        assert_eq!(parse_ldm(Some("off")).unwrap(), Ldm::Off);
        assert_eq!(parse_ldm(Some("on")).unwrap(), Ldm::On);
        assert_eq!(parse_ldm(Some("split")).unwrap(), Ldm::Split);
        assert!(parse_ldm(Some("ldm")).is_err());
    }

    #[test]
    fn warp_specialized_kernels_are_opt_in_and_split_per_kernel() {
        let ws = |swiglu, down, hint| Ws { swiglu, down, hint };
        assert_eq!(parse_ws(None, None).unwrap(), Ws::default());
        assert_eq!(parse_ws(Some("off"), None).unwrap(), Ws::default());
        assert_eq!(parse_ws(Some("on"), None).unwrap(), ws(true, true, false));
        assert_eq!(
            parse_ws(Some("down"), None).unwrap(),
            ws(false, true, false)
        );
        assert_eq!(
            parse_ws(Some("swiglu"), None).unwrap(),
            ws(true, false, false)
        );
        assert_eq!(
            parse_ws(Some("down"), Some("on")).unwrap(),
            ws(false, true, true)
        );
        assert_eq!(ws(true, true, false).suffix(), "_ws");
        assert_eq!(ws(true, true, true).suffix(), "_ws_hint");
        for junk in ["ws", "", "ON", "both"] {
            assert!(parse_ws(Some(junk), None).is_err());
        }
        assert!(parse_ws(None, Some("on")).is_err());
        assert!(parse_ws(Some("on"), Some("1")).is_err());
    }

    #[test]
    fn ws_entries_are_the_bounded_inventory() {
        use crate::kernels::ptx_launch_bounds::nvfp4_tma_ws::KERNELS;
        for hint in [false, true] {
            let suffix = Ws {
                swiglu: true,
                down: true,
                hint,
            }
            .suffix();
            assert!(KERNELS.contains(&format!("{KERNEL}{suffix}").as_str()));
            assert!(KERNELS.contains(&format!("{LINEAR_ADD_KERNEL}{suffix}").as_str()));
        }
    }

    #[test]
    fn linear_add_128_defaults_on() {
        assert!(parse_linear_add_128(None).unwrap());
        assert!(parse_linear_add_128(Some("on")).unwrap());
        assert!(!parse_linear_add_128(Some("off")).unwrap());
        assert!(parse_linear_add_128(Some("1")).is_err());
    }

    #[test]
    fn defaults_to_tma_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Tma);
        for schedule in [Schedule::CpAsync, Schedule::Tma] {
            assert_eq!(parse(Some(schedule.name())).unwrap(), schedule);
        }
        for junk in ["", "TMA", "cp_async", "auto"] {
            assert!(parse(Some(junk)).is_err());
            assert!(parse_linear_add(Some(junk)).is_err());
        }
    }

    #[test]
    fn linear_add_defaults_to_tma() {
        assert_eq!(parse_linear_add(None).unwrap(), Schedule::Tma);
        assert_eq!(
            parse_linear_add(Some("cp-async")).unwrap(),
            Schedule::CpAsync
        );
    }
}
