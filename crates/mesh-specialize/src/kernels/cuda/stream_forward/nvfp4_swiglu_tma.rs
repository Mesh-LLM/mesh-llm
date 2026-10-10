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

use super::{
    super::driver::{
        Buffer, Context, Function, Module,
        graph::tensor_map::{Promotion, Swizzle, TensorMap, Tiled2d},
    },
    program::MlpSlots,
    weights::{Arithmetic, ModelWeights, ProjectionWeights},
};
use anyhow::{Result, bail, ensure};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE";
pub(super) const KERNEL: &str = "nvfp4_a4_swiglu_prefill_tma";
pub(super) const THREADS: u32 = 256;
pub(super) const TILE_TOKENS: usize = 256;
pub(super) const SHARED_BYTES: u32 = 87_104;
/// NInfer routes 256 or more tokens to the TMA schedule.
const MIN_ROWS: usize = 256;
const MAP_BYTES: usize = 128;
/// Activation codes and scales, then gate codes, gate scales, up codes, up scales per layer.
const ACTIVATION_MAPS: usize = 2;
const LAYER_MAPS: usize = 4;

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

pub(super) fn current() -> Result<Schedule> {
    static VALUE: OnceLock<std::result::Result<Schedule, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse(std::env::var(ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Encoded maps and the TMA kernel handle for one stream forward.
pub(super) struct Tma<'m, 'ctx> {
    pub(super) function: Function<'m, 'ctx>,
    maps: Buffer<'ctx>,
    /// Gate weight address of each mapped layer, in map order.
    gates: Vec<u64>,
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

fn weight_maps(w: &ProjectionWeights) -> [Tiled2d; 2] {
    // NInfer promotes the N34816/K5120 weight-code loads to 128-byte L2 lines.
    let mut code_map = codes(w.weight, w.channels, w.width, 64);
    code_map.promotion = Promotion::Bytes128;
    [code_map, scales(w.scale, w.channels, w.width, 64)]
}

impl<'m, 'ctx> Tma<'m, 'ctx> {
    /// `None` unless the `tma` schedule is selected and the model has NVFP4 MLPs.
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        bound: &ModelWeights,
        slots: &MlpSlots,
        max_rows: usize,
    ) -> Result<Option<Self>> {
        if current()? != Schedule::Tma || max_rows < MIN_ROWS {
            return Ok(None);
        }
        let mut gates = Vec::new();
        let mut descriptors = Vec::new();
        for layer in &bound.layers {
            let (gate, up) = (&layer.mlp.gate, &layer.mlp.up);
            let nvfp4 = matches!(gate.arithmetic, Arithmetic::Nvfp4 { .. })
                && matches!(up.arithmetic, Arithmetic::Nvfp4 { .. });
            if !layer.mlp.nvfp4 || !nvfp4 {
                continue;
            }
            if gates.is_empty() {
                descriptors.push(codes(slots.gate.codes, max_rows, gate.width, 256));
                descriptors.push(scales(slots.gate.scales, max_rows, gate.width, 256));
            }
            gates.push(gate.weight);
            descriptors.extend(weight_maps(gate));
            descriptors.extend(weight_maps(up));
        }
        if gates.is_empty() {
            return Ok(None);
        }
        let mut bytes = Vec::with_capacity(descriptors.len() * MAP_BYTES);
        for descriptor in &descriptors {
            bytes.extend_from_slice(&descriptor.encode(context)?.0);
        }
        let maps = Buffer::new(context, bytes.len())?;
        maps.upload(&bytes)?;
        let function = module.function(KERNEL)?;
        function.set_max_dynamic_shared(SHARED_BYTES)?;
        Ok(Some(Self {
            function,
            maps,
            gates,
            max_rows,
        }))
    }

    /// The six map addresses (activation codes, activation scales, gate codes,
    /// gate scales, up codes, up scales) for a forward of `rows` rows through
    /// the layer whose gate weight is `gate`, when the TMA route admits it.
    pub(super) fn maps(&self, gate: u64, rows: usize) -> Result<Option<[u64; 6]>> {
        if !(MIN_ROWS..=self.max_rows).contains(&rows) {
            return Ok(None);
        }
        let Some(layer) = self.gates.iter().position(|&address| address == gate) else {
            return Ok(None);
        };
        let at = |index: usize| -> Result<u64> {
            let offset = u64::try_from(index * MAP_BYTES)?;
            let address = self.maps.pointer().checked_add(offset);
            address.ok_or_else(|| anyhow::anyhow!("tensor map address overflow"))
        };
        let base = ACTIVATION_MAPS + layer * LAYER_MAPS;
        ensure!(
            (base + LAYER_MAPS) * MAP_BYTES <= self.maps.len(),
            "tensor map index past the encoded buffer"
        );
        Ok(Some([
            at(0)?,
            at(1)?,
            at(base)?,
            at(base + 1)?,
            at(base + 2)?,
            at(base + 3)?,
        ]))
    }
}

/// `TensorMap` is the 128-byte driver object this module packs back to back.
const _: () = assert!(std::mem::size_of::<TensorMap>() == MAP_BYTES);

#[cfg(test)]
mod tests {
    use super::{Schedule, parse};

    #[test]
    fn defaults_to_tma_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Tma);
        for schedule in [Schedule::CpAsync, Schedule::Tma] {
            assert_eq!(parse(Some(schedule.name())).unwrap(), schedule);
        }
        for junk in ["", "TMA", "cp_async", "auto"] {
            assert!(parse(Some(junk)).is_err());
        }
    }
}
