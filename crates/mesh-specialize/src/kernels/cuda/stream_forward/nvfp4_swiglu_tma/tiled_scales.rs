//! Contiguous K256 activation scale tiles for the 256-token NVFP4 TMA routes.

use super::super::ops::{Args, Enqueue, to_u32};
use super::{LINEAR_ADD_MIN_ROWS, MIN_ROWS, SHARED_BYTES, TILE_TOKENS};
use crate::kernels::cuda::driver::{
    Buffer, Context, Function, Module,
    graph::tensor_map::{Promotion, Swizzle, Tiled2d},
};
use anyhow::Result;
use std::{ffi::OsStr, sync::OnceLock};

const DOWN_ENV: &str = "MESH_SPECIALIZE_NVFP4_DOWN_TILED_SCALES";
const GATE_ENV: &str = "MESH_SPECIALIZE_NVFP4_GATE_TILED_SCALES";

fn enabled(name: &str, mode: &OnceLock<Result<bool, String>>) -> Result<bool> {
    mode.get_or_init(
        || match std::env::var_os(name).as_deref().map(OsStr::to_str) {
            Some(Some("off")) => Ok(false),
            None | Some(Some("on")) => Ok(true),
            _ => Err(format!("{name} must be off or on")),
        },
    )
    .as_ref()
    .copied()
    .map_err(|error| anyhow::anyhow!("{error}"))
}

pub(super) enum Role {
    Down,
    Gate,
}

pub(in super::super) struct Tiled<'m, 'ctx> {
    pub(in super::super) quantize: Function<'m, 'ctx>,
    pub(in super::super) projection: Function<'m, 'ctx>,
    pub(in super::super) fused_quantize: Option<Function<'m, 'ctx>>,
    map: Buffer<'ctx>,
    rows: usize,
}

impl<'m, 'ctx> Tiled<'m, 'ctx> {
    pub(super) fn resolve(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        row_scales: &Tiled2d,
        max_rows: usize,
        role: Role,
    ) -> Result<Option<Self>> {
        static DOWN: OnceLock<Result<bool, String>> = OnceLock::new();
        static GATE: OnceLock<Result<bool, String>> = OnceLock::new();
        let (enabled, min_rows, width, name, fused) = match role {
            Role::Down => (
                enabled(DOWN_ENV, &DOWN)?,
                LINEAR_ADD_MIN_ROWS,
                17_408,
                "nvfp4_a4_linear_add_prefill_tma_ldm_tiled_scales",
                false,
            ),
            Role::Gate => (
                enabled(GATE_ENV, &GATE)?,
                MIN_ROWS,
                5_120,
                "nvfp4_a4_swiglu_prefill_tma_ldm_tiled_scales",
                true,
            ),
        };
        if !enabled || max_rows < min_rows || row_scales.row_bytes * 16 != width {
            return Ok(None);
        }
        let tiles = max_rows / TILE_TOKENS;
        let map = Tiled2d {
            address: row_scales.address,
            rows: u64::try_from(tiles)? * (width / 256) * 16,
            columns: 256,
            row_bytes: 256,
            box_rows: 16,
            box_columns: 256,
            swizzle: Swizzle::None,
            promotion: Promotion::None,
        }
        .encode(context)?;
        let device_map = Buffer::new(context, map.0.len())?;
        device_map.upload(&map.0)?;
        let projection = module.function(name)?;
        projection.set_max_dynamic_shared(SHARED_BYTES)?;
        Ok(Some(Self {
            quantize: module.function("nvfp4_quantize_ninfer_packed_tiled_scales")?,
            projection,
            fused_quantize: fused
                .then(|| module.function("prefill_fused_quant_packed_tiled_scales"))
                .transpose()?,
            map: device_map,
            rows: tiles * TILE_TOKENS,
        }))
    }

    pub(in super::super) fn scale_map(&self, rows: usize) -> Option<u64> {
        (rows <= self.rows).then(|| self.map.pointer())
    }
}

impl<'m, 'ctx> Enqueue<'_, '_, 'm, 'ctx> {
    pub(in super::super) fn packed_tiled_quantize(&self) -> bool {
        self.kernels.nvfp4_quantize.packed.is_some()
            && self
                .kernels
                .ninfer_quant
                .as_ref()
                .and_then(|k| k.full.as_ref())
                .is_none()
    }

    pub(in super::super) fn tiled_gate(
        &self,
        weight: u64,
        rows: usize,
    ) -> Result<Option<(&Tiled<'m, 'ctx>, u64)>> {
        if let Some(tma) = self.tma
            && let Some(tiled) = &tma.tiled_gate
            && rows.is_multiple_of(TILE_TOKENS)
            && let Some(map) = tiled.scale_map(rows)
            && self.packed_tiled_quantize()
            && tma.swiglu_maps(weight, rows)?.is_some()
        {
            return Ok(Some((tiled, map)));
        }
        Ok(None)
    }

    pub(in super::super) fn quantize_tiled_scales(
        &self,
        tiled: &Tiled<'m, 'ctx>,
        pointers: [u64; 3],
        [rows, width]: [usize; 2],
        input_scale: f32,
    ) -> Result<()> {
        self.launch(
            &tiled.quantize,
            [to_u32(rows.div_ceil(TILE_TOKENS) * (width / 16))?, 1, 1],
            [256, 1, 1],
            Args::new()
                .ptrs(&pointers)
                .u32(to_u32(rows)?)
                .u32(to_u32(width)?)
                .f32(input_scale),
        )
    }
}
