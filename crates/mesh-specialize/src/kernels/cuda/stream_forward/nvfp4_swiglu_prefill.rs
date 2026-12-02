//! NInfer-shaped NVFP4 A4 SwiGLU prefill: one activation quantize with the gate
//! projection's input scale, then one MMA launch that reads gate and up weights
//! and writes the BF16 `silu(gate) * up` activation. It replaces the separate
//! gate quantize/GEMM, up quantize/GEMM and `mlp_silu_product` launches.
//!
//! The fused path needs gate and up to share their input scale and global
//! factor bit for bit (NInfer quantizes the fused gate/up activation once);
//! otherwise the MLP keeps the separate path.

use super::{
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::MlpSlots,
    weights::{Arithmetic, MlpWeights},
};
use anyhow::{Context as _, Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_PREFILL_SCHEDULE";
/// Opt-in candidate (`off` default): load the 16-warp r128 gate/up slot as
/// `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16_k5120`, NInfer's `Nvfp4ScheduleInstance<M128N128, 5120>`
/// (compile-time K, K256 loop unrolled by its two stages). Same grid, block, shared window,
/// operands, per-accumulator K order and epilogue; the slot is only launched where `admits` holds
/// (width 5,120), and the entry returns without writing for any other K.
const NINFER_ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_NINFER";
const NINFER_W16: &str = "nvfp4_a4_swiglu_prefill_t128ldm_r128_w16_k5120";
pub(super) const KERNEL: &str = "nvfp4_a4_swiglu_prefill";
const THREADS: u32 = 256;
const TILE_TOKENS: usize = 256;
/// Output channels per CTA: 128 weight rows, half gate and half up.
const TILE_CHANNELS: usize = 64;
const INTERMEDIATE: usize = 17408;
const HIDDEN: usize = 5120;
const ROWS: std::ops::RangeInclusive<usize> = 9..=2048;
/// Plan names the fused launch reads and writes in the NVFP4 MLP section.
const GATE_INPUTS: [&str; 2] = ["mlp4.gate.codes", "mlp4.gate.scales"];
const OUTPUT: &str = "mlp4.act.values";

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
        self == Self::Ninfer && ROWS.contains(&rows) && channels == INTERMEDIATE && width == HIDDEN
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("split") => Ok(Schedule::Split),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        Some(other) => bail!("{ENV} must be split or ninfer, got {other:?}"),
    }
}

fn parse_ninfer(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{NINFER_ENV} must be on or off, got {other:?}"),
    }
}

fn ninfer_enabled() -> Result<bool> {
    static ENABLED: OnceLock<Result<bool, String>> = OnceLock::new();
    ENABLED
        .get_or_init(|| match std::env::var(NINFER_ENV) {
            Ok(value) => parse_ninfer(Some(&value)).map_err(|error| error.to_string()),
            Err(std::env::VarError::NotPresent) => {
                parse_ninfer(None).map_err(|error| error.to_string())
            }
            Err(error) => Err(error.to_string()),
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

/// The 16-warp r128 gate/up slot name: the static-K candidate under `NINFER_ENV`, else `default`.
pub(super) fn r128_w16_name(default: &'static str) -> Result<&'static str> {
    Ok(if ninfer_enabled()? {
        NINFER_W16
    } else {
        default
    })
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
    /// Quantize the MLP input once and launch the fused A4 SwiGLU when the
    /// schedule admits this forward; report whether it did.
    pub(super) fn nvfp4_swiglu_prefill(
        &self,
        w: &MlpWeights,
        input: u64,
        s: &MlpSlots,
        rows: usize,
    ) -> Result<bool> {
        let (
            Arithmetic::Nvfp4 {
                input_scale,
                factor,
                ..
            },
            Arithmetic::Nvfp4 {
                input_scale: up_input_scale,
                factor: up_factor,
                ..
            },
        ) = (w.gate.arithmetic, w.up.arithmetic)
        else {
            return Ok(false);
        };
        let Some(function) = &self.kernels.nvfp4_swiglu_prefill else {
            return Ok(false);
        };
        let shared_scales = input_scale.to_bits() == up_input_scale.to_bits()
            && factor.to_bits() == up_factor.to_bits();
        if !shared_scales
            || w.gate.width != w.up.width
            || w.gate.channels != w.up.channels
            || !self.kernels.nvfp4_swiglu_prefill_schedule.admits(
                rows,
                w.gate.channels,
                w.gate.width,
            )
        {
            return Ok(false);
        }
        let g = &s.gate;
        let fused = self.fquant_ready.get();
        let tiled = if fused || (input.is_multiple_of(16) && g.codes.is_multiple_of(8)) {
            self.tiled_gate(w.gate.weight, rows)?
        } else {
            None
        };
        if !fused {
            if let Some((tiled, _)) = tiled {
                self.quantize_tiled_scales(
                    tiled,
                    [input, g.codes, g.scales],
                    [rows, w.gate.width],
                    input_scale,
                )?;
            } else {
                self.nvfp4_quantize_codes(
                    [input, g.codes, g.scales, g.effective],
                    rows,
                    w.gate.width,
                    input_scale,
                )?;
            }
        }
        let args = Args::new()
            .ptrs(&[
                g.codes,
                g.scales,
                w.gate.weight,
                w.gate.scale,
                w.up.weight,
                w.up.scale,
                s.activation[0],
            ])
            .u32(to_u32(rows)?)
            .u32(to_u32(w.gate.channels)?)
            .u32(to_u32(w.gate.width)?)
            .f32(factor);
        if let Some(tma) = self.tma
            && let Some(function) = &tma.swiglu
            && let Some(mut maps) = tma.swiglu_maps(w.gate.weight, rows)?
        {
            use super::nvfp4_swiglu_tma::{SHARED_BYTES, TILE_TOKENS as TMA_TOKENS};
            let grid = [
                to_u32(w.gate.channels / TILE_CHANNELS)?,
                to_u32(rows.div_ceil(TMA_TOKENS))?,
                1,
            ];
            let function = if let Some((tiled, map)) = tiled {
                maps[1] = map;
                &tiled.projection
            } else {
                function
            };
            let args = args.ptrs(&maps);
            self.launch_shared(function, [grid, [tma.threads, 1, 1]], SHARED_BYTES, args)?;
            return Ok(true);
        }
        let tile = &self.kernels.nvfp4_a4_tile;
        let small = tile
            .select_small(&tile.small_swiglu, tile.small_swiglu_shared(), rows)
            .or_else(|| tile.select_swiglu_small_tile(rows));
        let mut threads = THREADS;
        let (function, tile_tokens, shared_bytes) = match (small, tile.select(&tile.swiglu, rows)) {
            (Some(small), _) => small,
            (None, Some(t128)) => {
                let shared = super::nvfp4_a4_tile::SHARED_BYTES_T128;
                let (function, shared) = match (&tile.swiglu_ldm, &tile.swiglu_w16) {
                    (Some(ldm), _) => {
                        threads = tile.swiglu_ldm_threads;
                        (ldm, tile.swiglu_ldm_shared)
                    }
                    (None, Some(w16)) => {
                        threads = super::nvfp4_a4_tile::SWIGLU_W16_THREADS;
                        (w16, shared)
                    }
                    (None, None) => (t128, shared),
                };
                (function, 128, shared)
            }
            (None, None) => (
                function,
                TILE_TOKENS,
                super::nvfp4_prefill_schedule::SHARED_BYTES,
            ),
        };
        let grid = [
            to_u32(w.gate.channels / TILE_CHANNELS)?,
            to_u32(rows.div_ceil(tile_tokens))?,
            1,
        ];
        self.launch_shared(function, [grid, [threads, 1, 1]], shared_bytes, args)?;
        Ok(true)
    }
}

/// The fused launch reads the gate quantize outputs and writes the activation,
/// which the separate-path template places in nonoverlapping lifetimes. Keep
/// the gate codes and scales live until the activation op so they stay disjoint.
pub(super) fn prepare_selected(specs: &mut [BufferSpec]) -> Result<()> {
    if current()? == Schedule::Ninfer {
        extend_lifetimes(specs)?;
    }
    Ok(())
}

pub(super) fn extend_lifetimes(specs: &mut [BufferSpec]) -> Result<()> {
    let find = |name: &str| {
        specs
            .iter()
            .position(|spec| spec.name == name)
            .with_context(|| format!("NVFP4 SwiGLU prefill plan is missing {name}"))
    };
    let output = find(OUTPUT)?;
    let inputs = [find(GATE_INPUTS[0])?, find(GATE_INPUTS[1])?];
    let first = specs[output].first;
    for index in inputs {
        specs[index].last = specs[index].last.max(first);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{
        plan::ArenaPlan,
        program::{Shapes, forward_program},
    };
    use super::*;

    fn qwen() -> Shapes {
        Shapes {
            hidden: 5120,
            intermediate: 17408,
            vocabulary: 248_320,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_head_width: 128,
            query_heads: 24,
            kv_heads: 4,
            attention_width: 256,
            rotary_dim: 64,
        }
    }

    #[test]
    fn admits_prefill_rows_of_the_27b_mlp() {
        for rows in [9, 16, 255, 256, 2048] {
            assert!(Schedule::Ninfer.admits(rows, 17408, 5120));
        }
        for (rows, channels, width) in [(8, 17408, 5120), (2049, 17408, 5120), (64, 5120, 17408)] {
            assert!(!Schedule::Ninfer.admits(rows, channels, width));
        }
        assert!(!Schedule::Split.admits(64, 17408, 5120));
    }

    #[test]
    fn ninfer_candidate_defaults_off() {
        assert!(!parse_ninfer(None).unwrap());
        assert!(!parse_ninfer(Some("off")).unwrap());
        assert!(parse_ninfer(Some("on")).unwrap());
        assert!(parse_ninfer(Some("1")).is_err());
        assert_eq!(
            NINFER_W16,
            crate::kernels::ptx_launch_bounds::nvfp4_swiglu_w16::NINFER_KERNEL
        );
    }

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("split")).unwrap(), Schedule::Split);
        assert!(parse(Some("Ninfer")).is_err());
    }

    #[test]
    fn extended_plans_keep_gate_codes_and_activation_disjoint() {
        for rows in [16, 512, 2048] {
            let mut specs = forward_program(&qwen(), rows, false).unwrap();
            extend_lifetimes(&mut specs).unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            let out = plan.get(OUTPUT).unwrap();
            for name in GATE_INPUTS {
                let a = plan.get(name).unwrap();
                assert!(
                    a.offset + a.bytes <= out.offset || out.offset + out.bytes <= a.offset,
                    "{name} overlaps {OUTPUT} at {rows} rows"
                );
            }
        }
    }
}
