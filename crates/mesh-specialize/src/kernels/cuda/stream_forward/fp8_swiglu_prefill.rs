//! NInfer-shaped FP8 A8 SwiGLU prefill: one FP8 activation quantize, then one
//! MMA launch that reads gate and up weights and writes the BF16
//! `silu(gate) * up` activation. It replaces the separate gate/up A8 GEMMs and
//! the `mlp_silu_product` launch on the FP8 MLP layers.
//!
//! `MESH_SPECIALIZE_FP8_SWIGLU_MMA=mxf8` (default; `legacy` opts out) loads
//! `fp8_a8_swiglu_prefill_mxf8`, the same kernel issuing the block-scaled
//! `kind::mxf8f6f4` MMA at unit UE8M0 scales; the TMA form follows the same switch.

use super::{
    fp8_swiglu_prefill_tma::{ACTIVATION_BOX_ROWS, Mma, WEIGHT_BOX_ROWS, current_mma},
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::MlpSlots,
    weights::{Arithmetic, MlpWeights},
};
use anyhow::{Context as _, Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_FP8_SWIGLU_PREFILL_SCHEDULE";
pub(super) const KERNEL: &str = "fp8_a8_swiglu_prefill";
const MXF8_KERNEL: &str = "fp8_a8_swiglu_prefill_mxf8";
const THREADS: u32 = 256;
const TILE_TOKENS: usize = 64;
/// Output channels per CTA: 128 weight rows, half gate and half up.
const TILE_CHANNELS: usize = 64;
const INTERMEDIATE: usize = 17408;
const HIDDEN: usize = 5120;
const ROWS: std::ops::RangeInclusive<usize> = 9..=2048;
/// Plan names the fused launch reads and writes in the FP8 MLP section.
const GATE_INPUTS: [&str; 2] = ["mlp8.gate.codes", "mlp8.gate.scales"];
const OUTPUT: &str = "mlp8.act.values";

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

/// cp.async entry symbol for an MMA form (`MESH_SPECIALIZE_FP8_SWIGLU_MMA`).
pub(super) const fn kernel(mma: Mma) -> &'static str {
    match mma {
        Mma::Legacy => KERNEL,
        Mma::Mxf8 => MXF8_KERNEL,
    }
}

/// Read the schedule and MMA switches and resolve the fused kernel when it is selected.
/// The MMA switch is validated either way so a junk value never passes silently.
pub(super) fn resolve<T>(get: impl Fn(&str) -> Result<T>) -> Result<(Schedule, Option<T>)> {
    select(current()?, current_mma()?, get)
}

fn select<T>(
    schedule: Schedule,
    mma: Mma,
    get: impl Fn(&str) -> Result<T>,
) -> Result<(Schedule, Option<T>)> {
    let function = (schedule == Schedule::Ninfer)
        .then(|| get(kernel(mma)))
        .transpose()?;
    Ok((schedule, function))
}

impl Enqueue<'_, '_, '_, '_> {
    /// Quantize the MLP input once and launch the fused A8 SwiGLU when the
    /// schedule admits this forward; report whether it did.
    pub(super) fn fp8_swiglu_prefill(
        &self,
        w: &MlpWeights,
        input: u64,
        s: &MlpSlots,
        rows: usize,
    ) -> Result<bool> {
        let (Arithmetic::Fp8, Arithmetic::Fp8) = (w.gate.arithmetic, w.up.arithmetic) else {
            return Ok(false);
        };
        let Some(function) = &self.kernels.fp8_swiglu_prefill else {
            return Ok(false);
        };
        if w.gate.width != w.up.width
            || w.gate.channels != w.up.channels
            || !self
                .kernels
                .fp8_swiglu_prefill_schedule
                .admits(rows, w.gate.channels, w.gate.width)
        {
            return Ok(false);
        }
        let g = &s.gate;
        if !self.fquant_ready.get() {
            self.quantize_fp8_input(input, g.codes, g.scales, rows, w.gate.width)?;
        }
        let args = Args::new()
            .ptrs(&[
                g.codes,
                w.gate.weight,
                w.gate.scale,
                w.up.weight,
                w.up.scale,
                g.scales,
                s.activation[0],
            ])
            .u32(to_u32(rows)?)
            .u32(to_u32(w.gate.channels)?)
            .u32(to_u32(w.gate.width)?);
        let grid = (w.gate.channels / TILE_CHANNELS) * rows.div_ceil(TILE_TOKENS);
        let grid = [to_u32(grid)?, 1, 1];
        if let Some(tma) = self.fp8_swiglu_tma.filter(|tma| tma.mode.admits(rows)) {
            let bulk = tma.mode == super::fp8_swiglu_prefill_tma::Mode::Bulk;
            let (activation_box, weight_box) = if bulk {
                (128, 32)
            } else {
                (ACTIVATION_BOX_ROWS, WEIGHT_BOX_ROWS)
            };
            let tma_grid = if bulk {
                [to_u32(w.gate.channels / 128 * rows.div_ceil(128))?, 1, 1]
            } else {
                grid
            };
            let maps = [
                tma.map(g.codes, rows, w.gate.width, activation_box)?,
                tma.map(w.gate.weight, w.gate.channels, w.gate.width, weight_box)?,
                tma.map(w.up.weight, w.up.channels, w.up.width, weight_box)?,
            ];
            self.launch_shared(
                &tma.function,
                [tma_grid, [tma.threads, 1, 1]],
                tma.shared(),
                args.ptrs(&maps),
            )?;
            return Ok(true);
        }
        self.launch(function, grid, [THREADS, 1, 1], args)?;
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
            .with_context(|| format!("FP8 SwiGLU prefill plan is missing {name}"))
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
    fn admits_prefill_rows_of_the_27b_fp8_mlp() {
        for rows in [9, 16, 255, 256, 2048] {
            assert!(Schedule::Ninfer.admits(rows, 17408, 5120));
        }
        for (rows, channels, width) in [(8, 17408, 5120), (2049, 17408, 5120), (64, 5120, 17408)] {
            assert!(!Schedule::Ninfer.admits(rows, channels, width));
        }
        assert!(!Schedule::Split.admits(64, 17408, 5120));
    }

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("split")).unwrap(), Schedule::Split);
        assert!(parse(Some("Ninfer")).is_err());
    }

    #[test]
    fn mma_switch_selects_the_cp_async_entry() {
        assert_eq!(kernel(Mma::Legacy), "fp8_a8_swiglu_prefill");
        assert_eq!(kernel(Mma::Mxf8), "fp8_a8_swiglu_prefill_mxf8");
        let get = |name: &str| -> Result<String> { Ok(name.to_owned()) };
        for (mma, expected) in [(Mma::Legacy, KERNEL), (Mma::Mxf8, MXF8_KERNEL)] {
            let (schedule, function) = select(Schedule::Ninfer, mma, get).unwrap();
            assert_eq!(
                (schedule, function.as_deref()),
                (Schedule::Ninfer, Some(expected))
            );
            let (schedule, function) = select(Schedule::Split, mma, get).unwrap();
            assert_eq!((schedule, function), (Schedule::Split, None));
        }
    }

    #[test]
    fn mma_switch_selects_matching_entries_on_both_paths() {
        let pairs = [
            (
                Mma::Legacy,
                "fp8_a8_swiglu_prefill",
                "fp8_a8_swiglu_prefill_tma",
            ),
            (
                Mma::Mxf8,
                "fp8_a8_swiglu_prefill_mxf8",
                "fp8_a8_swiglu_prefill_tma_mxf8",
            ),
        ];
        for (mma, cp_async, tma) in pairs {
            assert_eq!((kernel(mma), mma.kernel()), (cp_async, tma));
        }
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
