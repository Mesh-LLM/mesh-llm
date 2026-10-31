//! Opt-in measured W4 projection for the attention input only.
use super::super::{
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
    weights::{Arithmetic, ProjectionWeights},
};
use super::{Kernel, Pointers, Schedule};
use crate::kernels::cuda::driver::{Function, Module};
use anyhow::{Context as _, Result, bail};
use serde_json::{Value, json};
use std::cell::Cell;

const ENV: &str = "MESH_SPECIALIZE_FP8_ATTN_W4";
const KERNEL: &str = "fp8_gap_attn_t5_w4s1";

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be on or off, got {other:?}"),
    }
}

fn admitted(enabled: bool, rows: usize, shape: [usize; 2], current: Option<Kernel>) -> bool {
    enabled
        && rows == 5
        && shape[0] == 5120
        && shape[1] >= 10_240
        && current == Some(Kernel::Fp8W16S1)
}

pub(super) struct AttentionW4<'m, 'ctx> {
    pub(super) requested: bool,
    function: Option<Function<'m, 'ctx>>,
    applied: Cell<usize>,
}

impl<'m, 'ctx> AttentionW4<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>, schedule: Schedule) -> Result<Self> {
        let requested = parse(std::env::var(ENV).ok().as_deref())?;
        let function = if requested && schedule.is_ninfer() {
            Some(
                module
                    .function(KERNEL)
                    .context("resolve attention W4 kernel")?,
            )
        } else {
            None
        };
        Ok(Self {
            requested,
            function,
            applied: Cell::new(0),
        })
    }

    pub(super) fn report(&self) -> Value {
        json!({
            "env": ENV, "requested": if self.requested { "on" } else { "off" },
            "kernel": KERNEL, "resolved": self.function.is_some(),
            "actual_enqueues": self.applied.get(), "classification": "CHANGED",
            "live_scope": "noncanonical attention input, ninfer verify, FP8, T5, K5120, N >= 10240, N % 16 == 0",
            "block": [128, 1, 1], "grid": "[N/16,1,1]", "static_shared_bytes": 8192,
            "counts_are": "successful host enqueues including capture, excluding graph replays",
        })
    }
}

impl Enqueue<'_, '_, '_, '_> {
    pub(in crate::kernels::cuda::stream_forward) fn verify_attention_w4(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<bool> {
        if self.canonical || !matches!(w.arithmetic, Arithmetic::Fp8) {
            return Ok(false);
        }
        let verify = &self.kernels.verify;
        let candidate = &verify.attention_w4;
        let pointers = Pointers {
            input,
            weight: w.weight,
            scale: w.scale,
            values: s.values,
            raw: s.raw,
        };
        let shape = [w.width, w.channels];
        if !admitted(
            candidate.requested,
            rows,
            shape,
            verify.schedule.admit_fp8(rows, shape, &pointers),
        ) {
            return Ok(false);
        }
        let function = candidate
            .function
            .as_ref()
            .context("attention W4 function unresolved")?;
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, s.values, s.raw])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .u32(to_u32(rows)?);
        self.launch(
            function,
            [to_u32(w.channels / 16)?, 1, 1],
            [128, 1, 1],
            args,
        )?;
        candidate
            .applied
            .set(candidate.applied.get().saturating_add(1));
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_defaults_off_and_rejects_unknown_values() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some("off")).unwrap());
        assert!(parse(Some("on")).unwrap());
        assert!(parse(Some("auto")).is_err());
    }

    #[test]
    fn attention_selection_requires_measured_shape_and_parent_admission() {
        let pointers = Pointers {
            input: 16,
            weight: 32,
            scale: 2,
            values: 2,
            raw: 4,
        };
        for n in [1024, 6144, 10_224, 10_240, 12_288, 14_336, 16_384] {
            for rows in 1..=6 {
                for enabled in [false, true] {
                    let shape = [5120, n];
                    let current = Schedule::Ninfer.admit_fp8(rows, shape, &pointers);
                    assert_eq!(
                        admitted(enabled, rows, shape, current),
                        enabled && rows == 5 && n >= 10_240
                    );
                }
            }
        }
        assert!(!admitted(true, 5, [5120, 12_288], None));
        assert!(!admitted(true, 5, [6144, 12_288], Some(Kernel::Fp8W8S2)));
        let bad = Pointers {
            input: 1,
            ..pointers
        };
        assert!(!admitted(
            true,
            5,
            [5120, 12_288],
            Schedule::Ninfer.admit_fp8(5, [5120, 12_288], &bad)
        ));
    }
}
