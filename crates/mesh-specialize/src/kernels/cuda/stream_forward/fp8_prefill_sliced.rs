//! Small-row FP8 prefill projections on NInfer's A16 sliced-K instances
//! (`MESH_SPECIALIZE_FP8_PREFILL_SLICED`, default on; `off` keeps `fp8_linear_exact4`). NInfer 2c94555b
//! `src/ops/linear/projection/fp8/shapes/*.cu` `launch_a16` runs 2..32-token FP8 projections on
//! `Fp8SlicedInstance<T,W,S>`; we route the rows our A8 thresholds
//! (`fp8_prefill_schedule::admits`) leave to `fp8_linear_exact4`, 6..threshold-1 per shape.
//! CHANGED arithmetic (BF16 activations, MMA summation order): gated by the NLL check.

use super::super::driver::{Function, Module};
use super::{
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
    weights::{Arithmetic, ProjectionWeights},
};
use anyhow::{Result, bail};
use std::{cell::Cell, sync::OnceLock};

pub(super) const ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_SLICED";

/// One NInfer instance: entry, block threads, dynamic shared bytes, max tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kernel {
    T8W4S1,
    T16W4S1,
    T16W8S2,
    T16W4S2,
    T32W8S1,
}

impl Kernel {
    const ALL: [Self; 5] = [
        Self::T8W4S1,
        Self::T16W4S1,
        Self::T16W8S2,
        Self::T16W4S2,
        Self::T32W8S1,
    ];

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::T8W4S1 => "fp8_a16_sliced_t8_w4s1",
            Self::T16W4S1 => "fp8_a16_sliced_t16_w4s1",
            Self::T16W8S2 => "fp8_a16_sliced_t16_w8s2",
            Self::T16W4S2 => "fp8_a16_sliced_t16_w4s2",
            Self::T32W8S1 => "fp8_a16_sliced_t32_w8s1",
        }
    }

    pub(super) const fn threads(self) -> u32 {
        match self {
            Self::T8W4S1 | Self::T16W4S1 | Self::T16W4S2 => 128,
            Self::T16W8S2 | Self::T32W8S1 => 256,
        }
    }

    /// NInfer `kStagingBytes` (`S * (16 * W * 64 + W * T * 128)`).
    pub(super) const fn shared(self) -> u32 {
        match self {
            Self::T8W4S1 => 8_192,
            Self::T16W4S1 => 12_288,
            Self::T16W8S2 => 49_152,
            Self::T16W4S2 => 24_576,
            Self::T32W8S1 => 40_960,
        }
    }

    /// Token capacity of one launch (NInfer's `T`).
    const fn tokens(self) -> usize {
        match self {
            Self::T8W4S1 => 8,
            Self::T16W4S1 | Self::T16W8S2 | Self::T16W4S2 => 16,
            Self::T32W8S1 => 32,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// NInfer's instance for `rows` tokens of a `[width, channels]` projection, restricted to the
/// rows our A8 thresholds hand to `fp8_linear_exact4` (from 6 rows; 2..5 are verify's).
pub(super) fn select(rows: usize, [width, channels]: [usize; 2]) -> Option<Kernel> {
    if rows < 6 {
        return None;
    }
    match (width, channels) {
        // n14336_k5120.cu:16-18 `<16,4,1>` <= 16; A8 from 12 rows here.
        (5120, 12288 | 1024) if rows <= 11 => Some(Kernel::T16W4S1),
        // n34816_k5120.cu:17-19 `<8,4,1>` 5..8; A8 is admitted for every row count (prefill
        // admission starts at 9), so 6..8 fall back today.
        (5120, 17408) if rows <= 8 => Some(Kernel::T8W4S1),
        // GDN qkv / z, split from n16384_k5120.cu:10-20 (`Sliced16` = 4 K-warps, 16 tokens, one
        // stage, <= 16 tokens); A8 admits them from 11 rows here.
        (5120, 10240 | 6144) if rows <= 10 => Some(Kernel::T16W4S1),
        // n5120_k6144.cu:16-21 `<16,8,2>` <= 16, `<16,4,2>` 17..32 (two 16-token slices).
        (6144, 5120) if rows <= 16 => Some(Kernel::T16W8S2),
        // Launched as two slices of at most 16 tokens (`Enqueue::fp8_prefill_sliced`).
        (6144, 5120) if rows <= 24 => Some(Kernel::T16W4S2),
        // n5120_k17408.cu:20-25 `<16,8,2>` 9..16, `<32,8,1>` 17..32; `<8,8,2>` <= 8 is
        // `fp8_a16_small_t_w8s2`, which this module does not own.
        (17408, 5120) if (9..=16).contains(&rows) => Some(Kernel::T16W8S2),
        (17408, 5120) if (17..=24).contains(&rows) => Some(Kernel::T32W8S1),
        _ => None,
    }
}

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be on or off, got {other:?}"),
    }
}

pub(super) fn current() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    match VALUE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(value) => Ok(*value),
        Err(error) => bail!("{error}"),
    }
}

/// Resolved entries plus per-kernel selection counters for the execution report.
pub(super) struct Kernels<'m, 'ctx> {
    functions: [Function<'m, 'ctx>; 5],
    pub(super) selected: [Cell<usize>; 5],
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    /// `None` unless the switch is on.
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        if !current()? {
            return Ok(None);
        }
        let mut functions = Vec::with_capacity(5);
        for kernel in Kernel::ALL {
            let function = module.function(kernel.name())?;
            function.set_max_dynamic_shared(kernel.shared())?;
            functions.push(function);
        }
        let Ok(functions) = <[Function<'m, 'ctx>; 5]>::try_from(functions) else {
            bail!("sliced-K entry count");
        };
        Ok(Some(Self {
            functions,
            selected: Default::default(),
        }))
    }

    pub(super) fn function(&self, kernel: Kernel) -> &Function<'m, 'ctx> {
        let counter = &self.selected[kernel.index()];
        counter.set(counter.get() + 1);
        &self.functions[kernel.index()]
    }

    pub(super) fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "env": ENV,
            "selected": Kernel::ALL
                .iter()
                .map(|kernel| (kernel.name(), self.selected[kernel.index()].get()))
                .collect::<std::collections::BTreeMap<_, _>>(),
        })
    }
}

/// Shared admission for producers deciding whether BF16 must be retained and for the launcher.
pub(super) fn admitted(
    resolved: bool,
    w: &ProjectionWeights,
    input: u64,
    s: &ProjectionSlots,
    rows: usize,
) -> Option<Kernel> {
    let aligned = input.is_multiple_of(16)
        && w.weight.is_multiple_of(16)
        && w.scale.is_multiple_of(2)
        && s.values.is_multiple_of(2)
        && s.raw.is_multiple_of(4);
    if !resolved
        || !matches!(w.arithmetic, Arithmetic::Fp8)
        || !w.channels.is_multiple_of(16)
        || !aligned
    {
        return None;
    }
    select(rows, [w.width, w.channels])
}

impl Enqueue<'_, '_, '_, '_> {
    /// Launch NInfer's sliced-K instance for this shape and row count: `(input, codes, scales,
    /// out, raw, n, k, tokens)`, grid `n / 16`. Reads the BF16 input directly (no quantization).
    pub(super) fn fp8_prefill_sliced(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<bool> {
        let Some(kernels) = self.kernels.fp8_prefill_sliced.as_ref() else {
            return Ok(false);
        };
        let Some(kernel) = admitted(true, w, input, s, rows) else {
            return Ok(false);
        };
        // Rows beyond one launch's capacity (NInfer's 17..32-row `<16,4,2>` case) run as
        // consecutive token slices: every operand is row-major `[tokens, ..]`, so a slice is the
        // same launch with its row-offset input and output planes. Offsets are multiples of
        // 16 rows of `width` BF16 / `channels` BF16 and FP32 values (`channels % 16 == 0`), so
        // the alignment checked above holds for every slice.
        for first in (0..rows).step_by(kernel.tokens()) {
            let count = kernel.tokens().min(rows - first);
            let args = Args::new()
                .ptrs(&[
                    input + u64::try_from(first * w.width * 2)?,
                    w.weight,
                    w.scale,
                    s.values + u64::try_from(first * w.channels * 2)?,
                    s.raw + u64::try_from(first * w.channels * 4)?,
                ])
                .u32(to_u32(w.channels)?)
                .u32(to_u32(w.width)?)
                .u32(to_u32(count)?);
            let grid = [to_u32(w.channels / 16)?, 1, 1];
            self.launch_shared(
                kernels.function(kernel),
                [grid, [kernel.threads(), 1, 1]],
                kernel.shared(),
                args,
            )?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_requires_resolved_aligned_fp8_operands() {
        let weight = ProjectionWeights {
            weight: 16,
            scale: 32,
            width: 5120,
            channels: 12288,
            arithmetic: Arithmetic::Fp8,
        };
        let slots = ProjectionSlots {
            codes: 64,
            scales: 80,
            effective: 0,
            values: 96,
            raw: 112,
        };
        for channels in [12288, 1024] {
            let weight = ProjectionWeights { channels, ..weight };
            for rows in 9..=11 {
                assert_eq!(
                    admitted(true, &weight, 128, &slots, rows),
                    Some(Kernel::T16W4S1)
                );
                assert_eq!(admitted(false, &weight, 128, &slots, rows), None);
                for input in [129, 130, 132, 136] {
                    assert_eq!(admitted(true, &weight, input, &slots, rows), None);
                }
                for invalid in [
                    ProjectionWeights {
                        weight: 17,
                        ..weight
                    },
                    ProjectionWeights {
                        weight: 24,
                        ..weight
                    },
                    ProjectionWeights {
                        scale: 33,
                        ..weight
                    },
                    ProjectionWeights {
                        width: 5121,
                        ..weight
                    },
                    ProjectionWeights {
                        channels: channels + 1,
                        ..weight
                    },
                    ProjectionWeights {
                        channels: channels + 16,
                        ..weight
                    },
                    ProjectionWeights {
                        arithmetic: Arithmetic::Nvfp4 {
                            input_scale: 1.0,
                            factor: 1.0,
                            inverse_weight_divisor: 1.0,
                        },
                        ..weight
                    },
                ] {
                    assert_eq!(admitted(true, &invalid, 128, &slots, rows), None);
                }
                for invalid in [
                    ProjectionSlots {
                        values: 97,
                        ..slots
                    },
                    ProjectionSlots { raw: 113, ..slots },
                    ProjectionSlots { raw: 114, ..slots },
                ] {
                    assert_eq!(admitted(true, &weight, 128, &invalid, rows), None);
                }
            }
            assert_eq!(admitted(true, &weight, 128, &slots, 12), None);
        }
    }

    #[test]
    fn sliced_admission_does_not_require_quantized_input_slots() {
        let weight = ProjectionWeights {
            weight: 16,
            scale: 32,
            width: 5120,
            channels: 1024,
            arithmetic: Arithmetic::Fp8,
        };
        let slots = ProjectionSlots {
            codes: 1,
            scales: 1,
            effective: 1,
            values: 2,
            raw: 4,
        };
        assert_eq!(
            admitted(true, &weight, 128, &slots, 9),
            Some(Kernel::T16W4S1)
        );
    }

    #[test]
    fn defaults_on_and_rejects_junk() {
        assert!(parse(None).unwrap());
        assert!(!parse(Some("off")).unwrap());
        assert!(parse(Some("on")).unwrap());
        assert!(parse(Some("1")).is_err());
    }

    #[test]
    fn selects_ninfer_instances_below_our_a8_thresholds() {
        assert_eq!(select(5, [5120, 12288]), None);
        assert_eq!(select(9, [5120, 12288]), Some(Kernel::T16W4S1));
        assert_eq!(select(12, [5120, 12288]), None);
        assert_eq!(select(8, [5120, 17408]), Some(Kernel::T8W4S1));
        assert_eq!(select(9, [5120, 17408]), None);
        assert_eq!(select(16, [6144, 5120]), Some(Kernel::T16W8S2));
        assert_eq!(select(17, [6144, 5120]), Some(Kernel::T16W4S2));
        assert_eq!(select(24, [6144, 5120]), Some(Kernel::T16W4S2));
        assert_eq!(select(25, [6144, 5120]), None);
        assert_eq!(select(8, [17408, 5120]), None);
        assert_eq!(select(16, [17408, 5120]), Some(Kernel::T16W8S2));
        assert_eq!(select(24, [17408, 5120]), Some(Kernel::T32W8S1));
        assert_eq!(select(25, [17408, 5120]), None);
        assert_eq!(select(9, [5120, 10240]), Some(Kernel::T16W4S1));
        assert_eq!(select(10, [5120, 6144]), Some(Kernel::T16W4S1));
        assert_eq!(select(11, [5120, 10240]), None);
    }

    #[test]
    fn shared_bytes_match_ninfer_staging() {
        for kernel in Kernel::ALL {
            let (t, w, s) = match kernel {
                Kernel::T8W4S1 => (8, 4, 1),
                Kernel::T16W4S1 => (16, 4, 1),
                Kernel::T16W8S2 => (16, 8, 2),
                Kernel::T16W4S2 => (16, 4, 2),
                Kernel::T32W8S1 => (32, 8, 1),
            };
            assert_eq!(kernel.shared(), s * (16 * w * 64 + w * t * 128));
            assert_eq!(kernel.threads(), w * 32);
            assert_eq!(kernel.tokens(), t as usize);
        }
    }
}
