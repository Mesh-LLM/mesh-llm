//! Arithmetic trial for the three prefill activation producers. Reuse the
//! fused edge's arena lifetimes and publish the same row-major planes.
use super::super::driver::Function;
use super::{
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
};
use anyhow::{Result, bail};
use std::{cell::Cell, ffi::OsStr};

const ENV: &str = "MESH_SPECIALIZE_PREFILL_NINFER_QUANT";
const NORM: &str = "ninfer_prefill_rmsnorm";
const NVFP4: &str = "ninfer_prefill_nvfp4";
const FP8: [&str; 3] = [
    "ninfer_prefill_fp8_5120",
    "ninfer_prefill_fp8_6144",
    "ninfer_prefill_fp8_17408",
];

pub(super) struct Kernels<'m, 'ctx> {
    pub(super) full: Option<Full<'m, 'ctx>>,
    fp8_rows: [Function<'m, 'ctx>; 2],
    fp8_count: [Cell<usize>; 3],
}

pub(super) struct Full<'m, 'ctx> {
    norm: Function<'m, 'ctx>,
    fp8_5120: Function<'m, 'ctx>,
    nvfp4: Function<'m, 'ctx>,
    norm_count: Cell<usize>,
    nvfp4_count: Cell<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Selection {
    Fp8Rows,
    Full,
}

fn selection(value: Option<&OsStr>) -> Result<Option<Selection>> {
    match value {
        None => Ok(None),
        Some(v) if v == "off" => Ok(None),
        Some(v) if v == "fp8-rows" => Ok(Some(Selection::Fp8Rows)),
        Some(v) if v == "on" => Ok(Some(Selection::Full)),
        Some(v) => bail!("{ENV} must be off, fp8-rows, or on (found {v:?})"),
    }
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(
        get: impl Fn(&str) -> Result<Function<'m, 'ctx>>,
    ) -> Result<Option<Self>> {
        let Some(selected) = selection(std::env::var_os(ENV).as_deref())? else {
            return Ok(None);
        };
        let full = match selected {
            Selection::Fp8Rows => None,
            Selection::Full => Some(Full {
                norm: get(NORM)?,
                fp8_5120: get(FP8[0])?,
                nvfp4: get(NVFP4)?,
                norm_count: Cell::new(0),
                nvfp4_count: Cell::new(0),
            }),
        };
        Ok(Some(Self {
            full,
            fp8_rows: [get(FP8[1])?, get(FP8[2])?],
            fp8_count: Default::default(),
        }))
    }
}

pub(super) fn report(k: Option<&Kernels<'_, '_>>) -> serde_json::Value {
    let full = k.and_then(|k| k.full.as_ref());
    serde_json::json!({
        "env": ENV, "enabled": k.is_some(), "classification": "CHANGED",
        "scope": "explicit noncanonical prefill; counts are host enqueue decisions",
        "launches": {
            (NORM): full.map_or(0, |k| k.norm_count.get()),
            (NVFP4): full.map_or(0, |k| k.nvfp4_count.get()),
            (FP8[0]): k.map_or(0, |k| k.fp8_count[0].get()),
            (FP8[1]): k.map_or(0, |k| k.fp8_count[1].get()),
            (FP8[2]): k.map_or(0, |k| k.fp8_count[2].get()),
        }
    })
}

impl Enqueue<'_, '_, '_, '_> {
    pub(super) fn fused_normalized_output(&self, output: u64, keep: bool) -> u64 {
        if keep
            || self
                .kernels
                .ninfer_quant
                .as_ref()
                .is_some_and(|k| k.full.is_some())
        {
            output
        } else {
            0
        }
    }

    pub(super) fn ninfer_fp8_quantizer(&self, width: usize) -> Option<&Function<'_, '_>> {
        if !self.prefill || self.canonical {
            return None;
        }
        let k = self.kernels.ninfer_quant.as_ref()?;
        let (i, function) = match width {
            5120 => (0, &k.full.as_ref()?.fp8_5120),
            6144 => (1, &k.fp8_rows[0]),
            17408 => (2, &k.fp8_rows[1]),
            _ => return None,
        };
        k.fp8_count[i].set(k.fp8_count[i].get() + 1);
        Some(function)
    }

    pub(super) fn ninfer_nvfp4_quantize(
        &self,
        k: &Full<'_, '_>,
        planes: [u64; 4],
        groups: usize,
        divisor: f32,
    ) -> Result<()> {
        self.launch(
            &k.nvfp4,
            [to_u32(groups.div_ceil(256))?, 1, 1],
            [256, 1, 1],
            Args::new().ptrs(&planes).u32(to_u32(groups)?).f32(divisor),
        )?;
        k.nvfp4_count.set(k.nvfp4_count.get() + 1);
        Ok(())
    }

    pub(super) fn ninfer_norm_quantize(
        &self,
        k: &Full<'_, '_>,
        inputs: [u64; 4],
        outputs: [u64; 2],
        slots: &ProjectionSlots,
        rows: usize,
        scale: Option<f32>,
    ) -> Result<()> {
        self.launch(
            &k.norm,
            [to_u32(rows)?, 1, 1],
            [256, 1, 1],
            Args::new().ptrs(&inputs).ptrs(&outputs),
        )?;
        k.norm_count.set(k.norm_count.get() + 1);
        let normalized = outputs[1];
        match scale {
            Some(divisor) => self.ninfer_nvfp4_quantize(
                k,
                [normalized, slots.codes, slots.scales, 0],
                rows * 320,
                divisor,
            ),
            None => self.quantize_fp8_input(normalized, slots.codes, slots.scales, rows, 5120),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_quant_selector_preserves_default_and_resolves_fp8_rows() {
        for (value, want) in [
            (None, None),
            (Some("off"), None),
            (Some("on"), Some(Selection::Full)),
            (Some("fp8-rows"), Some(Selection::Fp8Rows)),
        ] {
            assert_eq!(selection(value.map(OsStr::new)).unwrap(), want);
        }
        assert!(selection(Some(OsStr::new("fp8"))).is_err());
    }
}
