use super::{Function, Module, resolve};
use crate::kernels::fp8_attention_schedule::{self, Kernel, V2_KERNELS};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use std::cell::Cell;

/// Hardware-decode twins of `V2_KERNELS` (`MESH_SPECIALIZE_KV_FP8_HW_DECODE=on`).
const V2_KERNELS_HW: [&str; 2] = [
    "attention_split_fine_fp8_v2_hw",
    "attention_split_fine_fp8_v2_hw_position",
];

pub(super) struct Verify<'m, 'ctx> {
    requested: Kernel,
    fine: bool,
    names: [&'static str; 2],
    partial: Option<[Function<'m, 'ctx>; 2]>,
    selected: Cell<usize>,
}

impl<'m, 'ctx> Verify<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>, fine: bool, hw: bool) -> Result<Self> {
        let requested = fp8_attention_schedule::from_env()?;
        let names = if hw { V2_KERNELS_HW } else { V2_KERNELS };
        let partial = match requested {
            Kernel::V1 => None,
            Kernel::V2 if fine => Some(resolve(module, &names)?),
            Kernel::V2 => None,
        };
        Ok(Self {
            requested,
            fine,
            names,
            partial,
            selected: Cell::new(0),
        })
    }

    pub(super) fn validate_input(&self, q: u64, rows: usize, past: usize) -> Result<()> {
        ensure!(
            !self.requested.uses_v2(rows, past, self.fine) || q.is_multiple_of(16),
            "FP8 verify attention v2 requires a 16-byte aligned Q matrix"
        );
        Ok(())
    }

    pub(super) fn graph_admits(&self, rows: usize, past: usize) -> bool {
        if crate::kernels::kv_dtype::grouped::from_env()
            .is_ok_and(|mode| mode == crate::kernels::kv_dtype::grouped::Mode::On)
        {
            return crate::kernels::kv_dtype::grouped::uses(rows);
        }
        self.requested.graph_admits(rows, past, self.fine)
    }

    pub(super) fn capture_past(&self, rows: usize, past: usize) -> usize {
        self.requested.capture_past(rows, past, self.fine)
    }

    pub(super) fn partial(
        &self,
        rows: usize,
        past: usize,
        positional: bool,
    ) -> Result<Option<&Function<'m, 'ctx>>> {
        if !self.requested.uses_v2(rows, past, self.fine) {
            return Ok(None);
        }
        let handles = self
            .partial
            .as_ref()
            .context("FP8 v2 attention handles unresolved")?;
        Ok(Some(&handles[usize::from(positional)]))
    }

    pub(super) fn record_selected(&self) {
        self.selected.set(self.selected.get().saturating_add(1));
    }

    pub(super) fn report(&self) -> Value {
        json!({
            "env": fp8_attention_schedule::ENV,
            "requested": self.requested.name(),
            "kernels": self.names,
            "resolved": self.partial.is_some(),
            "selected": self.selected.get(),
            "counts_are": "host partial enqueues, including capture, excluding graph replays",
            "admission": "fine rows 2..=8 with nonzero actual past; M1 and zero-past verify retain v1",
            "graph": "positive-past v2 capture uses a representative host past; every replay reads actual ingress past",
            "status": "v2 correctness, quality, safety and speed gates pending",
        })
    }
}
