//! NInfer-shaped chunked GDN prefill (`MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=ninfer`).
//!
//! Replaces the one `gdn_recurrent` launch of a forward with at least
//! [`NINFER_MIN_ROWS`] rows by two launches covering the whole prompt:
//! `gdn_chunk_ninfer_prepare` (one CTA per value head and 16-row chunk) and
//! `gdn_chunk_ninfer_recurrence` (one CTA per value head and 64-column value
//! tile, state held in registers across all chunks). Device code lives in
//! `kernels/nvptx/gdn_chunked_ninfer*`. Inputs, the persistent recurrent state
//! (updated in place) and the BF16 output keep the `gdn_recurrent` layouts.
//! The FP32 unrounded output slot is not written; nothing downstream reads it.

use super::super::driver::{Function, Module};
use super::{
    ops::{Args, Enqueue, to_u32},
    plan::ArenaPlan,
    program::{Shapes, Slots},
};
use crate::kernels::{gdn_prefill_fused, gdn_prefill_schedule::NINFER_MIN_ROWS};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};

const CHUNK_ROWS: usize = 16;
const STATE_WIDTH: usize = 128;
/// Value columns per recurrence CTA (`value_tile` 64 for 48 value heads on
/// 170 SMs, as NInfer selects).
const VALUE_TILE: usize = 64;
const THREADS: usize = 256;
/// `QkChunk`: BF16 Q and K, 16 rows of 128.
const QK_CHUNK_BYTES: usize = 8192;
/// `ControlChunk`: solve, masked QK, prefix, suffix and padding.
const CONTROL_CHUNK_BYTES: usize = 2304;
/// Dynamic shared memory of the recurrence kernel: two stages of
/// (QkChunk + ControlChunk + BF16 value tile), FP32 snapshot and delta.
pub(super) const RECURRENCE_SHARED_BYTES: u32 = (2
    * (QK_CHUNK_BYTES + CONTROL_CHUNK_BYTES + CHUNK_ROWS * VALUE_TILE * 2)
    + STATE_WIDTH * VALUE_TILE * 4
    + CHUNK_ROWS * VALUE_TILE * 4) as u32;

const KERNELS: [&str; 2] = ["gdn_chunk_ninfer_prepare", "gdn_chunk_ninfer_recurrence"];
const QK: &str = "gdn.ninfer.qk";
const CONTROL: &str = "gdn.ninfer.control";

pub(super) struct Kernels<'m, 'ctx> {
    prepare: Function<'m, 'ctx>,
    /// Prepare with the Q/K L2 normalization folded in; `MESH_SPECIALIZE_GDN_PREFILL_FUSED=on`.
    prepare_fused: Option<Function<'m, 'ctx>>,
    recurrence: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Self> {
        let get = |name: &str| {
            module
                .function(name)
                .with_context(|| format!("resolve NInfer chunked GDN kernel {name}"))
        };
        let recurrence = get(KERNELS[1])?;
        recurrence.set_max_dynamic_shared(RECURRENCE_SHARED_BYTES)?;
        let prepare_fused = gdn_prefill_fused::enabled()?
            .then(|| get(gdn_prefill_fused::KERNEL))
            .transpose()?;
        Ok(Self {
            prepare: get(KERNELS[0])?,
            prepare_fused,
            recurrence,
        })
    }

    /// Whether prefill layers skip `gdn_qk_norm` and normalize inside prepare.
    pub(super) fn fused(&self) -> bool {
        self.prepare_fused.is_some()
    }
}

/// Device addresses of the planned chunk workspace.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scratch {
    qk: u64,
    control: u64,
}

/// Arena buffers for a `rows`-row forward: `[key_head][chunk]` QkChunk and
/// `[value_head][chunk]` ControlChunk.
pub(super) fn buffers(s: &Shapes, rows: usize) -> Result<[(&'static str, usize); 2]> {
    let (kh, vh, width) = (s.gdn_key_heads, s.gdn_value_heads, s.gdn_head_width);
    ensure!(
        kh > 0 && vh.is_multiple_of(kh) && vh > 0 && width == STATE_WIDTH,
        "NInfer chunked GDN prefill needs value heads divisible by key heads and width {STATE_WIDTH}"
    );
    let chunks = rows.div_ceil(CHUNK_ROWS);
    Ok([
        (QK, kh * chunks * QK_CHUNK_BYTES),
        (CONTROL, vh * chunks * CONTROL_CHUNK_BYTES),
    ])
}

/// Whether a planned buffer list belongs to this schedule.
pub(super) fn owns(scratch: &[(&str, usize)]) -> bool {
    scratch.iter().any(|&(name, _)| name == QK)
}

/// Resolve the workspace addresses; `None` when the plan has none.
pub(super) fn resolve(plan: &ArenaPlan, base: u64) -> Result<Option<Scratch>> {
    if plan.offset(QK).is_none() {
        return Ok(None);
    }
    let at = |name: &str| -> Result<u64> {
        base.checked_add(u64::try_from(plan.get(name)?.offset)?)
            .with_context(|| format!("arena address overflow for `{name}`"))
    };
    Ok(Some(Scratch {
        qk: at(QK)?,
        control: at(CONTROL)?,
    }))
}

pub(super) fn report() -> Value {
    json!({
        "kernels": KERNELS,
        "chunk_rows": CHUNK_ROWS,
        "value_tile": VALUE_TILE,
        "recurrence_shared_bytes": RECURRENCE_SHARED_BYTES,
        "applies_to": format!("forward rows >= {NINFER_MIN_ROWS}; shorter forwards keep gdn_recurrent"),
        "state": "persistent recurrent slot updated in place",
        "arithmetic": "NInfer chunk form: BF16/TF32 MMA, BF16 Q/K; not bit-identical to gdn_recurrent",
    })
}

/// One forward's GDN recurrence inputs.
pub(super) struct Io<'a> {
    pub(super) slots: &'a Slots,
    pub(super) state: u64,
    pub(super) rows: usize,
    /// `gdn_qk_norm` was skipped; prepare reads the conv output and normalizes Q/K.
    pub(super) fused_prepare: bool,
}

/// Enqueue prepare and recurrence for the whole forward.
pub(super) fn enqueue(e: &Enqueue<'_, '_, '_, '_>, shapes: &Shapes, io: &Io<'_>) -> Result<()> {
    let kernels = e
        .kernels
        .gdn_chunked_ninfer
        .as_ref()
        .context("NInfer chunked GDN kernels were not resolved")?;
    let scratch = io
        .slots
        .gdn_chunk_ninfer
        .context("NInfer chunked GDN workspace was not planned")?;
    let g = &io.slots.gdn;
    let (kh, vh) = (
        to_u32(shapes.gdn_key_heads)?,
        to_u32(shapes.gdn_value_heads)?,
    );
    let rows = to_u32(io.rows)?;
    let chunks = to_u32(io.rows.div_ceil(CHUNK_ROWS))?;
    let (prepare_kernel, prepare) =
        match kernels.prepare_fused.as_ref().filter(|_| io.fused_prepare) {
            Some(fused) => (
                fused,
                Args::new().ptrs(&[
                    g.conv[1],
                    g.gates[1],
                    g.gates[0],
                    scratch.qk,
                    scratch.control,
                ]),
            ),
            None => (
                &kernels.prepare,
                Args::new().ptrs(&[
                    g.q,
                    g.k,
                    g.gates[1],
                    g.gates[0],
                    scratch.qk,
                    scratch.control,
                ]),
            ),
        };
    let prepare = prepare.u32(rows).u32(kh).u32(vh);
    e.launch(
        prepare_kernel,
        [vh * chunks, 1, 1],
        [to_u32(THREADS)?, 1, 1],
        prepare,
    )?;
    let recurrence = Args::new()
        .ptrs(&[
            scratch.qk,
            scratch.control,
            g.conv[1],
            io.state,
            io.state,
            g.recurrent[0],
        ])
        .u32(rows)
        .u32(kh)
        .u32(vh);
    e.launch_shared(
        &kernels.recurrence,
        [
            [vh * to_u32(STATE_WIDTH / VALUE_TILE)?, 1, 1],
            [to_u32(THREADS)?, 1, 1],
        ],
        RECURRENCE_SHARED_BYTES,
        recurrence,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_scales_with_chunks() {
        let shapes = Shapes {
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
        };
        let [(_, qk), (_, control)] = buffers(&shapes, 17).expect("buffers");
        assert_eq!(qk, 16 * 2 * QK_CHUNK_BYTES);
        assert_eq!(control, 48 * 2 * CONTROL_CHUNK_BYTES);
        assert!(owns(&buffers(&shapes, 16).expect("buffers")));
    }

    #[test]
    fn recurrence_shared_fits_sm120() {
        assert_eq!(RECURRENCE_SHARED_BYTES, 61_952);
        const { assert!(RECURRENCE_SHARED_BYTES <= 99 * 1024) };
    }
}
