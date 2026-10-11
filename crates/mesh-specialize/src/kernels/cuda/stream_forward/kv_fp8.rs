//! Opt-in FP8 KV storage (`MESH_SPECIALIZE_KV_DTYPE=fp8`) for the eager stream forward.
//!
//! Persistent state holds E4M3FN code planes `[capacity, kv_heads, 256]` in the
//! `attention.k`/`.v` regions, plus per-row FP16 `_scale` and u32 `_status` planes.
//! For each attention layer, `attention_kv_append` writes the new BF16 rows into
//! one BF16 scratch `[capacity, kv_heads, 256]` per K and V, shared by all layers.
//! The new rows are then encoded into state, and the live prefix `[0, past + rows)`
//! is decoded back into the scratch that the unchanged attention kernels read, so
//! every row attention consumes has round-tripped through FP8. Both codec kernels
//! come from `kernels/nvptx/kv_fp8.rs`; no other kernel is involved.
//!
//! With `MESH_SPECIALIZE_KV_FP8_DIRECT` on (default) and split-decode attention, forwards
//! of 1..=8 rows skip the scratch entirely and use [`direct`]; the scratch path above
//! remains for `...DIRECT=off`, other attention profiles and prompt chunks over 8 rows.

pub(super) mod direct;

use super::{
    layers::Step,
    ops::{Args, Enqueue, to_u32},
    program::Shapes,
    weights::AttentionWeights,
};
use crate::kernels::{
    cuda::{
        driver::{Buffer, Context},
        resident_state::ResidentState,
    },
    kv_dtype::{
        self, MAX_LAUNCH_ROWS, ROW_WIDTH, STATUS_NONFINITE_BF16, STATUS_SCALE_OUT_OF_RANGE,
    },
};
use anyhow::{Context as _, Result, bail, ensure};
use serde_json::{Value, json};
use std::cell::Cell;

const THREADS: u32 = 256;
const BF16_ROW_BYTES: usize = ROW_WIDTH * 2;
const CODE_ROW_BYTES: usize = ROW_WIDTH;
const SCALE_BYTES: usize = 2;
const STATUS_BYTES: usize = 4;

/// Scratch and launch counters owned by `StreamForward`; the codec handles live in
/// `Functions`. Every forward synchronizes its stream before these buffers are
/// reused or released.
pub(super) struct KvFp8<'ctx> {
    key_scratch: Buffer<'ctx>,
    value_scratch: Buffer<'ctx>,
    decode_status: Buffer<'ctx>,
    kv_heads: usize,
    capacity: usize,
    encode_launches: Cell<usize>,
    decode_launches: Cell<usize>,
}

/// One cache's persistent FP8 planes in session state.
#[derive(Clone, Copy)]
struct Planes {
    codes: u64,
    scales: u64,
    status: u64,
}

/// One attention layer's state planes, bound to this executor's scratch.
pub(super) struct Binding<'a, 'ctx> {
    kv: &'a KvFp8<'ctx>,
    key: Planes,
    value: Planes,
}

impl<'ctx> KvFp8<'ctx> {
    pub(super) fn new(context: &'ctx Context, shapes: &Shapes, capacity: usize) -> Result<Self> {
        ensure!(
            shapes.attention_width == ROW_WIDTH,
            "{}=fp8 requires attention width {ROW_WIDTH} (found {})",
            kv_dtype::ENV,
            shapes.attention_width
        );
        let rows = capacity
            .checked_mul(shapes.kv_heads)
            .context("FP8 KV row count overflows usize")?;
        ensure!(rows > 0, "FP8 KV storage needs at least one cache row");
        let scratch_bytes = rows
            .checked_mul(BF16_ROW_BYTES)
            .context("FP8 KV scratch extent overflows usize")?;
        Ok(Self {
            key_scratch: Buffer::new(context, scratch_bytes)?,
            value_scratch: Buffer::new(context, scratch_bytes)?,
            decode_status: Buffer::new(context, rows * STATUS_BYTES)?,
            kv_heads: shapes.kv_heads,
            capacity,
            encode_launches: Cell::new(0),
            decode_launches: Cell::new(0),
        })
    }

    /// Resolve and extent-check one layer's planes. Also used before the first
    /// enqueue, so a BF16 layout or foreign capacity is rejected before any launch.
    pub(super) fn bind<'a>(
        &'a self,
        state: &ResidentState<'_>,
        w: &AttentionWeights,
        step: &Step,
    ) -> Result<Binding<'a, 'ctx>> {
        ensure!(
            step.capacity == self.capacity,
            "FP8 KV session capacity differs from the configured scratch"
        );
        let rows = self.rows(self.capacity)?;
        let planes = |name: &str| -> Result<Planes> {
            Ok(Planes {
                codes: state.pointer(name, rows * CODE_ROW_BYTES)?,
                scales: state.pointer(&scale_region(name), rows * SCALE_BYTES)?,
                status: state.pointer(&status_region(name), rows * STATUS_BYTES)?,
            })
        };
        Ok(Binding {
            kv: self,
            key: planes(w.key_state.as_str())?,
            value: planes(w.value_state.as_str())?,
        })
    }

    /// Fail the forward when any row appended by `step` reported an encode error.
    /// Called after the stream synchronizes and before the cursor commits.
    pub(super) fn check_encode_status<'w>(
        &self,
        state: &ResidentState<'_>,
        layers: impl Iterator<Item = &'w AttentionWeights>,
        step: &Step,
    ) -> Result<()> {
        let first = self.rows(step.past)?;
        let count = self.rows(step.rows)?;
        let mut bytes = vec![0_u8; count * STATUS_BYTES];
        for w in layers {
            for cache in [&w.key_state, &w.value_state] {
                let region = status_region(cache);
                state.read_region_at(&region, first * STATUS_BYTES, &mut bytes)?;
                for (index, word) in bytes.as_chunks::<STATUS_BYTES>().0.iter().enumerate() {
                    let status = u32::from_le_bytes(*word);
                    if status != 0 {
                        let row = first + index;
                        bail!(
                            "FP8 KV encode failed for {cache} token {} head {}: status {status:#x} ({})",
                            row / self.kv_heads,
                            row % self.kv_heads,
                            describe(status)
                        );
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn encode_launches(&self) -> usize {
        self.encode_launches.get()
    }

    pub(super) fn decode_launches(&self) -> usize {
        self.decode_launches.get()
    }

    pub(super) fn workspace_bytes(&self) -> usize {
        self.key_scratch.len() + self.value_scratch.len() + self.decode_status.len()
    }

    pub(super) fn report(&self) -> Value {
        json!({
            "env": kv_dtype::ENV,
            "kernels": [kv_dtype::ENCODE_KERNEL, kv_dtype::DECODE_KERNEL],
            "state_layout": "attention.{k,v}: E4M3FN codes [capacity,kv_heads,256]; _scale: FP16 [capacity,kv_heads]; _status: u32 [capacity,kv_heads]",
            "scratch": "one BF16 [capacity,kv_heads,256] per K and V, shared by all attention layers",
            "order": "append BF16 rows to scratch, encode appended rows, decode [0,past+rows) into scratch, attention on scratch",
            "encode_status": "every appended row checked after synchronize, before commit; nonzero fails the forward",
            "decode_status": "written to one shared scratch per launch; not checked",
            "workspace_bytes": self.workspace_bytes(),
            "capacity": self.capacity,
            "launch_counts_are": "host enqueue counts of GPU launches; graph capture is rejected",
            "status": "unqualified opt-in; no Hadamard rotation",
        })
    }

    fn rows(&self, tokens: usize) -> Result<usize> {
        tokens
            .checked_mul(self.kv_heads)
            .context("FP8 KV row index overflows usize")
    }

    fn count(counter: &Cell<usize>) {
        counter.set(counter.get().saturating_add(1));
    }
}

impl Binding<'_, '_> {
    pub(super) fn key_scratch(&self) -> u64 {
        self.kv.key_scratch.pointer()
    }

    pub(super) fn value_scratch(&self) -> u64 {
        self.kv.value_scratch.pointer()
    }
}

impl Enqueue<'_, '_, '_, '_> {
    /// After `attention_kv_append` wrote rows `[past, past + rows)` into the BF16
    /// scratch: encode those rows into state, then decode the live prefix
    /// `[0, past + rows)` back into the scratch. Encode reads scratch and writes
    /// state; decode reads state and writes scratch plus the decode-status buffer;
    /// every pair of arguments therefore lies in distinct allocations.
    pub(super) fn kv_fp8_store(&self, binding: &Binding<'_, '_>, step: &Step) -> Result<()> {
        let kv = binding.kv;
        let encode = self
            .kernels
            .kv_fp8_encode
            .as_ref()
            .context("FP8 KV encode handle was not resolved")?;
        let decode = self
            .kernels
            .kv_fp8_decode
            .as_ref()
            .context("FP8 KV decode handle was not resolved")?;
        let first = kv.rows(step.past)?;
        let count = kv.rows(step.rows)?;
        let live = first
            .checked_add(count)
            .context("FP8 KV live row count overflows usize")?;
        ensure!(
            live <= kv.rows(kv.capacity)?,
            "FP8 KV rows exceed configured capacity"
        );
        ensure!(
            (1..=MAX_LAUNCH_ROWS).contains(&count),
            "FP8 KV encode rows must be in 1..={MAX_LAUNCH_ROWS}"
        );
        let caches = [
            (kv.key_scratch.pointer(), binding.key),
            (kv.value_scratch.pointer(), binding.value),
        ];
        for (scratch, planes) in caches {
            let args = Args::new()
                .ptrs(&[
                    offset(scratch, first, BF16_ROW_BYTES)?,
                    offset(planes.codes, first, CODE_ROW_BYTES)?,
                    offset(planes.scales, first, SCALE_BYTES)?,
                    offset(planes.status, first, STATUS_BYTES)?,
                ])
                .u32(to_u32(count)?);
            self.launch(encode, [to_u32(count)?, 1, 1], [THREADS, 1, 1], args)?;
            KvFp8::count(&kv.encode_launches);
        }
        for (scratch, planes) in caches {
            let mut start = 0;
            while start < live {
                let rows = (live - start).min(MAX_LAUNCH_ROWS);
                let args = Args::new()
                    .ptrs(&[
                        offset(planes.codes, start, CODE_ROW_BYTES)?,
                        offset(planes.scales, start, SCALE_BYTES)?,
                        offset(scratch, start, BF16_ROW_BYTES)?,
                        offset(kv.decode_status.pointer(), start, STATUS_BYTES)?,
                    ])
                    .u32(to_u32(rows)?);
                self.launch(decode, [to_u32(rows)?, 1, 1], [THREADS, 1, 1], args)?;
                KvFp8::count(&kv.decode_launches);
                start += rows;
            }
        }
        Ok(())
    }
}

fn scale_region(cache: &str) -> String {
    format!("{cache}_scale")
}

fn status_region(cache: &str) -> String {
    format!("{cache}_status")
}

fn offset(base: u64, row: usize, row_bytes: usize) -> Result<u64> {
    let bytes = row
        .checked_mul(row_bytes)
        .context("FP8 KV byte offset overflows usize")?;
    base.checked_add(u64::try_from(bytes)?)
        .context("FP8 KV address overflow")
}

fn describe(status: u32) -> &'static str {
    match status {
        STATUS_NONFINITE_BF16 => "nonfinite BF16 input",
        STATUS_SCALE_OUT_OF_RANGE => "row maximum needs a scale above FP16 range",
        _ => "unknown encode status bits",
    }
}

#[cfg(test)]
mod tests {
    use super::{describe, offset, scale_region, status_region};

    #[test]
    fn plane_names_extend_the_cache_region_name() {
        assert_eq!(
            scale_region("layers.03.attention.k"),
            "layers.03.attention.k_scale"
        );
        assert_eq!(
            status_region("layers.03.attention.v"),
            "layers.03.attention.v_status"
        );
    }

    #[test]
    fn offsets_scale_by_row_bytes_and_reject_overflow() {
        assert_eq!(offset(0x1000, 3, 512).unwrap(), 0x1000 + 1536);
        assert!(offset(u64::MAX - 1, 1, 4).is_err());
        assert!(offset(0, usize::MAX, 2).is_err());
    }

    #[test]
    fn encode_status_bits_are_described() {
        assert_eq!(describe(1), "nonfinite BF16 input");
        assert_eq!(describe(2), "row maximum needs a scale above FP16 range");
        assert_eq!(describe(3), "unknown encode status bits");
    }
}
