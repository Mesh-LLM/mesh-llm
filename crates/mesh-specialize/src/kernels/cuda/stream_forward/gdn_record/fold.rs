//! Batched GDN fold: one launch over every GDN layer.
//!
//! `MESH_SPECIALIZE_GDN_FOLD=per-layer` keeps the per-layer fold: per
//! GDN layer one pre-state copy, one replay launch and one or two history copies
//! (three to four driver calls, about 150-190 for 48 layers). `batched` (default;
//! w75: teacher 1.62 -> 0.76 ms/round, MTP4 +4-6%, identical tokens) replaces
//! them with one `gdn_fold_batched` (or `gdn_fold_batched_fma`) launch with
//! `grid = [value_heads, layers, 1]`. The kernel reads each layer's addresses from
//! a small device table, replays from the saved pre-state straight into the
//! persistent state, and rebuilds the history in-kernel. The table is built once
//! per session state, keyed like the verify graph on the state's base address and
//! extent, so a rejected round issues exactly one driver call.

use super::{
    super::{
        ActiveStream, ResidentState, StreamForward,
        ops::{Args, Enqueue, to_u32},
        program::VERIFY_ROWS,
        weights::Block,
    },
    Dims, GdnRecord, HISTORY_ROWS, Mode,
};
use crate::kernels::cuda::driver::{Buffer, Context, Function, Module};
use anyhow::{Result, anyhow, bail, ensure};
use std::{cell::Cell, sync::OnceLock};

const FOLD_ENV: &str = "MESH_SPECIALIZE_GDN_FOLD";
const BATCHED_KERNEL: &str = "gdn_fold_batched";
const BATCHED_FMA_KERNEL: &str = "gdn_fold_batched_fma";
/// `u64` words per table entry; mirrors `FOLD_TABLE_FIELDS` in `kernels/nvptx/gdn_replay.rs`.
const TABLE_FIELDS: usize = 8;
/// Largest row count the batched kernel replays; mirrors its `FOLD_MAX_ROWS`.
const MAX_ROWS: usize = 5;
/// CUDA's grid.y limit, which bounds the layer count.
const MAX_GRID_Y: usize = 65_535;

/// How a fold is enqueued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Strategy {
    /// Per layer: pre-state copy, replay launch, history copies.
    PerLayer,
    /// One table-driven launch over every GDN layer.
    Batched,
}

fn parse_strategy(value: Option<&str>) -> Result<Strategy> {
    match value {
        Some("per-layer") => Ok(Strategy::PerLayer),
        None | Some("batched") => Ok(Strategy::Batched),
        Some(other) => bail!("{FOLD_ENV} must be per-layer or batched (found {other:?})"),
    }
}

/// Process-fixed `MESH_SPECIALIZE_GDN_FOLD` switch.
pub(super) fn strategy_requested() -> Result<Strategy> {
    static VALUE: OnceLock<Result<Strategy, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| match std::env::var(FOLD_ENV) {
        Ok(value) => parse_strategy(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse_strategy(None).map_err(|e| e.to_string()),
        Err(error) => Err(error.to_string()),
    });
    parsed.clone().map_err(|error| anyhow!(error))
}

/// One GDN layer's fold addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    k: u64,
    decay: u64,
    delta: u64,
    pre_state: u64,
    recurrent: u64,
    pre_history: u64,
    qkv: u64,
    history: u64,
}

impl Entry {
    /// The entry in the kernel's word order.
    fn words(&self) -> [u64; TABLE_FIELDS] {
        [
            self.k,
            self.decay,
            self.delta,
            self.pre_state,
            self.recurrent,
            self.pre_history,
            self.qkv,
            self.history,
        ]
    }
}

/// Layer-major little-endian `[layers, TABLE_FIELDS]` `u64` table.
fn table_bytes(entries: &[Entry]) -> Vec<u8> {
    entries
        .iter()
        .flat_map(Entry::words)
        .flat_map(u64::to_le_bytes)
        .collect()
}

/// Launch shape of the batched fold: `grid = [value_heads, layers, 1]`, `block = [width, 1, 1]`.
fn geometry(dims: &Dims, layers: usize) -> Result<[[u32; 3]; 2]> {
    ensure!(
        (1..=MAX_GRID_Y).contains(&layers),
        "batched GDN fold layer count {layers} is outside 1..={MAX_GRID_Y}"
    );
    Ok([
        [to_u32(dims.value_heads)?, to_u32(layers)?, 1],
        [to_u32(dims.width)?, 1, 1],
    ])
}

/// The batched kernels and the per-session device table.
pub(super) struct Batched<'m, 'ctx> {
    separate: Function<'m, 'ctx>,
    fma: Function<'m, 'ctx>,
    table: Buffer<'ctx>,
    /// Session state `(base, extent)` the uploaded table was built for.
    key: Cell<Option<(u64, usize)>>,
}

impl<'m, 'ctx> Batched<'m, 'ctx> {
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        layers: usize,
    ) -> Result<Self> {
        let bytes = layers
            .checked_mul(TABLE_FIELDS * 8)
            .ok_or_else(|| anyhow!("batched GDN fold table overflows usize"))?;
        Ok(Self {
            separate: module.function(BATCHED_KERNEL)?,
            fma: module.function(BATCHED_FMA_KERNEL)?,
            table: Buffer::new(context, bytes)?,
            key: Cell::new(None),
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.table.len()
    }
}

impl<'m, 'w, 'ctx> StreamForward<'m, 'w, 'ctx> {
    /// Each GDN layer's fold addresses for `state`, in record ordinal order.
    fn fold_entries(
        &self,
        record: &GdnRecord<'m, 'ctx>,
        state: &ResidentState<'_>,
    ) -> Result<Vec<Entry>> {
        let d = &record.dims;
        let (history_bytes, recurrent_bytes) = (d.channels() * HISTORY_ROWS * 2, d.state_bytes());
        let mut entries = Vec::with_capacity(record.layers);
        for layer in &self.bound.layers {
            if let Block::Gdn(weights) = &layer.block {
                let a = record.addrs(entries.len())?;
                entries.push(Entry {
                    k: a.k,
                    decay: a.decay,
                    delta: a.delta,
                    pre_state: a.pre_state,
                    recurrent: state.pointer(&weights.recurrent, recurrent_bytes)?,
                    pre_history: a.pre_history,
                    qkv: a.qkv,
                    history: state.pointer(&weights.history, history_bytes)?,
                });
            }
        }
        ensure!(
            entries.len() == record.layers,
            "GDN fold layer count differs from the record"
        );
        Ok(entries)
    }

    /// Enqueue the batched fold of `rows` recorded rows into `state`: one launch,
    /// plus a table upload bracketed by stream synchronizes when the session state
    /// differs from the one the table was built for.
    pub(super) fn enqueue_fold_batched(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        record: &GdnRecord<'m, 'ctx>,
        batched: &Batched<'m, 'ctx>,
        state: &ResidentState<'_>,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            (1..=VERIFY_ROWS.min(MAX_ROWS)).contains(&rows),
            "batched GDN fold rows {rows} must be in 1..={}",
            VERIFY_ROWS.min(MAX_ROWS)
        );
        let key = state.extent();
        if batched.key.get() != Some(key) {
            let bytes = table_bytes(&self.fold_entries(record, state)?);
            ensure!(
                bytes.len() == batched.table.len(),
                "batched GDN fold table size differs from its allocation"
            );
            batched.key.set(None);
            // No earlier fold may still read the table, and the pageable source must
            // stay live until the copy completes; both synchronizes are once per session.
            active.synchronize()?;
            // SAFETY: The table allocation covers `bytes`, belongs to this context and
            // lives with the record; `bytes` outlives the synchronize below.
            unsafe { active.copy_from_host(batched.table.pointer(), &bytes)? };
            active.synchronize()?;
            batched.key.set(Some(key));
        }
        let function = match (record.mode.get(), &record.fused) {
            (Mode::Scratch, _) => &batched.separate,
            (Mode::Fused, Some(_)) => &batched.fma,
            (Mode::Fused, None) => bail!("fused GDN fold without fused kernels"),
        };
        let d = &record.dims;
        let [grid, block] = geometry(d, record.layers)?;
        let args = Args::new()
            .ptr(batched.table.pointer())
            .u32(to_u32(record.layers)?)
            .u32(to_u32(rows)?)
            .u32(to_u32(d.key_heads)?)
            .u32(to_u32(d.value_heads)?)
            .u32(to_u32(d.width)?);
        // SAFETY: The table holds this session's addresses (keyed on its state extent);
        // the record, table and state outlive the stream drain that the fold contract
        // requires, and every address is a live allocation of this context sized by
        // the record layout or the checked state region extents.
        let e = unsafe { Enqueue::new(active, &self.kernels) };
        e.launch(function, grid, block, args)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::{Dims, HISTORY_ROWS, Source, VERIFY_ROWS, history_copies},
        Entry, MAX_ROWS, Strategy, TABLE_FIELDS, geometry, parse_strategy, table_bytes,
    };

    /// The batched kernel's history mapping (`fold_batched` in
    /// `kernels/nvptx/gdn_replay.rs`): rebuilt row `destination` after `rows`
    /// accepted rows is row `rows + destination` of `[pre_history(3), qkv(rows)]`.
    fn history_source(rows: usize, destination: usize) -> (Source, usize) {
        let combined = rows + destination;
        if combined < HISTORY_ROWS {
            (Source::Pre, combined)
        } else {
            (Source::Qkv, combined - HISTORY_ROWS)
        }
    }

    fn qwen() -> Dims {
        Dims {
            key_heads: 16,
            value_heads: 48,
            width: 128,
        }
    }

    fn entry(base: u64) -> Entry {
        Entry {
            k: base,
            decay: base + 1,
            delta: base + 2,
            pre_state: base + 3,
            recurrent: base + 4,
            pre_history: base + 5,
            qkv: base + 6,
            history: base + 7,
        }
    }

    #[test]
    fn strategy_defaults_to_batched_and_rejects_other_values() {
        assert_eq!(parse_strategy(None).unwrap(), Strategy::Batched);
        assert_eq!(
            parse_strategy(Some("per-layer")).unwrap(),
            Strategy::PerLayer
        );
        assert_eq!(parse_strategy(Some("batched")).unwrap(), Strategy::Batched);
        assert!(parse_strategy(Some("graph")).is_err());
        assert!(parse_strategy(Some("")).is_err());
    }

    #[test]
    fn table_is_layer_major_little_endian_in_kernel_field_order() {
        let bytes = table_bytes(&[entry(0x1000), entry(0x2000)]);
        assert_eq!(bytes.len(), 2 * TABLE_FIELDS * 8);
        let words: Vec<u64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| u64::from_le_bytes(*chunk))
            .collect();
        let expected: Vec<u64> = (0..8)
            .map(|i| 0x1000 + i)
            .chain((0..8).map(|i| 0x2000 + i))
            .collect();
        assert_eq!(words, expected);
        // Word 4 is the persistent recurrent state, word 7 the persistent history.
        assert_eq!(words[TABLE_FIELDS + 4], entry(0x2000).recurrent);
        assert_eq!(words[TABLE_FIELDS + 7], entry(0x2000).history);
    }

    #[test]
    fn geometry_puts_heads_on_x_layers_on_y_and_columns_in_the_block() {
        assert_eq!(geometry(&qwen(), 48).unwrap(), [[48, 48, 1], [128, 1, 1]]);
        assert!(geometry(&qwen(), 0).is_err());
        assert!(geometry(&qwen(), 65_536).is_err());
    }

    #[test]
    fn kernel_history_mapping_matches_the_per_layer_copies() {
        for rows in 1..=VERIFY_ROWS {
            let mut expected = Vec::new();
            for copy in history_copies(rows) {
                for offset in 0..copy.rows {
                    expected.push((copy.dst_row + offset, copy.source, copy.src_row + offset));
                }
            }
            expected.sort_by_key(|(destination, _, _)| *destination);
            let mapped: Vec<_> = (0..HISTORY_ROWS)
                .map(|destination| {
                    let (source, row) = history_source(rows, destination);
                    (destination, source, row)
                })
                .collect();
            assert_eq!(mapped, expected, "rows {rows}");
            assert!(mapped.iter().all(|&(_, source, row)| match source {
                Source::Pre => row < HISTORY_ROWS,
                Source::Qkv => row < rows,
            }));
        }
    }

    #[test]
    fn kernel_row_bound_covers_every_verify_row_count() {
        assert_eq!(MAX_ROWS, VERIFY_ROWS);
    }
}
