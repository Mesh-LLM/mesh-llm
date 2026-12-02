//! Record and fold rollback for the speculative GDN state (NInfer scheme).
//!
//! A recorded verify forward leaves the ordinary multi-row arithmetic untouched
//! and, per GDN layer, side-saves what a later fold needs: the pre-verify
//! recurrent state and convolution history, the per-row key, decay and raw
//! projected QKV, and the per-row update deltas. The deltas come from
//! `gdn_recurrent_record` run over a scratch copy of the pre-verify state, so
//! the persistent state advances exactly as it does without recording.
//!
//! On a partial accept, `fold_gdn` rewrites the persistent recurrent state as
//! `gdn_replay_state(pre_state, k, decay, delta)` over only the accepted rows
//! and rebuilds the convolution history from the pre-verify history and the
//! recorded QKV rows. No target projection or attention row is re-run. K/V
//! needs only the cursor rewind.
//!
//! `MESH_SPECIALIZE_GDN_FUSED_RECORD=on` (default since 2026-10-11; `off` restores the scratch path) removes the scratch
//! recurrence when the verify forward runs `gdn_recurrent_ninfer`: the live
//! recurrence launches `gdn_recurrent_ninfer_record`, which stores the pre-verify
//! state and the per-row deltas as it goes, and the fold replays them with
//! `gdn_replay_state_fma` (the live kernel's FMA update form). Other schedules keep
//! the scratch record.
//!
//! `MESH_SPECIALIZE_GDN_FOLD=batched` (default `per-layer`) enqueues the fold as one
//! table-driven launch over every GDN layer; see `fold.rs`.

mod canonical;
mod fold;
pub(super) mod recovery_capture;
mod verify_v2;

pub(super) use verify_v2::SPLIT_STATE_ENV;

use super::{
    ActiveStream, ResidentState, StreamForward, complete,
    ops::{Args, Enqueue, to_u32},
    program::{GdnSlots, Shapes, VERIFY_ROWS},
    verify::VerifyExport,
    weights::Block,
};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Function, Module},
    resident_model::Session,
};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use std::{cell::Cell, sync::OnceLock};

const ALIGN: usize = 256;
const HISTORY_ROWS: usize = 3;
const RECORD_KERNEL: &str = "gdn_recurrent_record";
const REPLAY_KERNEL: &str = "gdn_replay_state";
const FUSED_RECORD_KERNEL: &str = "gdn_recurrent_ninfer_record";
const FUSED_REPLAY_KERNEL: &str = "gdn_replay_state_fma";
const FUSED_ENV: &str = "MESH_SPECIALIZE_GDN_FUSED_RECORD";

fn parse_fused(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{FUSED_ENV} must be on or off (found {other:?})"),
    }
}

/// Process-fixed `MESH_SPECIALIZE_GDN_FUSED_RECORD` switch.
fn fused_requested() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| match std::env::var(FUSED_ENV) {
        Ok(value) => parse_fused(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse_fused(None).map_err(|e| e.to_string()),
        Err(error) => Err(error.to_string()),
    });
    parsed.clone().map_err(|error| anyhow!(error))
}

/// How one recorded verify forward produced its per-row deltas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// `gdn_recurrent_record` over a scratch copy; fold with `gdn_replay_state`.
    Scratch,
    /// The live `gdn_recurrent_ninfer_record`; fold with `gdn_replay_state_fma`.
    Fused,
}

/// The fused kernels, resolved only when the switch is on.
struct Fused<'m, 'ctx> {
    record: Function<'m, 'ctx>,
    replay: Function<'m, 'ctx>,
}

/// GDN geometry the record kernels need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dims {
    pub(super) key_heads: usize,
    pub(super) value_heads: usize,
    pub(super) width: usize,
}

impl Dims {
    fn from_shapes(shapes: &Shapes) -> Result<Self> {
        let dims = Self {
            key_heads: shapes.gdn_key_heads,
            value_heads: shapes.gdn_value_heads,
            width: shapes.gdn_head_width,
        };
        ensure!(
            (1..=64).contains(&dims.key_heads)
                && (1..=256).contains(&dims.value_heads)
                && dims.value_heads.is_multiple_of(dims.key_heads)
                && dims.width.is_power_of_two()
                && dims.width <= 256,
            "GDN record geometry is outside the record kernel contract"
        );
        Ok(dims)
    }

    fn channels(&self) -> usize {
        (2 * self.key_heads + self.value_heads) * self.width
    }

    fn state_bytes(&self) -> usize {
        self.value_heads * self.width * self.width * 4
    }
}

/// Byte offsets of one layer's record and of the shared scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    pre_state: usize,
    pre_history: usize,
    k: usize,
    decay: usize,
    delta: usize,
    qkv: usize,
    stride: usize,
    scratch_state: usize,
    scratch_out: usize,
    scratch_raw: usize,
    total: usize,
}

fn align(value: usize) -> Result<usize> {
    value
        .checked_next_multiple_of(ALIGN)
        .context("GDN record extent overflows usize")
}

impl Layout {
    pub(super) fn new(dims: &Dims, layers: usize) -> Result<Self> {
        ensure!(layers > 0, "GDN record needs at least one GDN layer");
        let rows = VERIFY_ROWS;
        let (kh, vh, w) = (dims.key_heads, dims.value_heads, dims.width);
        let sizes = [
            dims.state_bytes(),
            dims.channels() * HISTORY_ROWS * 2,
            rows * kh * w * 4,
            rows * vh * 4,
            rows * vh * w * 4,
            rows * dims.channels() * 2,
        ];
        let mut offsets = [0_usize; 6];
        let mut cursor = 0_usize;
        for (offset, size) in offsets.iter_mut().zip(sizes) {
            *offset = cursor;
            cursor = align(cursor.checked_add(size).context("GDN record overflow")?)?;
        }
        let stride = cursor;
        let scratch_state = stride
            .checked_mul(layers)
            .context("GDN record extent overflows usize")?;
        let scratch_out = align(scratch_state + dims.state_bytes())?;
        let scratch_raw = align(scratch_out + rows * vh * w * 2)?;
        let total = align(scratch_raw + rows * vh * w * 4)?;
        let [pre_state, pre_history, k, decay, delta, qkv] = offsets;
        Ok(Self {
            pre_state,
            pre_history,
            k,
            decay,
            delta,
            qkv,
            stride,
            scratch_state,
            scratch_out,
            scratch_raw,
            total,
        })
    }

    pub(super) fn total(&self) -> usize {
        self.total
    }
}

/// Device addresses of one layer's record.
#[derive(Clone, Copy, Debug)]
struct LayerAddrs {
    pre_state: u64,
    pre_history: u64,
    k: u64,
    decay: u64,
    delta: u64,
    qkv: u64,
}

/// Where a rebuilt history row range is read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    /// The pre-verify history.
    Pre,
    /// The recorded raw projected QKV rows.
    Qkv,
}

/// One row-range copy into the rebuilt `[3, channels]` history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HistoryCopy {
    pub(super) source: Source,
    pub(super) src_row: usize,
    pub(super) dst_row: usize,
    pub(super) rows: usize,
}

/// History after `rows` accepted rows: the last three of `[old(3), qkv(rows)]`.
pub(super) fn history_copies(rows: usize) -> Vec<HistoryCopy> {
    let kept = HISTORY_ROWS.saturating_sub(rows);
    let taken = rows.min(HISTORY_ROWS);
    let mut copies = Vec::with_capacity(2);
    if kept > 0 {
        copies.push(HistoryCopy {
            source: Source::Pre,
            src_row: rows,
            dst_row: 0,
            rows: kept,
        });
    }
    copies.push(HistoryCopy {
        source: Source::Qkv,
        src_row: rows - taken,
        dst_row: kept,
        rows: taken,
    });
    copies
}

/// Whether a fold waits for its kernels before returning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Completion {
    Synchronize,
    Enqueue,
}

pub(super) use crate::kernels::stream_verify_check::recovery_fold_precondition::{
    Recorded, plan_fold,
};

pub(super) struct GdnRecord<'m, 'ctx> {
    capture: std::cell::RefCell<Option<recovery_capture::Capture<'ctx>>>,
    buffer: Buffer<'ctx>,
    record: Function<'m, 'ctx>,
    replay: Function<'m, 'ctx>,
    fused: Option<Fused<'m, 'ctx>>,
    /// The batched fold, resolved only under `MESH_SPECIALIZE_GDN_FOLD=batched`.
    batched: Option<fold::Batched<'m, 'ctx>>,
    /// The v2 verify launches, resolved only under `MESH_SPECIALIZE_GDN_VERIFY_V2=on`.
    v2: Option<verify_v2::V2<'m, 'ctx>>,
    /// Mode of the last recorded layer; every layer of one forward shares it.
    mode: Cell<Mode>,
    dims: Dims,
    layout: Layout,
    layers: usize,
}

impl<'m, 'ctx> GdnRecord<'m, 'ctx> {
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        shapes: &Shapes,
        layers: usize,
    ) -> Result<Self> {
        let dims = Dims::from_shapes(shapes)?;
        let layout = Layout::new(&dims, layers)?;
        let fused = if fused_requested()? {
            Some(Fused {
                record: module.function(FUSED_RECORD_KERNEL)?,
                replay: module.function(FUSED_REPLAY_KERNEL)?,
            })
        } else {
            None
        };
        let v2 = verify_v2::V2::resolve(module)?;
        let batched = match fold::strategy_requested()? {
            fold::Strategy::PerLayer => None,
            fold::Strategy::Batched => Some(fold::Batched::new(
                context,
                module,
                layers,
                v2.as_ref().is_some_and(verify_v2::V2::has_split_record),
            )?),
        };
        Ok(Self {
            capture: std::cell::RefCell::new(None),
            buffer: Buffer::new(context, layout.total())?,
            record: module.function(RECORD_KERNEL)?,
            replay: module.function(REPLAY_KERNEL)?,
            fused,
            batched,
            v2,
            mode: Cell::new(Mode::Scratch),
            dims,
            layout,
            layers,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.buffer.len() + self.batched.as_ref().map_or(0, fold::Batched::bytes)
    }

    fn at(&self, offset: usize) -> Result<u64> {
        self.buffer
            .pointer()
            .checked_add(u64::try_from(offset)?)
            .context("GDN record address overflow")
    }

    fn addrs(&self, ordinal: usize) -> Result<LayerAddrs> {
        ensure!(ordinal < self.layers, "GDN record layer out of range");
        let base = ordinal * self.layout.stride;
        let l = &self.layout;
        Ok(LayerAddrs {
            pre_state: self.at(base + l.pre_state)?,
            pre_history: self.at(base + l.pre_history)?,
            k: self.at(base + l.k)?,
            decay: self.at(base + l.decay)?,
            delta: self.at(base + l.delta)?,
            qkv: self.at(base + l.qkv)?,
        })
    }

    /// The mode a verify forward of this layer uses: fused only when the switch is
    /// on and the live recurrence is `gdn_recurrent_ninfer` (`live_ninfer`).
    pub(super) fn mode(&self, live_ninfer: bool) -> Mode {
        if self.fused.is_some() && live_ninfer {
            Mode::Fused
        } else {
            Mode::Scratch
        }
    }

    /// Save the pre-verify history of one layer, and its recurrent state unless the
    /// fused recurrence stores that itself.
    pub(super) fn save_pre(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        ordinal: usize,
        [history, recurrent]: [u64; 2],
        mode: Mode,
    ) -> Result<()> {
        if let Some(capture) = self.capture.borrow().as_ref() {
            capture.pre(e, (ordinal, [history, recurrent], mode))?;
        }
        let a = self.addrs(ordinal)?;
        e.copy(
            a.pre_history,
            history,
            self.dims.channels() * HISTORY_ROWS * 2,
        )?;
        match mode {
            Mode::Scratch => e.copy(a.pre_state, recurrent, self.dims.state_bytes()),
            Mode::Fused => Ok(()),
        }
    }

    pub(super) fn recovery_projected(
        enqueue: &Enqueue<'_, '_, '_, '_>,
        observed: (u64, usize, bool),
    ) -> Result<()> {
        let Some((record, ordinal)) = enqueue.record else {
            return Ok(());
        };
        let capture = record.capture.borrow();
        let Some(capture) = capture.as_ref() else {
            return Ok(());
        };
        let (address, rows, fused_conv) = observed;
        capture.projected(enqueue, (ordinal, address, rows, fused_conv))
    }

    /// Launch the live `gdn_recurrent_ninfer_record` for one layer. `recurrence` is the
    /// complete `gdn_recurrent_ninfer` argument list; grid and block are its own.
    pub(super) fn launch_fused(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        ordinal: usize,
        recurrence: Args,
        shape: [[u32; 3]; 2],
    ) -> Result<()> {
        let fused = self
            .fused
            .as_ref()
            .context("fused GDN record kernels were not resolved")?;
        let a = self.addrs(ordinal)?;
        let [grid, block] = shape;
        let args = recurrence.ptrs(&[a.pre_state, a.delta]);
        if let Some(capture) = self.capture.borrow().as_ref() {
            capture.poison_readout(e, shape)?;
        }
        e.launch(&fused.record, grid, block, args)?;
        if let Some(capture) = self.capture.borrow().as_ref() {
            capture.readout(e, ordinal)?;
        }
        Ok(())
    }

    /// Record one layer's per-row key, decay, raw QKV and update deltas.
    ///
    /// Runs after the gates and before the recurrence. In `Scratch` mode the
    /// recording kernel works on a scratch copy of the saved state, so the layer's
    /// own outputs and the persistent state are produced by the unchanged schedule.
    /// In `Fused` mode only the inputs are copied; the live recurrence
    /// (`launch_fused`) writes the pre-state and deltas.
    pub(super) fn record_layer(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        (ordinal, mode): (usize, Mode),
        g: &GdnSlots,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "GDN record rows must be in 1..={VERIFY_ROWS}"
        );
        self.mode.set(mode);
        if let Some(capture) = self.capture.borrow().as_ref() {
            capture.inputs(e, (ordinal, g, rows))?;
        }
        let a = self.addrs(ordinal)?;
        let d = &self.dims;
        if mode == Mode::Fused {
            e.copy(a.k, g.k, rows * d.key_heads * d.width * 4)?;
            e.copy(a.decay, g.gates[2], rows * d.value_heads * 4)?;
            return e.copy(a.qkv, g.qkv.values, rows * d.channels() * 2);
        }
        let (scratch_state, scratch_out, scratch_raw) = (
            self.at(self.layout.scratch_state)?,
            self.at(self.layout.scratch_out)?,
            self.at(self.layout.scratch_raw)?,
        );
        e.copy(a.k, g.k, rows * d.key_heads * d.width * 4)?;
        e.copy(a.decay, g.gates[2], rows * d.value_heads * 4)?;
        e.copy(a.qkv, g.qkv.values, rows * d.channels() * 2)?;
        e.copy(scratch_state, a.pre_state, d.state_bytes())?;
        let args = Args::new()
            .ptrs(&[g.q, g.k, g.conv[1], g.gates[0], g.gates[2]])
            .ptrs(&[scratch_state, scratch_out, scratch_raw])
            .u32(to_u32(rows)?)
            .u32(to_u32(d.key_heads)?)
            .u32(to_u32(d.value_heads)?)
            .u32(to_u32(d.width)?)
            .ptr(a.delta);
        e.launch(
            &self.record,
            [to_u32(d.value_heads)?, 1, 1],
            [to_u32(d.width)?, 1, 1],
            args,
        )
    }

    /// Fold the first `rows` recorded rows into one layer's persistent state.
    fn fold_layer(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        ordinal: usize,
        ([history, recurrent], snapshot): ([u64; 2], Option<u64>),
        rows: usize,
    ) -> Result<()> {
        let a = self.addrs(ordinal)?;
        let d = &self.dims;
        e.copy(recurrent, snapshot.unwrap_or(a.pre_state), d.state_bytes())?;
        let args = Args::new()
            .ptrs(&[a.k, a.decay, a.delta, recurrent])
            .u32(to_u32(rows)?)
            .u32(to_u32(d.key_heads)?)
            .u32(to_u32(d.value_heads)?)
            .u32(to_u32(d.width)?);
        let replay = match (self.mode.get(), &self.fused) {
            (Mode::Scratch, _) => &self.replay,
            (Mode::Fused, Some(fused)) => &fused.replay,
            (Mode::Fused, None) => bail!("fused GDN fold without fused kernels"),
        };
        e.launch(
            replay,
            [to_u32(d.value_heads)?, 1, 1],
            [to_u32(d.width)?, 1, 1],
            args,
        )?;
        let row_bytes = d.channels() * 2;
        for copy in history_copies(rows) {
            let source = match copy.source {
                Source::Pre => a.pre_history,
                Source::Qkv => a.qkv,
            };
            let source = source + u64::try_from(copy.src_row * row_bytes)?;
            let destination = history + u64::try_from(copy.dst_row * row_bytes)?;
            e.copy(destination, source, copy.rows * row_bytes)?;
        }
        Ok(())
    }
}

impl<'m, 'w, 'ctx> StreamForward<'m, 'w, 'ctx> {
    /// Allocate the GDN record and the per-prefix verify export. Verify forwards
    /// through `forward_verify_recorded` and `fold_gdn` need them; every other
    /// forward is unaffected. Verify graphs that captured an older record are
    /// destroyed first (the stream is drained, so none is in flight).
    pub(super) fn enable_gdn_record(&mut self) -> Result<()> {
        let layers = self
            .bound
            .layers
            .iter()
            .filter(|layer| matches!(layer.block, Block::Gdn(_)))
            .count();
        self.stream.synchronize()?;
        if let Some(graph) = self.verify_graph.as_mut() {
            graph.get_mut().invalidate();
        }
        self.verify_exported.set(0);
        self.record = Some(GdnRecord::new(
            self.context,
            self.module,
            &self.shapes,
            layers,
        )?);
        self.verify_export = Some(VerifyExport::new(self.context, self.shapes.hidden)?);
        Ok(())
    }

    pub(super) fn gdn_record_bytes(&self) -> usize {
        self.record.as_ref().map_or(0, GdnRecord::bytes)
    }

    /// Fold the first `accepted` rows of the last recorded verify forward into
    /// `session`'s GDN state and rewind its cursor to `base + accepted`. K/V rows
    /// past the cursor are never read. Returns the new committed position.
    pub(super) fn fold_gdn(&self, session: &mut Session<'_>, accepted: usize) -> Result<usize> {
        self.fold_gdn_with(session, accepted, Completion::Synchronize)
    }

    /// `fold_gdn` without the trailing stream synchronize. The fold kernels are
    /// stream-ordered before the next forward of this `StreamForward`, which is
    /// the only reader of the folded state; a failure surfaces at the next
    /// synchronize. Enqueue failures still synchronize and return the error.
    ///
    /// # Safety
    /// Until this stream is drained (`drain`, or the next forward, which ends in a
    /// stream synchronize), `session.state` must stay allocated and no other stream
    /// or synchronous driver copy may read or write it.
    pub(super) unsafe fn fold_gdn_enqueued(
        &self,
        session: &mut Session<'_>,
        accepted: usize,
    ) -> Result<usize> {
        self.fold_gdn_with(session, accepted, Completion::Enqueue)
    }

    /// Wait for every operation enqueued on this forward's stream.
    pub(super) fn drain(&self) -> Result<()> {
        self.stream.synchronize()
    }

    fn fold_gdn_with(
        &self,
        session: &mut Session<'_>,
        accepted: usize,
        completion: Completion,
    ) -> Result<usize> {
        let record = self
            .record
            .as_ref()
            .context("GDN fold requires enable_gdn_record")?;
        ensure!(
            session.state.belongs_to(self.context),
            "GDN fold session belongs to another context"
        );
        let target = plan_fold(
            self.recorded.get(),
            accepted,
            session.cursor.past(),
            session.state.extent().0,
        )?;
        let active = self.stream.enter()?;
        let enqueued = self.enqueue_fold(&active, record, &session.state, accepted);
        let synchronized = match (completion, &enqueued) {
            (Completion::Enqueue, Ok(())) => Ok(()),
            (Completion::Synchronize, _) | (Completion::Enqueue, Err(_)) => active.synchronize(),
        };
        drop(active);
        complete(enqueued, synchronized)?;
        session.cursor.rewind(target)?;
        self.recorded.set(None);
        Ok(target)
    }

    fn enqueue_fold(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        record: &GdnRecord<'m, 'ctx>,
        state: &ResidentState<'_>,
        rows: usize,
    ) -> Result<()> {
        if let Some(batched) = record.batched.as_ref() {
            return self.enqueue_fold_batched(active, record, batched, state, rows);
        }
        // SAFETY: Record, state and weights outlive the stream synchronize in `fold_gdn`;
        // every address is a live allocation of this context sized by the record layout
        // or by the checked state region extents.
        let e = unsafe { Enqueue::new(active, &self.kernels) };
        let d = &record.dims;
        let (history_bytes, recurrent_bytes) = (d.channels() * HISTORY_ROWS * 2, d.state_bytes());
        let mut ordinal = 0;
        for layer in &self.bound.layers {
            if let Block::Gdn(weights) = &layer.block {
                let history = state.pointer(&weights.history, history_bytes)?;
                let recurrent = state.pointer(&weights.recurrent, recurrent_bytes)?;
                let snapshot = state
                    .gdn_split_snapshot()
                    .then(|| state.other_gdn_state(&weights.recurrent))
                    .transpose()?;
                record.fold_layer(&e, ordinal, ([history, recurrent], snapshot), rows)?;
                ordinal += 1;
            }
        }
        ensure!(
            ordinal == record.layers,
            "GDN fold layer count differs from the record"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Dims, HistoryCopy, Layout, Recorded, Source, history_copies, parse_fused, plan_fold,
    };

    #[test]
    fn fused_record_defaults_on_and_rejects_other_values() {
        assert!(parse_fused(None).unwrap());
        assert!(!parse_fused(Some("off")).unwrap());
        assert!(parse_fused(Some("on")).unwrap());
        assert!(parse_fused(Some("1")).is_err());
    }

    fn qwen() -> Dims {
        Dims {
            key_heads: 16,
            value_heads: 48,
            width: 128,
        }
    }

    fn recorded() -> Recorded {
        Recorded {
            rows: 5,
            base_past: 100,
            state: 7,
        }
    }

    #[test]
    fn history_after_one_row_keeps_two_old_rows_and_the_first_qkv_row() {
        assert_eq!(
            history_copies(1),
            [
                HistoryCopy {
                    source: Source::Pre,
                    src_row: 1,
                    dst_row: 0,
                    rows: 2
                },
                HistoryCopy {
                    source: Source::Qkv,
                    src_row: 0,
                    dst_row: 2,
                    rows: 1
                },
            ]
        );
    }

    #[test]
    fn history_after_two_rows_keeps_the_last_old_row() {
        let copies = history_copies(2);
        assert_eq!(copies.len(), 2);
        assert_eq!((copies[0].src_row, copies[0].rows), (2, 1));
        assert_eq!(
            (copies[1].src_row, copies[1].dst_row, copies[1].rows),
            (0, 1, 2)
        );
    }

    #[test]
    fn history_from_three_rows_up_reads_only_the_last_three_qkv_rows() {
        for (rows, first) in [(3, 0), (4, 1), (5, 2)] {
            assert_eq!(
                history_copies(rows),
                [HistoryCopy {
                    source: Source::Qkv,
                    src_row: first,
                    dst_row: 0,
                    rows: 3
                }]
            );
        }
    }

    #[test]
    fn fold_returns_the_base_plus_accepted_position() {
        assert_eq!(plan_fold(Some(recorded()), 2, 105, 7).unwrap(), 102);
        assert_eq!(plan_fold(Some(recorded()), 5, 105, 7).unwrap(), 105);
    }

    #[test]
    fn fold_rejects_missing_record_wrong_session_bad_rows_and_moved_cursor() {
        assert!(plan_fold(None, 1, 105, 7).is_err());
        assert!(plan_fold(Some(recorded()), 1, 105, 8).is_err());
        assert!(plan_fold(Some(recorded()), 0, 105, 7).is_err());
        assert!(plan_fold(Some(recorded()), 6, 105, 7).is_err());
        assert!(plan_fold(Some(recorded()), 2, 104, 7).is_err());
    }

    #[test]
    fn layout_places_aligned_disjoint_regions_then_shared_scratch() {
        let layout = Layout::new(&qwen(), 48).unwrap();
        let offsets = [
            layout.pre_state,
            layout.pre_history,
            layout.k,
            layout.decay,
            layout.delta,
            layout.qkv,
            layout.stride,
        ];
        assert!(offsets.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(offsets.iter().all(|offset| offset % 256 == 0));
        assert_eq!(layout.pre_history, 48 * 128 * 128 * 4);
        assert_eq!(layout.scratch_state, layout.stride * 48);
        assert!(layout.scratch_state < layout.scratch_out);
        assert!(layout.scratch_out < layout.scratch_raw);
        assert!(layout.scratch_raw < layout.total());
    }

    #[test]
    fn layout_rejects_zero_layers() {
        assert!(Layout::new(&qwen(), 0).is_err());
    }
}
