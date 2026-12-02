//! Capture, in-place update and replay of the multi-row verify graphs.
//!
//! Owned by `StreamForward` and dropped before its stream, arena, RoPE table,
//! split workspace, GDN record and verify export buffers. Every forward
//! synchronizes the stream before returning, and capture drains it first, so no
//! replay is in flight when an executable is updated, replaced or destroyed. A
//! launch happens only when the key's bound state address, extent and capacity
//! equal the current session's.

use super::{
    Head, StreamForward,
    decode_graph::{self, Action, Binding, Counters},
    decode_graph_exec::install_executable,
    graph_position::Position,
    layers::Step,
    verify_device::DeviceRows,
    verify_graph::{self, INGRESS_BYTES, KEYS, Key, PAST_OFFSET, ROW_COUNTS},
};
use crate::kernels::cuda::{
    driver::{
        Buffer, Context, Module,
        graph::{ActiveStream, GraphExec, Stream},
    },
    resident_state::ResidentState,
};
use anyhow::{Context as _, Result, anyhow};
use serde_json::{Value, json};
use std::cell::RefCell;

pub(super) struct VerifyGraph<'m, 'ctx> {
    slots: Slots<'ctx>,
    position: Position<'m, 'ctx>,
    ingress: Buffer<'ctx>,
    counters: Counters,
    launches_by_rows: [usize; ROW_COUNTS],
}

#[derive(Default)]
struct Slot<'ctx> {
    executable: Option<GraphExec<'ctx>>,
    binding: Option<Binding>,
}

#[derive(Default)]
struct Slots<'ctx> {
    canonical: [Slot<'ctx>; KEYS],
    alternate: Option<Box<[Slot<'ctx>; KEYS]>>,
}

impl<'ctx> Slots<'ctx> {
    fn get(&mut self, key: Key) -> &mut Slot<'ctx> {
        let bank: &mut [Slot<'ctx>; KEYS] = if key.alternate() {
            self.alternate.get_or_insert_with(Box::default)
        } else {
            &mut self.canonical
        };
        &mut bank[key.index()]
    }
}

impl<'m, 'ctx> VerifyGraph<'m, 'ctx> {
    /// Allocate the ingress buffer and resolve the device-position handles.
    pub(super) fn new(context: &'ctx Context, module: &'m Module<'ctx>) -> Result<Self> {
        let ingress = Buffer::new(context, INGRESS_BYTES)?;
        let past = ingress
            .pointer()
            .checked_add(PAST_OFFSET)
            .context("verify graph position address overflow")?;
        Ok(Self {
            slots: Slots::default(),
            position: Position::new(module, past)?,
            ingress,
            counters: Counters::default(),
            launches_by_rows: [0; ROW_COUNTS],
        })
    }

    /// Destroy every executable before a captured resource (GDN record or verify
    /// export) is replaced. The caller drained the stream, so none is in flight.
    pub(super) fn invalidate(&mut self) {
        self.slots = Slots::default();
    }

    pub(super) fn reader_count(&self) -> usize {
        self.slots
            .canonical
            .iter()
            .chain(self.slots.alternate.iter().flat_map(|slots| slots.iter()))
            .filter(|slot| slot.executable.is_some())
            .count()
    }

    fn launch(
        &mut self,
        active: &ActiveStream<'_, 'ctx>,
        stream: &Stream<'ctx>,
        key: Key,
        ingress: &[u8; INGRESS_BYTES],
        device: impl FnOnce(u64) -> Result<()>,
    ) -> Result<()> {
        let destination = self.ingress.pointer();
        let executable = self
            .slots
            .get(key)
            .executable
            .as_ref()
            .context("verify graph executable missing")?;
        // SAFETY: `ingress` lives in the caller's frame through the stream synchronize;
        // the destination is this graph's own buffer, used by no other stream. The
        // executable's captured resources are retained as described in `install_executable`.
        unsafe { active.copy_from_host(destination, ingress)? };
        // Device-produced rows overwrite their ingress words, stream-ordered after the
        // upload and before the captured ingress copy.
        device(destination)?;
        // SAFETY: As above.
        unsafe { executable.launch(stream) }
    }

    fn record(&mut self, key: Key, action: Action) {
        self.counters.record(action);
        self.launches_by_rows[key.row_index()] += 1;
    }
}

/// `verify_graph` report field: mode plus per-key captures/replays/updates when on.
pub(super) fn report(graph: Option<&RefCell<VerifyGraph<'_, '_>>>) -> Value {
    match graph.map(RefCell::try_borrow) {
        None => json!({"mode": decode_graph::Mode::Off.name()}),
        Some(Ok(graph)) => verify_graph::report(
            &graph.counters,
            &graph.launches_by_rows,
            graph.slots.alternate.is_some(),
        ),
        Some(Err(_)) => {
            json!({"mode": decode_graph::Mode::On.name(), "error": "verify graph in use"})
        }
    }
}

impl<'m, 'ctx> StreamForward<'m, '_, 'ctx> {
    /// One verify forward through its row-count graph, ending in one stream
    /// synchronize. `step` was validated by `execute`; only `rows`, `past` and
    /// `capacity` are read here.
    pub(super) fn forward_verify_graph(
        &self,
        cell: &RefCell<VerifyGraph<'m, 'ctx>>,
        tokens: &[u32],
        state: &ResidentState<'_>,
        step: &Step,
        device: Option<&DeviceRows<'_, 'ctx>>,
    ) -> Result<()> {
        let mut graph = cell
            .try_borrow_mut()
            .map_err(|_| anyhow!("verify graph is already in use"))?;
        let gdn = state.gdn_binding();
        let key = Key::new(step.rows, self.recording.get() && self.record.is_some())?
            .with_alternate(gdn.is_some_and(|(_, alternate)| alternate));
        let (address, bytes) = state.extent();
        let binding = Binding {
            state: address,
            state_bytes: bytes,
            capacity: step.capacity,
            gdn,
        };
        let action = decode_graph::action(graph.slots.get(key).binding, binding);
        if action != Action::Replay {
            self.capture_verify_graph(&mut graph, key, state, (binding, step.past))?;
        }
        let ingress = verify_graph::ingress_bytes(tokens, step.past)?;
        let active = self.stream.enter()?;
        let launched = graph
            .launch(&active, &self.stream, key, &ingress, |destination| {
                device.map_or(Ok(()), |device| {
                    self.enqueue_device_rows(&active, destination, step.rows, device)
                })
            })
            .and_then(|()| device.map_or(Ok(()), DeviceRows::resolve));
        let synchronized = active.synchronize();
        drop(active);
        super::complete(launched, synchronized)?;
        graph.record(key, action);
        Ok(())
    }

    /// Capture with base RoPE tables. Host dispatch uses a representative positive
    /// past for FP8 v2; every position-dependent node reads the actual ingress past.
    /// The enqueued sequence is `enqueue`'s with the token upload replaced by a
    /// device copy from the ingress buffer.
    fn capture_verify_graph(
        &self,
        graph: &mut VerifyGraph<'m, 'ctx>,
        key: Key,
        state: &ResidentState<'_>,
        (binding, actual_past): (Binding, usize),
    ) -> Result<()> {
        self.stream.synchronize()?;
        graph.slots.get(key).binding = None;
        let step = Step {
            rows: key.rows(),
            past: self
                .kv_direct
                .as_ref()
                .map_or(0, |direct| direct.capture_past(key.rows(), actual_past)),
            capacity: binding.capacity,
            cos: self.rope.cos(0)?,
            sin: self.rope.sin(0)?,
        };
        let capture = self.stream.begin_capture()?;
        {
            let active = self.stream.enter()?;
            // SAFETY: Source is the token prefix of the owned ingress buffer, destination
            // the arena token slot planned for max_rows >= rows; disjoint ranges retained
            // past every replay.
            unsafe {
                active.copy_device(self.slots.tokens, graph.ingress.pointer(), step.rows * 4)?
            };
            self.enqueue_body(&active, state, &step, Some(&graph.position), false, true)?;
            self.enqueue_head(&active, step.rows, Head::EveryRow)?;
            self.enqueue_verify_export(&active, Head::EveryRow, step.rows)?;
        }
        // SAFETY: Graph nodes reference only StreamForward-owned buffers and module
        // handles (arena, RoPE, split workspace, GDN record, verify export), this graph's
        // ingress buffer, weights borrowed for 'w, and the session state matched by the
        // key's binding before every launch. Nothing is allocated, uploaded or
        // synchronized between begin and end capture.
        let captured = unsafe { capture.finish()? };
        let slot = graph.slots.get(key);
        install_executable(&mut slot.executable, captured, &mut graph.counters)?;
        slot.binding = Some(binding);
        Ok(())
    }
}
