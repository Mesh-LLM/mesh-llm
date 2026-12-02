//! Capture, in-place update and replay of the opt-in M=1 decode graph.
//!
//! Owned by `StreamForward` and dropped before its stream, arena, RoPE table and
//! split workspace. Every forward synchronizes the stream before returning, so no
//! replay is in flight when the executable is updated, replaced or destroyed.
//! A launch happens only when the bound state address, extent and capacity equal
//! the current session's, so captured state pointers always refer to the session
//! the caller borrows through completion.

use super::{
    StreamForward,
    decode_graph::{self, Action, Binding, Counters, INGRESS_BYTES, Mode, PAST_OFFSET},
    graph_position::Position,
    layers::Step,
};
use crate::kernels::cuda::{
    driver::{
        Buffer, Context, Module,
        graph::{ActiveStream, Graph, GraphExec, Stream, update::Update},
    },
    resident_state::ResidentState,
};
use anyhow::{Context as _, Result, anyhow};
use serde_json::{Value, json};
use std::cell::RefCell;

pub(super) struct DecodeGraph<'m, 'ctx> {
    executable: Option<GraphExec<'ctx>>,
    binding: Option<Binding>,
    position: Position<'m, 'ctx>,
    ingress: Buffer<'ctx>,
    counters: Counters,
}

impl<'m, 'ctx> DecodeGraph<'m, 'ctx> {
    pub(super) fn invalidate(&mut self) {
        self.binding = None;
        self.executable = None;
    }

    pub(super) fn reader_count(&self) -> usize {
        usize::from(self.executable.is_some())
    }

    /// Allocate the ingress buffer and resolve the device-position handles.
    pub(super) fn new(context: &'ctx Context, module: &'m Module<'ctx>) -> Result<Self> {
        let ingress = Buffer::new(context, INGRESS_BYTES)?;
        let past = ingress
            .pointer()
            .checked_add(PAST_OFFSET)
            .context("decode graph position address overflow")?;
        Ok(Self {
            executable: None,
            binding: None,
            position: Position::new(module, past)?,
            ingress,
            counters: Counters::default(),
        })
    }

    fn install(&mut self, captured: Graph<'ctx>, binding: Binding) -> Result<()> {
        install_executable(&mut self.executable, captured, &mut self.counters)?;
        self.binding = Some(binding);
        Ok(())
    }

    fn launch(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        stream: &Stream<'ctx>,
        ingress: &[u8; INGRESS_BYTES],
    ) -> Result<()> {
        let executable = self
            .executable
            .as_ref()
            .context("decode graph executable missing")?;
        // SAFETY: `ingress` lives in the caller's frame through the stream synchronize;
        // the destination is this graph's own 8-byte buffer, used by no other stream.
        // The executable's captured resources are retained as described in `install`.
        unsafe {
            active.copy_from_host(self.ingress.pointer(), ingress)?;
            executable.launch(stream)
        }
    }
}

/// Instantiate the first capture into `slot`; later captures update the executable
/// in place and fall back to a fresh instantiation when CUDA rejects the topology.
/// The captured graph is not needed afterwards: executables own their node copies.
/// The caller drained the stream, so no launch of `slot` is in flight, and the
/// owning `StreamForward` (plus the session matched by the caller's binding before
/// every launch) retains every captured resource.
pub(super) fn install_executable<'ctx>(
    slot: &mut Option<GraphExec<'ctx>>,
    captured: Graph<'ctx>,
    counters: &mut Counters,
) -> Result<()> {
    let update = match slot.as_ref() {
        // SAFETY: The caller drained the stream, so no launch of this executable is
        // in flight; StreamForward and the bound session retain every captured resource.
        Some(executable) => Some(unsafe { executable.update(&captured)? }),
        None => None,
    };
    match update {
        Some(Update::Applied) => counters.updates += 1,
        Some(Update::Rejected { result }) => {
            tracing::debug!(result, "graph update rejected; re-instantiating");
            counters.update_fallbacks += 1;
            drop(slot.take());
            // SAFETY: As above; the old executable is destroyed with no work in flight.
            *slot = Some(unsafe { captured.instantiate()? });
            counters.instantiations += 1;
        }
        None => {
            // SAFETY: StreamForward owns every captured arena/workspace/RoPE/module
            // dependency beyond this executable; state is checked by a binding per launch.
            *slot = Some(unsafe { captured.instantiate()? });
            counters.instantiations += 1;
        }
    }
    Ok(())
}

/// `decode_graph` report field: mode plus captures/replays/updates when on.
pub(super) fn report(graph: Option<&RefCell<DecodeGraph<'_, '_>>>) -> Value {
    match graph.map(RefCell::try_borrow) {
        None => json!({"mode": Mode::Off.name()}),
        Some(Ok(graph)) => graph.counters.report(Mode::On),
        Some(Err(_)) => json!({"mode": Mode::On.name(), "error": "decode graph in use"}),
    }
}

impl<'m, 'ctx> StreamForward<'m, '_, 'ctx> {
    /// One M=1 forward through the decode graph, ending in one stream synchronize.
    /// `step` was validated by `forward`; only `past` and `capacity` are read here.
    pub(super) fn forward_graph(
        &self,
        cell: &RefCell<DecodeGraph<'m, 'ctx>>,
        token: u32,
        state: &ResidentState<'_>,
        step: &Step,
    ) -> Result<()> {
        let mut graph = cell
            .try_borrow_mut()
            .map_err(|_| anyhow!("decode graph is already in use"))?;
        let (address, bytes) = state.extent();
        let binding = Binding {
            state: address,
            state_bytes: bytes,
            capacity: step.capacity,
            gdn: state.gdn_binding(),
        };
        let action = decode_graph::action(graph.binding, binding);
        if action != Action::Replay {
            self.capture_graph(&mut graph, state, binding)?;
        }
        let ingress = decode_graph::ingress_bytes(token, step.past)?;
        let active = self.stream.enter()?;
        let launched = graph.launch(&active, &self.stream, &ingress);
        let synchronized = active.synchronize();
        drop(active);
        super::complete(launched, synchronized)?;
        graph.counters.record(action);
        Ok(())
    }

    /// Capture at past 0 with base RoPE tables: every position-dependent launch
    /// reads `past` from the ingress buffer, so the nodes hold no per-token value.
    fn capture_graph(
        &self,
        graph: &mut DecodeGraph<'m, 'ctx>,
        state: &ResidentState<'_>,
        binding: Binding,
    ) -> Result<()> {
        self.stream.synchronize()?;
        graph.binding = None;
        let step = Step {
            rows: 1,
            past: 0,
            capacity: binding.capacity,
            cos: self.rope.cos(0)?,
            sin: self.rope.sin(0)?,
        };
        let capture = self.stream.begin_capture()?;
        {
            let active = self.stream.enter()?;
            // SAFETY: Source is the first word of the owned ingress buffer, destination the
            // M=1 token slot of the owned arena; 4-byte disjoint ranges retained past replay.
            unsafe { active.copy_device(self.slots.tokens, graph.ingress.pointer(), 4)? };
            self.enqueue_layers(&active, state, &step, Some(&graph.position))?;
        }
        // SAFETY: Graph nodes reference only StreamForward-owned buffers and module
        // handles, this graph's ingress buffer, weights borrowed for 'w, and the session
        // state matched by `binding` before every launch. Nothing is allocated, uploaded
        // or synchronized between begin and end capture.
        let captured = unsafe { capture.finish()? };
        graph.install(captured, binding)
    }
}
