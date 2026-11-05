//! Synchronous borrowed observation. No CUDA owner escapes an event callback.
use super::super::StreamForward;
use crate::kernels::prefill_boundary_check::host_timing;
use crate::kernels::{
    cuda::{driver::Buffer, resident_model::Session, resident_mtp, resident_state::ResidentState},
    prefill_boundary_check::{
        Boundary, BoundaryCheckRequest, ChunkHead, CursorObservation, CursorPhase, Dispatch,
        Failure, Kv, Phase,
        compare::{self, State},
    },
};
use anyhow::{Context, Result, ensure};

/// All references live only for this callback; `'ctx` is the allocation context.
pub(in crate::kernels::cuda) struct Event<'a, 'ctx> {
    pub index: usize,
    pub first: usize,
    pub rows: usize,
    pub phase: Phase,
    pub target: &'a Session<'ctx>,
    pub draft: Option<&'a resident_mtp::Session<'ctx>>,
    pub hidden: &'a Buffer<'ctx>,
    /// Snapshot immediately after completed terminal forward, before draft work.
    pub terminal_logits: Option<&'a [u16]>,
    pub terminal_token: Option<u32>,
    pub dispatch: Dispatch,
}

pub(in crate::kernels::cuda) struct CheckContext<'r> {
    pub request: &'r BoundaryCheckRequest,
    pub policy: ChunkHead,
    pub boundaries: Vec<Boundary>,
    pub final_states: Option<(State, State)>,
    pub failure_evidence: Option<FailureEvidence>,
    pub draft_chunk_rows: usize,
    pub cursor_observations: Vec<CursorObservation>,
    pub sidecars: std::path::PathBuf,
    pub last_dispatch: Option<Dispatch>,
    pub terminal_logits: Option<Vec<u16>>,
    pub terminal_token: Option<u32>,
    pub draft_reader_owners: usize,
    pub verify_comparisons: Vec<crate::kernels::prefill_boundary_check::VerifyComparison>,
    pub verify_diagnostic: bool,
    pub diagnostic_from_round: usize,
    pub diagnostic_through_round: usize,
    injected: bool,
}

/// Filled by the shared owner cleanup path, while owners are still inspectable.
pub(in crate::kernels::cuda) struct FailureEvidence {
    pub target_poisoned: bool,
    pub draft_poisoned: Option<bool>,
    pub live_readers: usize,
    pub streams_drained: bool,
    pub stale_hidden_readable: bool,
    pub rejected_before_mutation: bool,
}

impl<'r> CheckContext<'r> {
    pub fn new(
        request: &'r BoundaryCheckRequest,
        policy: ChunkHead,
        sidecars: &std::path::Path,
        verify_diagnostic: bool,
    ) -> Self {
        Self {
            request,
            policy,
            boundaries: Vec::new(),
            final_states: None,
            failure_evidence: None,
            draft_chunk_rows: 0,
            cursor_observations: Vec::new(),
            sidecars: sidecars.to_path_buf(),
            last_dispatch: None,
            terminal_logits: None,
            terminal_token: None,
            draft_reader_owners: 0,
            verify_comparisons: Vec::new(),
            verify_diagnostic,
            diagnostic_from_round: 0,
            diagnostic_through_round: usize::MAX,
            injected: false,
        }
    }

    /// Supply cursor reads at the real boundary; never acceptance-derived values.
    pub fn cursors(
        &mut self,
        round: usize,
        phase: CursorPhase,
        target: &Session<'_>,
        draft: &resident_mtp::Session<'_>,
    ) -> Result<()> {
        ensure!(
            !target.cursor.is_poisoned() && !draft.cursor.is_poisoned(),
            "poisoned round owner"
        );
        self.cursor_observations.push(CursorObservation {
            round,
            phase,
            target: target.cursor.past(),
            draft: draft.cursor.past(),
        });
        Ok(())
    }

    /// Call inside a begun cursor transaction, before enqueue, so failure poisons.
    pub fn before_forward(&mut self, index: usize) -> Result<()> {
        self.inject(Failure::ForwardAt(index))
    }

    /// Call before hidden copy; poison owner and invalidate export on returned error.
    pub fn before_export(&mut self, index: usize) -> Result<()> {
        self.inject(Failure::ExportAt(index))
    }

    /// Call at final drain, but always execute the real drain even on injection.
    pub fn final_drain(&mut self) -> Result<()> {
        self.inject(Failure::FinalDrain)
    }

    pub fn injection_observed(&self) -> bool {
        self.injected
    }

    /// Call after final real drain, before the state is retained or released.
    pub fn completed(
        &mut self,
        stream: &StreamForward<'_, '_, '_>,
        target: &Session<'_>,
        draft: &resident_mtp::Session<'_>,
    ) -> Result<()> {
        host_timing::span("completed", || {
            self.completed_untimed(stream, target, draft)
        })
    }

    fn completed_untimed(
        &mut self,
        stream: &StreamForward<'_, '_, '_>,
        target: &Session<'_>,
        draft: &resident_mtp::Session<'_>,
    ) -> Result<()> {
        stream.drain()?;
        stream.context.synchronize()?;
        let target = snapshot(
            &self.sidecars,
            &target.state,
            target.cursor.past(),
            target.cursor.capacity(),
            target.cursor.is_poisoned(),
            self.request.kv,
        )?;
        let kv = match crate::kernels::mtp_draft_fp8_kv::state_kv_dtype()? {
            crate::kernels::kv_dtype::KvDtype::Bf16 => Kv::Bf16,
            crate::kernels::kv_dtype::KvDtype::Fp8 => Kv::Fp8,
        };
        let draft = snapshot(
            &self.sidecars,
            &draft.state,
            draft.cursor.past(),
            draft.cursor.capacity(),
            draft.cursor.is_poisoned(),
            kv,
        )?;
        self.final_states = Some((target, draft));
        Ok(())
    }

    fn inject(&mut self, site: Failure) -> Result<()> {
        if self.request.failure == site && !self.injected {
            self.injected = true;
            anyhow::bail!("injected prefill boundary failure: {site:?}");
        }
        Ok(())
    }

    pub fn observe(
        &mut self,
        stream: &StreamForward<'_, '_, '_>,
        event: Event<'_, '_>,
    ) -> Result<()> {
        host_timing::observe(|| self.observe_untimed(stream, event))
    }

    fn observe_untimed(
        &mut self,
        stream: &StreamForward<'_, '_, '_>,
        event: Event<'_, '_>,
    ) -> Result<()> {
        // Target nonblocking stream and all legacy draft/copy work must complete.
        host_timing::sync(|| {
            stream.drain()?;
            stream.context.synchronize()
        })?;
        let end = event
            .first
            .checked_add(event.rows)
            .context("chunk end overflow")?;
        ensure!(end <= self.request.tokens.len(), "event exceeds prompt");
        let bytes = end
            .checked_mul(stream.hidden_width())
            .and_then(|v| v.checked_mul(2))
            .context("active hidden extent overflow")?;
        ensure!(event.hidden.len() >= bytes, "hidden buffer extent mismatch");
        let hidden = compare::Blob::capture(&self.sidecars, bytes, |offset, bytes| {
            host_timing::d2h(bytes.len(), || event.hidden.download_at(offset, bytes))
        })?;
        let target = snapshot(
            &self.sidecars,
            &event.target.state,
            event.target.cursor.past(),
            event.target.cursor.capacity(),
            event.target.cursor.is_poisoned(),
            self.request.kv,
        )?;
        let draft = event
            .draft
            .map(|session| {
                snapshot(
                    &self.sidecars,
                    &session.state,
                    session.cursor.past(),
                    session.cursor.capacity(),
                    session.cursor.is_poisoned(),
                    match crate::kernels::mtp_draft_fp8_kv::state_kv_dtype()? {
                        crate::kernels::kv_dtype::KvDtype::Bf16 => Kv::Bf16,
                        crate::kernels::kv_dtype::KvDtype::Fp8 => Kv::Fp8,
                    },
                )
            })
            .transpose()?;
        self.boundaries.push(Boundary {
            index: event.index,
            first: event.first,
            rows: event.rows,
            phase: event.phase,
            target,
            draft,
            hidden,
            terminal_logits: event
                .terminal_logits
                .map(|logits| {
                    compare::Blob::capture(&self.sidecars, logits.len() * 2, |offset, bytes| {
                        for (index, byte) in bytes.iter_mut().enumerate() {
                            let at = offset + index;
                            *byte = logits[at / 2].to_le_bytes()[at % 2];
                        }
                        Ok(())
                    })
                })
                .transpose()?,
            terminal_token: event.terminal_token,
            dispatch: event.dispatch,
        });
        Ok(())
    }
}

pub(in crate::kernels::cuda) fn snapshot(
    sidecars: &std::path::Path,
    state: &ResidentState<'_>,
    past: usize,
    capacity: usize,
    poisoned: bool,
    kv: Kv,
) -> Result<State> {
    compare::read_defined(
        sidecars,
        state.layout(),
        past,
        capacity,
        poisoned,
        kv,
        |name, offset, bytes| {
            host_timing::d2h(bytes.len(), || state.read_region_at(name, offset, bytes))
        },
    )
}
