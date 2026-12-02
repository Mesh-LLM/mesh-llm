//! Reference greedy decode and the native MTP speculative loop on one stream target.
//!
//! Target state: every round verifies `[pending, d1..dk]` in one recorded
//! multi-row forward. On a partial accept `a < k` the first `a + 1` recorded
//! rows are folded into the saved pre-verify GDN state and the cursor rewinds
//! to `base + a + 1`; no target row is re-run. Draft state: recursive proposals run on the draft
//! session itself and its cursor is rewound afterwards (its state is K/V only,
//! so rows past the cursor are never read); the accepted rows are then taught
//! with the target's raw final residual of those rows.
//!
//! Host overhead (increment 4): the fold is enqueued without a stream
//! synchronize (the next target forward, or the final drain, completes it), and
//! the teacher reads the accepted prefix from the persistent verify export
//! instead of allocating and synchronously copying it. Target selections come
//! from the device greedy records; no target logits are downloaded.
//!
//! Native device tokens default to a host seed plus a device suffix. The opt-in
//! teacher-seed mode retains the prefill/teacher proposal in slot 0 instead.
//! One validated prefix download completes recursive work before verify; only
//! device-seed mode checks an unused terminal seed. Both native chain modes
//! drain the whole context before releasing request owners.

#[path = "../prefill_boundary_check/execution.rs"]
mod boundary_execution;
#[path = "../prefill_boundary_check/interleaving.rs"]
mod boundary_interleaving;
mod device_proposal;
mod draft_prefill;
mod fused_prefill;
mod suffix;
#[path = "../prefill_boundary_check/prefill.rs"]
mod target_prefill;

use crate::kernels::cuda::native_draft_graph::DraftGraph;
use crate::kernels::mtp_draft_graph::{self, Mode as DraftGraphMode};

use super::super::prefill_boundary_check::CheckContext;
use super::accounting::{self, PhaseSeconds, Round, Totals};
use crate::kernels::prefill_boundary_check::{CursorPhase, Path};
use crate::kernels::{
    DecoderConfig,
    bench_gdn_state_digest::StateDigest,
    committed_output_timing::{CommittedOutputTiming, CommittedOutputTimingReport},
    cuda::{
        driver::{Buffer, Context, Module, graph::ordering::LegacyOrdering},
        resident_model::Session,
        resident_mtp,
        resident_native_mtp_forward::{
            ChainCompletion, TokenChain, TokenMode, drain_chain_context,
        },
        resident_speculation::{self, Draft},
        stream_forward::{StreamForward, graph_drain::Pending},
    },
};
use anyhow::{Context as _, Result, ensure};
use std::{
    cell::{Cell, OnceCell, RefCell},
    time::Instant,
};

const SERIAL_DRAFT_ROWS: usize = 2048;

pub(in crate::kernels::cuda) struct Engines<'a, 'm, 'w, 'dw, 'ctx> {
    pub(super) context: &'ctx Context,
    pub(super) module: &'m Module<'ctx>,
    pub(super) stream: &'a StreamForward<'m, 'w, 'ctx>,
    pub(super) draft: Draft<'a, 'dw, 'ctx>,
    pub(super) config: &'a DecoderConfig,
    pub(super) reuse: RefCell<Option<super::reuse::Storage<'ctx>>>,
    pub(super) reused_requests: Cell<usize>,
    pub(super) reuse_enabled: bool,
    pub(super) digest_gdn_state: bool,
    pub(super) request_clock: RefCell<Option<super::request_clock::RequestClock>>,
    pub(in crate::kernels::cuda) boundary_path: Option<Path>,
    /// Draft-to-verify event ordering, created on the first device-proposal round.
    pub(super) proposal_ordering: OnceCell<LegacyOrdering<'ctx>>,
    pub(super) device_proposal_rounds: Cell<usize>,
}

/// Prefilled target: session at the prompt length, its greedy token, and the
/// raw final residual of every prompt row.
pub(in crate::kernels::cuda) struct Prefilled<'ctx> {
    pub(super) target: Session<'ctx>,
    pub(super) pending: u32,
    pub(super) hidden: Buffer<'ctx>,
    pub(super) seconds: f64,
    pub(super) reused: Option<(resident_mtp::Session<'ctx>, DraftCache<'ctx>)>,
    pub(super) fused_draft: Option<resident_mtp::Session<'ctx>>,
}

pub(super) struct Decoded {
    pub(super) tokens: Vec<u32>,
    pub(super) stopped: bool,
    pub(super) seconds: f64,
    pub(super) past: usize,
}

pub(super) struct Speculated {
    pub(super) gdn_state_digest: Option<StateDigest>,
    pub(super) gdn_alternate_bank_bytes: Option<usize>,
    pub(super) committed_output_timing: CommittedOutputTimingReport,
    pub(super) tokens: Vec<u32>,
    pub(super) rounds: Vec<Round>,
    pub(super) totals: Totals,
    pub(super) draft_prefill_seconds: f64,
    pub(super) seconds: f64,
    pub(super) target_past: usize,
    pub(super) draft_past: usize,
    pub(super) stopped: bool,
    /// Emitted tokens after the stop token in its round; the target consumed
    /// them, so its cursor sits this many rows past the kept output.
    pub(super) discarded_after_stop: usize,
    pub(super) token_mode: TokenMode,
}

/// The draft's next proposal and the hidden row it came from.
pub(super) struct HostCache<'ctx> {
    token: u32,
    last_hidden: Buffer<'ctx>,
}

pub(super) enum DraftCache<'ctx> {
    Host {
        ready: Option<HostCache<'ctx>>,
    },
    HostSeedDeviceSuffix {
        ready: Option<HostCache<'ctx>>,
        chain: TokenChain<'ctx>,
    },
    DeviceSeed {
        chain: TokenChain<'ctx>,
        last_hidden: Option<Buffer<'ctx>>,
    },
}

impl<'ctx> DraftCache<'ctx> {
    fn token_mode(&self) -> TokenMode {
        match self {
            Self::Host { .. } => TokenMode::Host,
            Self::HostSeedDeviceSuffix { .. } => TokenMode::HostSeedDeviceSuffix,
            Self::DeviceSeed { .. } => TokenMode::DeviceSeed,
        }
    }

    fn last_hidden(&self) -> Result<&Buffer<'ctx>> {
        match self {
            Self::Host { ready } | Self::HostSeedDeviceSuffix { ready, .. } => {
                ready.as_ref().map(|cache| &cache.last_hidden)
            }
            Self::DeviceSeed { last_hidden, .. } => last_hidden.as_ref(),
        }
        .context("draft proposal cache is not initialized")
    }
}

pub(super) struct State<'ctx> {
    pub(super) target: Session<'ctx>,
    pub(super) draft: resident_mtp::Session<'ctx>,
    pending: u32,
    pub(super) cache: DraftCache<'ctx>,
}

fn seconds_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

fn unused_seed_read_count(proposal_count: usize, unread_seed: bool) -> Option<usize> {
    (proposal_count == 0 && unread_seed).then_some(1)
}

fn terminal_seed_read_count(
    mode: TokenMode,
    proposal_count: usize,
    unread_seed: bool,
) -> Option<usize> {
    match mode {
        TokenMode::Host | TokenMode::HostSeedDeviceSuffix => None,
        TokenMode::DeviceSeed => unused_seed_read_count(proposal_count, unread_seed),
    }
}

/// `(first_row, rows)` of every forward of a chunked prefill, in prompt order.
fn prefill_chunks(rows: usize, max_rows: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows)
        .step_by(max_rows)
        .map(move |first| (first, max_rows.min(rows - first)))
}

/// Byte offset of prompt row `first_row` in the whole-prompt hidden export.
fn export_offset(first_row: usize, row_bytes: usize) -> Result<usize> {
    first_row
        .checked_mul(row_bytes)
        .context("prefill hidden export offset overflows usize")
}

impl<'a, 'm, 'w, 'dw, 'ctx> Engines<'a, 'm, 'w, 'dw, 'ctx> {
    pub(in crate::kernels::cuda) fn for_boundary(
        stream: &'a StreamForward<'m, 'w, 'ctx>,
        draft: Draft<'a, 'dw, 'ctx>,
        config: &'a DecoderConfig,
        path: Path,
    ) -> Self {
        let mut engine = Self::for_stream(stream, draft, config);
        engine.boundary_path = Some(path);
        engine.reuse_enabled = path.retained();
        engine
    }
    /// Engines on the context and module the target stream was built with.
    pub(super) fn for_stream(
        stream: &'a StreamForward<'m, 'w, 'ctx>,
        draft: Draft<'a, 'dw, 'ctx>,
        config: &'a DecoderConfig,
    ) -> Self {
        Self {
            context: stream.context,
            module: stream.module,
            stream,
            draft,
            config,
            reuse: RefCell::new(None),
            reused_requests: Cell::new(0),
            reuse_enabled: false,
            digest_gdn_state: false,
            request_clock: RefCell::new(None),
            boundary_path: None,
            proposal_ordering: OnceCell::new(),
            device_proposal_rounds: Cell::new(0),
        }
    }
}

impl<'a, 'm, 'ctx> Engines<'a, 'm, '_, '_, 'ctx> {
    /// Ordinary greedy decode: one M=1 stream forward per generated token.
    pub(super) fn reference(
        &self,
        mut session: Session<'_>,
        pending: u32,
        output_tokens: usize,
        stop: &[u32],
    ) -> Result<Decoded> {
        let mut tokens = Vec::with_capacity(output_tokens);
        tokens.push(pending);
        self.context.synchronize()?;
        let start = Instant::now();
        let mut stopped = stop.contains(&pending);
        while !stopped && tokens.len() < output_tokens {
            let input = *tokens.last().context("reference decode lost its tokens")?;
            let token = self.stream.forward(&[input], &mut session, false)?.token;
            tokens.push(token);
            stopped = stop.contains(&token);
        }
        Ok(Decoded {
            tokens,
            stopped,
            seconds: seconds_since(start),
            past: session.cursor.past(),
        })
    }

    pub(super) fn speculate(
        &self,
        mut base: Prefilled<'ctx>,
        prompt: &[u32],
        depth: usize,
        output_tokens: usize,
        stop: &[u32],
        mut check: Option<&mut CheckContext<'_>>,
    ) -> Result<Speculated> {
        let token_mode = self.draft.token_mode();
        let (draft, cache) = if let Some(reused) = base.reused.take() {
            reused
        } else {
            let draft = match base.fused_draft.take() {
                Some(draft) => draft,
                None => {
                    let mut draft = resident_mtp::Session::new(self.context, self.config)?;
                    if self.boundary_path.is_some() {
                        draft.state.poison_and_initialize(
                            0xa5,
                            crate::kernels::session_zero::from_env()?,
                        )?;
                    }
                    draft
                }
            };
            let cache = match token_mode {
                TokenMode::DeviceSeed => DraftCache::DeviceSeed {
                    chain: self.draft.token_chain(self.context, depth)?,
                    last_hidden: None,
                },
                TokenMode::HostSeedDeviceSuffix => DraftCache::HostSeedDeviceSuffix {
                    chain: self.draft.token_chain(self.context, depth)?,
                    ready: None,
                },
                TokenMode::Host => DraftCache::Host { ready: None },
            };
            (draft, cache)
        };
        let device_tokens = token_mode.uses_chain();
        if check.is_none()
            && (super::super::verify::MIN_VERIFY_ROWS..=super::super::program::VERIFY_ROWS)
                .any(|rows| self.stream.gdn_split_applies(rows))
        {
            base.target.state.enable_gdn_banks(self.context)?;
        }
        let state = State {
            target: base.target,
            draft,
            pending: base.pending,
            cache,
        };
        let mut host_state = None;
        let mut request = None;
        // Both native chain modes need whole-context request ownership.
        // Install all owners before normalization, prefill or round initialization.
        let state = if device_tokens {
            request
                .insert(Pending::new(Some(state), || {
                    drain_chain_context(self.context)
                }))
                .value
                .as_mut()
                .context("request state missing")?
        } else {
            host_state.insert(state)
        };
        self.context.synchronize()?;
        let start = Instant::now();
        let initialized = self
            .initialize_draft(state, &base.hidden, prompt)
            .and_then(|()| {
                if let Some(check) = check.as_deref_mut() {
                    check.initialized(self.stream, &state.target, &state.draft, &base.hidden)?;
                }
                Ok(())
            });
        if let Err(error) = initialized {
            if let Some(check) = check.as_deref_mut() {
                check.failed(self.stream, &mut state.target, Some(&mut state.draft))?;
            }
            return Err(error);
        }
        if device_tokens {
            // Finish prompt work inside its original timing interval without
            // consuming a device seed in the opt-in mode.
            drain_chain_context(self.context)?;
        }
        let draft_prefill_seconds = seconds_since(start);
        // Request-scoped: destroyed before session/cache owners, and rebuilt after reuse reset.
        let mut draft_graph = if mtp_draft_graph::current()? == DraftGraphMode::On {
            let Draft::Native(model) = &self.draft else {
                anyhow::bail!("MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on requires native MTP");
            };
            Some(DraftGraph::new(
                self.context,
                self.module,
                model,
                self.config,
                &state.draft,
            )?)
        } else {
            None
        };
        if let Some(check) = check.as_deref_mut() {
            check.draft_reader_owners = usize::from(draft_graph.is_some());
        }
        // `base.hidden` stays owned by `base` until this function returns, so a whole-prompt
        // export above the pool's park cap is freed (a synchronizing cuMemFree) after both
        // timed intervals. Do not drop it before the decode timer stops.
        self.stream.enable_device_round(stop)?;
        let mut committed_output_timing = CommittedOutputTiming::default();
        committed_output_timing.record_commit(1, Instant::now());
        let mut tokens = vec![base.pending];
        let mut stopped = stop.contains(&base.pending);
        if let Some(clock) = self.request_clock.borrow_mut().as_mut() {
            clock.publish(tokens.len(), stopped || tokens.len() == output_tokens)?;
        }
        let mut discarded_after_stop = 0;
        let mut rounds = Vec::new();
        let mut totals = Totals::default();
        let start = Instant::now();
        let looped = (|| -> Result<()> {
            while !stopped && tokens.len() < output_tokens {
                let count = accounting::proposal_count(depth, output_tokens - tokens.len());
                self.validate_unused_seed(&mut state.cache, count)?;
                let round = if count == 0 {
                    self.final_step(state, rounds.len(), check.as_deref_mut())?
                } else {
                    self.round(
                        state,
                        count,
                        &mut draft_graph,
                        rounds.len(),
                        check.as_deref_mut(),
                    )?
                };
                totals.record(&round)?;
                let (kept, discarded) = accounting::kept_until_stop(&round.emitted, stop);
                committed_output_timing.record_commit(kept.len(), Instant::now());
                tokens.extend_from_slice(kept);
                stopped = kept.last().is_some_and(|token| stop.contains(token));
                if let Some(clock) = self.request_clock.borrow_mut().as_mut() {
                    clock.publish(tokens.len(), stopped || tokens.len() == output_tokens)?;
                }
                discarded_after_stop = discarded;
                rounds.push(round);
            }
            self.validate_unused_seed(&mut state.cache, 0)?;
            ensure!(
                tokens.len() == output_tokens || (stopped && tokens.len() < output_tokens),
                "speculative decode produced {} tokens for a {output_tokens}-token request",
                tokens.len()
            );
            Ok(())
        })();
        let target_past = state.target.cursor.past();
        let draft_past = state.draft.cursor.past();
        let injected = check
            .as_deref_mut()
            .map_or(Ok(()), |check| check.final_drain());
        let checked_completion = if check.is_some() {
            let drained = self.stream.drain().and(self.context.synchronize());
            super::super::complete(looped, super::super::complete(injected, drained))
        } else {
            looped
        };
        if check.is_some()
            && let Err(error) = checked_completion
        {
            drop(draft_graph.take());
            if let Some(check) = check.as_deref_mut() {
                check.draft_reader_owners = usize::from(draft_graph.is_some());
                check.failed(self.stream, &mut state.target, Some(&mut state.draft))?;
            }
            return Err(error);
        }
        if let Some(check) = check {
            check.completed(self.stream, &state.target, &state.draft)?;
        }
        // The native guard covers both streams, including unused terminal seeds.
        // Host mode keeps its original target-only completion boundary.
        let completed = match &mut request {
            Some(request) => request.finish(),
            None => self.stream.drain(),
        };
        super::super::complete(checked_completion, completed)?;
        let seconds = seconds_since(start);
        drop(draft_graph);
        let state = match &mut request {
            Some(request) => request.value.take(),
            None => host_state.take(),
        }
        .context("completed MTP state missing")?;
        let gdn_alternate_bank_bytes = state.target.state.gdn_alternate_bank_bytes();
        let gdn_state_digest = self
            .digest_gdn_state
            .then(|| state.target.state.gdn_state_digest())
            .transpose()?;
        self.finish_request_owners(state, base.hidden)?;
        Ok(Speculated {
            gdn_state_digest,
            gdn_alternate_bank_bytes,
            committed_output_timing: committed_output_timing.report(),
            tokens,
            rounds,
            totals,
            draft_prefill_seconds,
            seconds,
            target_past,
            draft_past,
            stopped,
            discarded_after_stop,
            token_mode,
        })
    }

    /// Called only after successful final drain and draft-graph destruction.
    fn finish_request_owners(&self, state: State<'ctx>, hidden: Buffer<'ctx>) -> Result<()> {
        let mut clock = self.request_clock.borrow_mut();
        if clock.is_some() && !self.reuse_enabled {
            // Completion is already established. Retire captured target pointers
            // before releasing fresh state, without adding another device wait.
            if let Some(graph) = &self.stream.decode_graph {
                graph.borrow_mut().invalidate();
            }
            if let Some(graph) = &self.stream.verify_graph {
                graph.borrow_mut().invalidate();
            }
        }
        if let Some(clock) = clock.as_mut() {
            clock.readers_complete()?;
        }
        if self.reuse_enabled {
            self.retain_request(state, hidden);
        } else {
            drop(state);
            drop(hidden);
            if let Some(clock) = clock.as_mut() {
                clock.owners_released()?;
            }
        }
        Ok(())
    }

    fn initialize_draft(
        &self,
        state: &mut State<'ctx>,
        hidden: &Buffer<'ctx>,
        prompt: &[u32],
    ) -> Result<()> {
        if self.fused_prefill_enabled()? {
            return self.initialize_fused_tail(state, hidden, prompt);
        }
        let shifted = resident_speculation::shifted_prompt(prompt, state.pending);
        // One serial draft forward is bounded by the session row limit (2048);
        // longer prompts take the batched path, token-identical at 512 rows.
        let mode = match draft_prefill::mode()? {
            draft_prefill::Mode::Serial if prompt.len() > SERIAL_DRAFT_ROWS => {
                draft_prefill::Mode::Batched
            }
            mode => mode,
        };
        match (mode, &self.draft) {
            (draft_prefill::Mode::Batched, Draft::Native(_)) => {
                self.draft_prefill_batched(hidden, &shifted, &mut state.draft, &mut state.cache)?;
            }
            (draft_prefill::Mode::Serial, _) | (draft_prefill::Mode::Batched, Draft::Legacy(_)) => {
                let normalized =
                    self.draft
                        .target_hidden(self.context, self.module, hidden, prompt.len())?;
                let completion = ChainCompletion::new(|| drain_chain_context(self.context));
                self.write_cache(
                    &shifted,
                    &normalized,
                    &mut state.draft,
                    &mut state.cache,
                    (prompt.len(), "draft prefill cursor differs from the prompt"),
                )?;
                completion.complete();
            }
        }
        ensure!(
            state.draft.cursor.past() == prompt.len(),
            "draft prefill cursor differs from the prompt"
        );
        state.cache.last_hidden()?;
        Ok(())
    }

    fn round(
        &self,
        state: &mut State<'ctx>,
        count: usize,
        graph: &mut Option<DraftGraph<'m, 'a, 'ctx>>,
        round_index: usize,
        mut check: Option<&mut CheckContext<'_>>,
    ) -> Result<Round> {
        let base_past = state.target.cursor.past();
        ensure!(
            state.draft.cursor.past() == base_past,
            "target and draft cursors differ before drafting"
        );
        let mut phase = PhaseSeconds::default();
        let diagnosed = check
            .as_ref()
            .is_some_and(|c| c.diagnoses_round(round_index));
        let device = if diagnosed {
            None
        } else {
            self.verify_device_proposals(state, count, graph, &mut phase)?
        };
        let proposals = if let Some(device) = &device {
            device.proposals.clone()
        } else {
            let start = Instant::now();
            let proposals = self.propose(state, count, graph)?;
            phase.draft = seconds_since(start);
            proposals
        };

        let mut inputs = Vec::with_capacity(count + 1);
        inputs.push(state.pending);
        inputs.extend_from_slice(&proposals);
        let serial_verify = if diagnosed {
            // Keep one independent runnable branch. Its KV prefix is append-only;
            // only GDN history/recurrence must be restored before accepted replay.
            // Do not retain a second full-capacity target arena as a checkpoint.
            let mut serial = state.target.fork(self.context)?;
            let rewind = crate::kernels::cuda::resident_state::DiagnosticRewind::capture(
                &serial,
                check
                    .as_ref()
                    .context("missing verify diagnostic")?
                    .request
                    .kv,
            )?;
            let mut ids = Vec::with_capacity(inputs.len());
            let mut top_two = Vec::with_capacity(inputs.len());
            for &input in &inputs {
                let output = self.stream.forward(&[input], &mut serial, true)?;
                ids.push(output.token);
                top_two.push(super::super::prefill_boundary_check::live::top_two(
                    &output.logits.context("missing diagnostic serial logits")?,
                )?);
            }
            Some((ids, top_two, serial, rewind))
        } else {
            None
        };
        let start = Instant::now();
        let (verify_past, verify_tokens, accepted, correction) = if let Some(device) = device {
            (
                device.past,
                device.chain,
                device.accepted,
                device.correction,
            )
        } else {
            let verified = if self.stream.device_round_enabled() {
                let decided = self
                    .stream
                    .forward_verify_decided(&inputs, &mut state.target)?;
                (
                    decided.past,
                    decided.chain,
                    decided.decision.accepted,
                    decided.decision.correction,
                )
            } else {
                let verify = self
                    .stream
                    .forward_verify_recorded(&inputs, &mut state.target)?;
                let accepted =
                    resident_speculation::longest_accepted_prefix(&proposals, &verify.tokens)?;
                let correction = verify.tokens[accepted];
                (verify.past, verify.tokens, accepted, correction)
            };
            phase.verify = seconds_since(start);
            verified
        };
        let mut accepted_reference = None;
        if let Some(check) = check.as_deref_mut() {
            if check.diagnoses_round(round_index) {
                let (serial_ids, serial_top_two, serial, rewind) =
                    serial_verify.context("missing independent serial verify")?;
                let full_state_mismatch = check.compare_targets(&serial, &state.target)?;
                check.verify_comparisons.push(
                    crate::kernels::prefill_boundary_check::VerifyComparison {
                        round: round_index,
                        inputs: inputs.clone(),
                        serial_ids,
                        serial_top_two,
                        batched_top_two: self.stream.completed_verify_top_two(inputs.len())?,
                        batched_ids: verify_tokens.clone(),
                        full_state_mismatch,
                        accepted_state_mismatch: None,
                    },
                );
                accepted_reference = Some((serial, rewind));
            }
            check.cursors(
                round_index,
                CursorPhase::Verify,
                &state.target,
                &state.draft,
            )?;
        }
        ensure!(
            base_past.checked_add(inputs.len()) == Some(verify_past),
            "verify forward advanced the cursor unexpectedly"
        );

        let fold_rows = if accepted == count {
            0
        } else {
            let start = Instant::now();
            // SAFETY: Request ownership retains `state.target` through completion:
            // whole-context for native seeds, target-stream for the host path.
            // Only the target stream touches it; draft work uses its own session.
            let kept = unsafe {
                self.stream
                    .fold_gdn_enqueued(&mut state.target, accepted + 1)?
            };
            phase.fold = seconds_since(start);
            ensure!(
                kept == base_past + accepted + 1 && state.target.cursor.past() == kept,
                "GDN fold left the cursor at an unexpected position"
            );
            accepted + 1
        };

        if let Some(check) = check.as_deref_mut() {
            check.cursors(round_index, CursorPhase::Fold, &state.target, &state.draft)?;
        }
        let emitted = resident_speculation::teacher_tokens(&proposals[..accepted], correction);
        let start = Instant::now();
        self.teach(state, &emitted)?;
        if let Some((mut serial, rewind)) = accepted_reference {
            rewind.restore(&mut serial)?;
            for &input in &inputs[..accepted + 1] {
                self.stream.forward(&[input], &mut serial, false)?;
            }
            if let Some(check) = check.as_deref_mut() {
                let mismatch = check.compare_targets(&serial, &state.target)?;
                check
                    .verify_comparisons
                    .last_mut()
                    .context("missing verify diagnostic")?
                    .accepted_state_mismatch = mismatch;
            }
        }
        if let Some(check) = check {
            check.cursors(
                round_index,
                CursorPhase::Teacher,
                &state.target,
                &state.draft,
            )?;
        }
        phase.teacher = seconds_since(start);
        state.pending = correction;
        Ok(Round {
            base_past,
            proposals,
            verify_tokens,
            accepted,
            emitted,
            fold_rows,
            phase_seconds: phase,
        })
    }

    /// `count` proposals: the cached one, then recursive draft steps fed by the
    /// draft's own output hidden. The draft cursor returns to the round base.
    fn propose(
        &self,
        state: &mut State<'ctx>,
        count: usize,
        graph: &mut Option<DraftGraph<'m, 'a, 'ctx>>,
    ) -> Result<Vec<u32>> {
        match &mut state.cache {
            DraftCache::Host { ready } => {
                let cache = ready
                    .as_ref()
                    .context("draft proposal cache is not initialized")?;
                self.propose_host(&mut state.draft, cache, count)
            }
            DraftCache::HostSeedDeviceSuffix { ready, chain } => {
                let cache = ready
                    .as_ref()
                    .context("draft proposal cache is not initialized")?;
                self.propose_suffix(&mut state.draft, chain, cache, count, graph.as_mut())
            }
            DraftCache::DeviceSeed { chain, last_hidden } => {
                let hidden = last_hidden
                    .as_ref()
                    .context("draft proposal cache is not initialized")?;
                self.propose_chained(&mut state.draft, chain, hidden, count)
            }
        }
    }

    /// Host chain: each step reads its proposal back before the next is embedded.
    fn propose_host(
        &self,
        draft: &mut resident_mtp::Session<'ctx>,
        cache: &HostCache<'ctx>,
        count: usize,
    ) -> Result<Vec<u32>> {
        let base = draft.cursor.past();
        let mut proposals = Vec::with_capacity(count);
        proposals.push(cache.token);
        let mut previous: Option<Buffer<'ctx>> = None;
        while proposals.len() < count {
            let hidden = previous.as_ref().unwrap_or(&cache.last_hidden);
            let token = *proposals.last().context("draft proposals are empty")?;
            let output = self
                .draft
                .forward(self.context, self.module, &[token], hidden, draft)?;
            proposals.push(output.token);
            previous = Some(output.hidden);
        }
        draft.cursor.rewind(base)?;
        Ok(proposals)
    }

    /// Keep recursive hidden rows alive through the prefix read or error drain.
    fn propose_chained(
        &self,
        draft: &mut resident_mtp::Session<'ctx>,
        chain: &mut TokenChain<'ctx>,
        last_hidden: &Buffer<'ctx>,
        count: usize,
    ) -> Result<Vec<u32>> {
        chain.validate_round(count)?;
        let base = draft.cursor.past();
        let mut scratch = Vec::with_capacity(count - 1);
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        for _ in 1..count {
            let hidden = scratch.last().unwrap_or(last_hidden);
            let (output, _past) =
                self.draft
                    .forward_chained(self.context, self.module, hidden, draft, chain)?;
            scratch.push(output);
        }
        let drafted = self.draft.read_chain(chain, count)?;
        draft.cursor.rewind(base)?;
        completion.complete();
        Ok(drafted)
    }

    /// Advance the draft over the accepted rows using the target's raw final
    /// residual of those rows from the last recorded verify forward (rows are
    /// causal, and the fold writes neither `hidden` nor the export).
    fn teach(&self, state: &mut State<'ctx>, tokens: &[u32]) -> Result<()> {
        state.cache.last_hidden()?;
        let rows = tokens.len();
        let raw = self.stream.verify_hidden(rows)?;
        let normalized = self
            .draft
            .target_hidden(self.context, self.module, raw, rows)?;
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        self.write_cache(
            tokens,
            &normalized,
            &mut state.draft,
            &mut state.cache,
            (
                state.target.cursor.past(),
                "draft cursor differs from the target after teaching",
            ),
        )?;
        completion.complete();
        Ok(())
    }

    fn write_cache(
        &self,
        tokens: &[u32],
        normalized: &Buffer<'_>,
        draft: &mut resident_mtp::Session<'ctx>,
        cache: &mut DraftCache<'ctx>,
        expected_cursor: (usize, &'static str),
    ) -> Result<()> {
        let (expected_past, cursor_error) = expected_cursor;
        let uses_chain = cache.token_mode().uses_chain();
        match cache {
            DraftCache::Host { ready } | DraftCache::HostSeedDeviceSuffix { ready, .. } => {
                let output =
                    self.draft
                        .forward(self.context, self.module, tokens, normalized, draft)?;
                let completion = ChainCompletion::new(|| {
                    if uses_chain {
                        drain_chain_context(self.context)
                    } else {
                        Ok(())
                    }
                });
                ensure!(output.past == expected_past, cursor_error);
                let last_hidden = self.last_row(output.hidden, tokens.len())?;
                *ready = Some(HostCache {
                    token: output.token,
                    last_hidden,
                });
                completion.complete();
            }
            DraftCache::DeviceSeed { chain, last_hidden } => {
                let (hidden, past) = self.draft.forward_to_chain(
                    self.context,
                    self.module,
                    tokens,
                    normalized,
                    draft,
                    chain,
                )?;
                let completion = ChainCompletion::new(|| drain_chain_context(self.context));
                ensure!(past == expected_past, cursor_error);
                let hidden = self.last_row(hidden, tokens.len())?;
                *last_hidden = Some(hidden);
                completion.complete();
            }
        }
        Ok(())
    }

    fn validate_unused_seed(&self, cache: &mut DraftCache<'ctx>, count: usize) -> Result<()> {
        cache.last_hidden()?;
        let mode = cache.token_mode();
        match cache {
            DraftCache::Host { .. } | DraftCache::HostSeedDeviceSuffix { .. } => {}
            DraftCache::DeviceSeed { chain, .. } => {
                if let Some(count) = terminal_seed_read_count(mode, count, chain.has_unread_seed())
                {
                    self.draft.read_chain(chain, count)?;
                }
            }
        }
        Ok(())
    }

    /// One token owed: an ordinary M=1 decode, no proposals, draft left untaught.
    fn final_step(
        &self,
        state: &mut State<'ctx>,
        round_index: usize,
        check: Option<&mut CheckContext<'_>>,
    ) -> Result<Round> {
        let base_past = state.target.cursor.past();
        let start = Instant::now();
        let token = self
            .stream
            .forward(&[state.pending], &mut state.target, false)?
            .token;
        if let Some(check) = check {
            check.cursors(
                round_index,
                CursorPhase::Verify,
                &state.target,
                &state.draft,
            )?;
        }
        let phase = PhaseSeconds {
            verify: seconds_since(start),
            ..PhaseSeconds::default()
        };
        state.pending = token;
        Ok(Round {
            base_past,
            proposals: Vec::new(),
            verify_tokens: vec![token],
            accepted: 0,
            emitted: vec![token],
            fold_rows: 0,
            phase_seconds: phase,
        })
    }

    /// The draft's last hidden row; a one-row teach moves its hidden instead of copying it.
    fn last_row(&self, hidden: Buffer<'ctx>, rows: usize) -> Result<Buffer<'ctx>> {
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        let first = rows.checked_sub(1).context("draft hidden has no rows")?;
        if rows == 1 {
            ensure!(
                hidden.belongs_to(self.context) && hidden.len() == self.stream.hidden_width() * 2,
                "draft hidden row context or extent mismatch"
            );
            completion.complete();
            return Ok(hidden);
        }
        let last = resident_speculation::copy_hidden_rows(
            self.context,
            &hidden,
            rows,
            first,
            1,
            self.stream.hidden_width(),
        )?;
        completion.complete();
        Ok(last)
    }
}

#[cfg(test)]
#[path = "../prefill_boundary_check/decode_tests.rs"]
mod tests;
