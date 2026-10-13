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
//! `MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on` (native draft) chains the M=1 draft
//! steps through device slots: each step embeds the previous step's selected id
//! with no per-step drain, readback or token upload, and the round reads every
//! proposal in one download before verify. Proposals are identical to `off`.

mod draft_prefill;

use super::accounting::{self, PhaseSeconds, Round, Totals};
use crate::kernels::{
    DecoderConfig,
    cuda::{
        driver::{Buffer, Context, Module},
        resident_model::Session,
        resident_mtp,
        resident_native_mtp_forward::{ChainStep, TokenChain},
        resident_speculation::{self, Draft},
        stream_forward::StreamForward,
    },
};
use anyhow::{Context as _, Result, ensure};
use std::time::Instant;

const SERIAL_DRAFT_ROWS: usize = 2048;

pub(super) struct Engines<'a, 'm, 'w, 'dw, 'ctx> {
    pub(super) context: &'ctx Context,
    pub(super) module: &'m Module<'ctx>,
    pub(super) stream: &'a StreamForward<'m, 'w, 'ctx>,
    pub(super) draft: Draft<'a, 'dw, 'ctx>,
    pub(super) config: &'a DecoderConfig,
}

/// Prefilled target: session at the prompt length, its greedy token, and the
/// raw final residual of every prompt row.
pub(super) struct Prefilled<'ctx> {
    pub(super) target: Session<'ctx>,
    pub(super) pending: u32,
    pub(super) hidden: Buffer<'ctx>,
    pub(super) seconds: f64,
}

pub(super) struct Decoded {
    pub(super) tokens: Vec<u32>,
    pub(super) stopped: bool,
    pub(super) seconds: f64,
    pub(super) past: usize,
}

pub(super) struct Speculated {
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
}

/// The draft's next proposal and the hidden row it came from.
struct DraftCache<'ctx> {
    token: u32,
    last_hidden: Buffer<'ctx>,
}

struct State<'ctx> {
    target: Session<'ctx>,
    draft: resident_mtp::Session<'ctx>,
    pending: u32,
    cache: DraftCache<'ctx>,
}

fn seconds_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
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
        }
    }
}

impl<'ctx> Engines<'_, '_, '_, '_, 'ctx> {
    pub(super) fn prefill(&self, prompt: &[u32]) -> Result<Prefilled<'ctx>> {
        let mut target = Session::new(self.context, self.config)?;
        self.context.synchronize()?;
        let start = Instant::now();
        let (output, hidden) = if prompt.len() <= self.stream.max_rows() {
            let output = self.stream.forward(prompt, &mut target, false)?;
            (output, self.stream.export_hidden(0, prompt.len())?)
        } else {
            self.chunked_prefill(prompt, &mut target)?
        };
        let seconds = seconds_since(start);
        ensure!(
            output.past == prompt.len(),
            "target prefill cursor differs from the prompt"
        );
        Ok(Prefilled {
            target,
            pending: output.token,
            hidden,
            seconds,
        })
    }

    /// Prefill a prompt longer than one forward, keeping every row's hidden
    /// state for the draft. Each chunk runs a full forward, then its hidden rows
    /// are copied once from the arena straight into the whole-prompt buffer at the
    /// chunk's rows (no per-chunk buffer) before the next chunk overwrites the arena.
    fn chunked_prefill(
        &self,
        prompt: &[u32],
        target: &mut Session<'_>,
    ) -> Result<(super::super::StreamOutput, Buffer<'ctx>)> {
        let row_bytes = self.stream.hidden_width() * 2;
        let hidden = Buffer::new(self.context, prompt.len() * row_bytes)?;
        let mut output = None;
        for (first, rows) in prefill_chunks(prompt.len(), self.stream.max_rows()) {
            let step = self
                .stream
                .forward(&prompt[first..first + rows], target, false)?;
            let offset = export_offset(first, row_bytes)?;
            self.stream.export_hidden_into(0, rows, &hidden, offset)?;
            output = Some(step);
        }
        let output = output.context("chunked prefill requires a prompt")?;
        Ok((output, hidden))
    }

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
        base: Prefilled<'ctx>,
        prompt: &[u32],
        depth: usize,
        output_tokens: usize,
        stop: &[u32],
    ) -> Result<Speculated> {
        let mut draft = resident_mtp::Session::new(self.context, self.config)?;
        self.context.synchronize()?;
        let start = Instant::now();
        let shifted = resident_speculation::shifted_prompt(prompt, base.pending);
        // One serial draft forward is bounded by the session row limit (2048);
        // longer prompts take the batched path, token-identical at 512 rows.
        let mode = match draft_prefill::mode()? {
            draft_prefill::Mode::Serial if prompt.len() > SERIAL_DRAFT_ROWS => {
                draft_prefill::Mode::Batched
            }
            mode => mode,
        };
        let cache = match (mode, &self.draft) {
            (draft_prefill::Mode::Batched, Draft::Native(_)) => {
                let prefilled = self.draft_prefill_batched(&base.hidden, &shifted, &mut draft)?;
                DraftCache {
                    token: prefilled.token,
                    last_hidden: prefilled.last_hidden,
                }
            }
            (draft_prefill::Mode::Serial, _) | (draft_prefill::Mode::Batched, Draft::Legacy(_)) => {
                let normalized = self.draft.target_hidden(
                    self.context,
                    self.module,
                    &base.hidden,
                    prompt.len(),
                )?;
                let output = self.draft.forward(
                    self.context,
                    self.module,
                    &shifted,
                    &normalized,
                    &mut draft,
                )?;
                DraftCache {
                    token: output.token,
                    last_hidden: self.last_row(output.hidden, prompt.len())?,
                }
            }
        };
        ensure!(
            draft.cursor.past() == prompt.len(),
            "draft prefill cursor differs from the prompt"
        );
        let draft_prefill_seconds = seconds_since(start);
        // `base.hidden` stays owned by `base` until this function returns, so a whole-prompt
        // export above the pool's park cap is freed (a synchronizing cuMemFree) after both
        // timed intervals. Do not drop it before the decode timer stops.
        let mut state = State {
            target: base.target,
            draft,
            pending: base.pending,
            cache,
        };
        self.stream.enable_device_round(stop)?;
        let mut tokens = vec![base.pending];
        let mut stopped = stop.contains(&base.pending);
        let mut discarded_after_stop = 0;
        let mut rounds = Vec::new();
        let mut totals = Totals::default();
        let start = Instant::now();
        let looped = (|| -> Result<()> {
            while !stopped && tokens.len() < output_tokens {
                let count = accounting::proposal_count(depth, output_tokens - tokens.len());
                let round = if count == 0 {
                    self.final_step(&mut state)?
                } else {
                    self.round(&mut state, count)?
                };
                totals.record(&round)?;
                let (kept, discarded) = accounting::kept_until_stop(&round.emitted, stop);
                tokens.extend_from_slice(kept);
                stopped = kept.last().is_some_and(|token| stop.contains(token));
                discarded_after_stop = discarded;
                rounds.push(round);
            }
            Ok(())
        })();
        // A fold may still be running on the target state; drain before it can drop,
        // on success (inside the timed interval) and on error alike.
        super::super::complete(looped, self.stream.drain())?;
        let seconds = seconds_since(start);
        ensure!(
            tokens.len() == output_tokens || (stopped && tokens.len() < output_tokens),
            "speculative decode produced {} tokens for a {output_tokens}-token request",
            tokens.len()
        );
        Ok(Speculated {
            tokens,
            rounds,
            totals,
            draft_prefill_seconds,
            seconds,
            target_past: state.target.cursor.past(),
            draft_past: state.draft.cursor.past(),
            stopped,
            discarded_after_stop,
        })
    }

    fn round(&self, state: &mut State<'ctx>, count: usize) -> Result<Round> {
        let base_past = state.target.cursor.past();
        ensure!(
            state.draft.cursor.past() == base_past,
            "target and draft cursors differ before drafting"
        );
        let mut phase = PhaseSeconds::default();
        let start = Instant::now();
        let proposals = self.propose(state, count)?;
        phase.draft = seconds_since(start);

        let mut inputs = Vec::with_capacity(count + 1);
        inputs.push(state.pending);
        inputs.extend_from_slice(&proposals);
        let start = Instant::now();
        let (verify_past, verify_tokens, accepted, correction) =
            if self.stream.device_round_enabled() {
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
        ensure!(
            base_past.checked_add(inputs.len()) == Some(verify_past),
            "verify forward advanced the cursor unexpectedly"
        );

        let fold_rows = if accepted == count {
            0
        } else {
            let start = Instant::now();
            // SAFETY: `state.target` lives until `speculate` drains the stream after the
            // loop; only this StreamForward's stream touches its state (draft work uses
            // the draft session, and every later target forward is stream-ordered).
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

        let emitted = resident_speculation::teacher_tokens(&proposals[..accepted], correction);
        let start = Instant::now();
        self.teach(state, &emitted)?;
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
    fn propose(&self, state: &mut State<'ctx>, count: usize) -> Result<Vec<u32>> {
        let steps = count.saturating_sub(1);
        match self.draft.token_chain(self.context, steps)? {
            Some(chain) => self.propose_chained(state, &chain, steps),
            None => self.propose_host(state, count),
        }
    }

    /// Host chain: each step reads its proposal back before the next is embedded.
    fn propose_host(&self, state: &mut State<'ctx>, count: usize) -> Result<Vec<u32>> {
        let base = state.draft.cursor.past();
        let mut proposals = Vec::with_capacity(count);
        proposals.push(state.cache.token);
        let mut previous: Option<Buffer<'ctx>> = None;
        while proposals.len() < count {
            let hidden = previous.as_ref().unwrap_or(&state.cache.last_hidden);
            let token = *proposals.last().context("draft proposals are empty")?;
            let output = self.draft.forward(
                self.context,
                self.module,
                &[token],
                hidden,
                &mut state.draft,
            )?;
            proposals.push(output.token);
            previous = Some(output.hidden);
        }
        state.draft.cursor.rewind(base)?;
        Ok(proposals)
    }

    /// Device chain: step `k` embeds slot `k - 1` (step 0 the cached proposal), and
    /// the `steps` drafted proposals come back in one download after the last step.
    /// On error the context is drained before the chain's slots can be released.
    fn propose_chained(
        &self,
        state: &mut State<'ctx>,
        chain: &TokenChain<'ctx>,
        steps: usize,
    ) -> Result<Vec<u32>> {
        let base = state.draft.cursor.past();
        let first_token = state.cache.token;
        let drafted = (|| -> Result<Vec<u32>> {
            let mut previous: Option<Buffer<'ctx>> = None;
            for step in 0..steps {
                let hidden = previous.as_ref().unwrap_or(&state.cache.last_hidden);
                let (output, _past) = self.draft.forward_chained(
                    self.context,
                    self.module,
                    hidden,
                    &mut state.draft,
                    ChainStep {
                        chain,
                        step,
                        first_token,
                    },
                )?;
                previous = Some(output);
            }
            self.draft.read_chain(chain, steps)
        })();
        let drafted = match drafted {
            Ok(drafted) => drafted,
            Err(error) => {
                let drain = self.context.synchronize();
                return Err(error.context(format!(
                    "device token chain failed; synchronized drain: {drain:?}"
                )));
            }
        };
        state.draft.cursor.rewind(base)?;
        let mut proposals = Vec::with_capacity(steps + 1);
        proposals.push(first_token);
        proposals.extend(drafted);
        Ok(proposals)
    }

    /// Advance the draft over the accepted rows using the target's raw final
    /// residual of those rows from the last recorded verify forward (rows are
    /// causal, and the fold writes neither `hidden` nor the export).
    fn teach(&self, state: &mut State<'ctx>, tokens: &[u32]) -> Result<()> {
        let rows = tokens.len();
        let raw = self.stream.verify_hidden(rows)?;
        let normalized = self
            .draft
            .target_hidden(self.context, self.module, raw, rows)?;
        let output = self.draft.forward(
            self.context,
            self.module,
            tokens,
            &normalized,
            &mut state.draft,
        )?;
        ensure!(
            output.past == state.target.cursor.past(),
            "draft cursor differs from the target after teaching"
        );
        state.cache = DraftCache {
            token: output.token,
            last_hidden: self.last_row(output.hidden, rows)?,
        };
        Ok(())
    }

    /// One token owed: an ordinary M=1 decode, no proposals, draft left untaught.
    fn final_step(&self, state: &mut State<'ctx>) -> Result<Round> {
        let base_past = state.target.cursor.past();
        let start = Instant::now();
        let token = self
            .stream
            .forward(&[state.pending], &mut state.target, false)?
            .token;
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
        rows.checked_sub(1).context("draft hidden has no rows")?;
        resident_speculation::last_hidden_row(
            self.context,
            hidden,
            rows,
            self.stream.hidden_width(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{export_offset, prefill_chunks};

    const MAX_ROWS: usize = 2_048;
    const ROW_BYTES: usize = 5_120 * 2;

    /// Each chunk's in-place export starts where the previous one ended and the
    /// last ends at the whole-prompt extent.
    fn assert_exports_tile(rows: usize, expected: &[(usize, usize)]) {
        let chunks: Vec<_> = prefill_chunks(rows, MAX_ROWS).collect();
        assert_eq!(chunks.first(), expected.first(), "{rows}");
        assert_eq!(chunks.last(), expected.last(), "{rows}");
        let mut next = 0;
        for &(first, count) in &chunks {
            assert!((1..=MAX_ROWS).contains(&count), "{rows}");
            assert_eq!(export_offset(first, ROW_BYTES).unwrap(), next, "{rows}");
            next += count * ROW_BYTES;
        }
        assert_eq!(next, rows * ROW_BYTES, "{rows}");
    }

    #[test]
    fn chunk_exports_tile_the_prompt_at_boundaries() {
        assert_exports_tile(2_047, &[(0, 2_047)]);
        assert_exports_tile(2_048, &[(0, 2_048)]);
        assert_exports_tile(2_049, &[(0, 2_048), (2_048, 1)]);
        assert_exports_tile(32_767, &[(0, 2_048), (30_720, 2_047)]);
        assert_eq!(prefill_chunks(2_049, MAX_ROWS).count(), 2);
        assert_eq!(prefill_chunks(32_767, MAX_ROWS).count(), 16);
        assert_eq!(prefill_chunks(32_768, MAX_ROWS).count(), 16);
    }

    #[test]
    fn chunks_match_slice_chunks() {
        for rows in [1, 5, 2_047, 2_048, 2_049, 4_096, 32_767] {
            let prompt: Vec<u32> = (0_u32..).take(rows).collect();
            let sliced: Vec<_> = prompt.chunks(MAX_ROWS).collect();
            let ranged: Vec<_> = prefill_chunks(rows, MAX_ROWS)
                .map(|(first, count)| &prompt[first..first + count])
                .collect();
            assert_eq!(sliced, ranged, "{rows}");
        }
    }

    #[test]
    fn export_offset_rejects_overflow() {
        assert_eq!(export_offset(2_048, ROW_BYTES).unwrap(), 2_048 * ROW_BYTES);
        assert!(export_offset(usize::MAX, ROW_BYTES).is_err());
    }
}
