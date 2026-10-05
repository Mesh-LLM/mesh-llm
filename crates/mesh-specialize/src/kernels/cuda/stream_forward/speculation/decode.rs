//! Reference greedy decode and the native MTP speculative loop on one stream target.
//!
//! Target state: every round snapshots GDN state, verifies `[pending, d1..dk]`
//! in one multi-row forward, and on a partial accept `a < k` restores GDN,
//! rewinds the cursor and replays `[pending, d1..da]` so the committed state is
//! the accepted prefix's. Draft state: recursive proposals run on the draft
//! session itself and its cursor is rewound afterwards (its state is K/V only,
//! so rows past the cursor are never read); the accepted rows are then taught
//! with the target's raw final residual of those rows.

use super::accounting::{self, PhaseSeconds, Round, Totals};
use crate::kernels::{
    DecoderConfig,
    cuda::{
        driver::{Buffer, Context, Module},
        resident_model::Session,
        resident_mtp,
        resident_speculation::{self, Draft},
        stream_forward::{StreamForward, gdn_snapshot::GdnSnapshot},
    },
};
use anyhow::{Context as _, Result, ensure};
use std::time::Instant;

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
    snapshot: GdnSnapshot<'ctx>,
}

fn seconds_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

impl<'ctx> Engines<'_, '_, '_, '_, 'ctx> {
    pub(super) fn prefill(&self, prompt: &[u32]) -> Result<Prefilled<'ctx>> {
        let mut target = Session::new(self.context, self.config)?;
        self.context.synchronize()?;
        let start = Instant::now();
        let output = self.stream.forward(prompt, &mut target, false)?;
        let hidden = self.stream.export_hidden(0, prompt.len())?;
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

    /// Ordinary greedy decode: one M=1 stream forward per generated token.
    pub(super) fn reference(
        &self,
        mut session: Session<'_>,
        pending: u32,
        output_tokens: usize,
    ) -> Result<Decoded> {
        let mut tokens = Vec::with_capacity(output_tokens);
        tokens.push(pending);
        self.context.synchronize()?;
        let start = Instant::now();
        while tokens.len() < output_tokens {
            let input = *tokens.last().context("reference decode lost its tokens")?;
            tokens.push(self.stream.forward(&[input], &mut session, false)?.token);
        }
        Ok(Decoded {
            tokens,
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
    ) -> Result<Speculated> {
        let mut draft = resident_mtp::Session::new(self.context, self.config)?;
        let snapshot = GdnSnapshot::new(self.context, &base.target)?;
        self.context.synchronize()?;
        let start = Instant::now();
        let normalized =
            self.draft
                .target_hidden(self.context, self.module, &base.hidden, prompt.len())?;
        let shifted = resident_speculation::shifted_prompt(prompt, base.pending);
        let output = self.draft.forward(
            self.context,
            self.module,
            &shifted,
            &normalized,
            &mut draft,
        )?;
        ensure!(
            output.past == prompt.len(),
            "draft prefill cursor differs from the prompt"
        );
        let cache = DraftCache {
            token: output.token,
            last_hidden: self.last_row(&output.hidden, prompt.len())?,
        };
        let draft_prefill_seconds = seconds_since(start);
        let mut state = State {
            target: base.target,
            draft,
            pending: base.pending,
            cache,
            snapshot,
        };
        let mut tokens = vec![base.pending];
        let mut rounds = Vec::new();
        let mut totals = Totals::default();
        let start = Instant::now();
        while tokens.len() < output_tokens {
            let count = accounting::proposal_count(depth, output_tokens - tokens.len());
            let round = if count == 0 {
                self.final_step(&mut state)?
            } else {
                self.round(&mut state, count)?
            };
            totals.record(&round)?;
            tokens.extend_from_slice(&round.emitted);
            rounds.push(round);
        }
        let seconds = seconds_since(start);
        ensure!(
            tokens.len() == output_tokens,
            "speculative decode overshot the requested output"
        );
        Ok(Speculated {
            tokens,
            rounds,
            totals,
            draft_prefill_seconds,
            seconds,
            target_past: state.target.cursor.past(),
            draft_past: state.draft.cursor.past(),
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

        let start = Instant::now();
        state.snapshot.capture(&state.target)?;
        phase.snapshot = seconds_since(start);

        let mut inputs = Vec::with_capacity(count + 1);
        inputs.push(state.pending);
        inputs.extend_from_slice(&proposals);
        let start = Instant::now();
        let verify = self.stream.forward_verify(&inputs, &mut state.target)?;
        phase.verify = seconds_since(start);
        ensure!(
            base_past.checked_add(inputs.len()) == Some(verify.past),
            "verify forward advanced the cursor unexpectedly"
        );
        let accepted = resident_speculation::longest_accepted_prefix(&proposals, &verify.tokens)?;
        let correction = verify.tokens[accepted];

        let (replay_rows, replay_token_mismatches) = if accepted == count {
            (0, 0)
        } else {
            let start = Instant::now();
            state.snapshot.restore(&mut state.target)?;
            state.target.cursor.rewind(base_past)?;
            let replayed = self.replay(&inputs[..=accepted], &mut state.target)?;
            phase.replay = seconds_since(start);
            let mismatches = replayed
                .iter()
                .zip(&verify.tokens)
                .filter(|(replay, verified)| replay != verified)
                .count();
            (accepted + 1, mismatches)
        };

        let emitted = resident_speculation::teacher_tokens(&proposals[..accepted], correction);
        let start = Instant::now();
        self.teach(state, &emitted)?;
        phase.teacher = seconds_since(start);
        state.pending = correction;
        Ok(Round {
            base_past,
            proposals,
            verify_tokens: verify.tokens,
            accepted,
            emitted,
            replay_rows,
            replay_token_mismatches,
            phase_seconds: phase,
        })
    }

    /// `count` proposals: the cached one, then recursive draft steps fed by the
    /// draft's own output hidden. The draft cursor returns to the round base.
    fn propose(&self, state: &mut State<'ctx>, count: usize) -> Result<Vec<u32>> {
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

    /// Replay the accepted prefix: M=1 through `forward`, otherwise one verify forward.
    fn replay(&self, tokens: &[u32], session: &mut Session<'_>) -> Result<Vec<u32>> {
        if let [token] = tokens {
            return Ok(vec![self.stream.forward(&[*token], session, false)?.token]);
        }
        Ok(self.stream.forward_verify(tokens, session)?.tokens)
    }

    /// Advance the draft over the accepted rows using the target's raw final
    /// residual of those rows from the last completed (verify or replay) forward.
    fn teach(&self, state: &mut State<'ctx>, tokens: &[u32]) -> Result<()> {
        let rows = tokens.len();
        let raw = self.stream.export_hidden(0, rows)?;
        let normalized = self
            .draft
            .target_hidden(self.context, self.module, &raw, rows)?;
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
            last_hidden: self.last_row(&output.hidden, rows)?,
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
            replay_rows: 0,
            replay_token_mismatches: 0,
            phase_seconds: phase,
        })
    }

    fn last_row(&self, hidden: &Buffer<'_>, rows: usize) -> Result<Buffer<'ctx>> {
        let last = rows.checked_sub(1).context("draft hidden has no rows")?;
        resident_speculation::copy_hidden_rows(
            self.context,
            hidden,
            rows,
            last,
            1,
            self.stream.hidden_width(),
        )
    }
}
