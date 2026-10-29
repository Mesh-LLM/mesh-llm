//! Pure round bookkeeping for the stream speculative loop.

use anyhow::{Context as _, Result, ensure};
use serde::Serialize;

/// Proposals for a round: at most `depth`, and always one fewer than the
/// tokens still owed, so the bonus target token never overshoots the output.
pub(super) fn proposal_count(depth: usize, remaining: usize) -> usize {
    depth.min(remaining.saturating_sub(1))
}

/// Emitted tokens kept from a round under a stop set: up to and including the
/// first stop token, plus how many trailing emitted tokens were discarded.
pub(super) fn kept_until_stop<'t>(emitted: &'t [u32], stop: &[u32]) -> (&'t [u32], usize) {
    match emitted.iter().position(|token| stop.contains(token)) {
        Some(index) => (&emitted[..=index], emitted.len() - index - 1),
        None => (emitted, 0),
    }
}

/// First index where the two sequences differ, including a length difference.
pub(super) fn first_divergence(left: &[u32], right: &[u32]) -> Option<usize> {
    left.iter()
        .zip(right)
        .position(|(l, r)| l != r)
        .or_else(|| (left.len() != right.len()).then_some(left.len().min(right.len())))
}

/// Host-measured seconds per loop phase; each is a sum over rounds.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(in crate::kernels::cuda) struct PhaseSeconds {
    pub(super) draft: f64,
    pub(super) verify: f64,
    pub(super) fold: f64,
    pub(super) teacher: f64,
}

impl PhaseSeconds {
    fn accumulate(&mut self, other: &Self) {
        self.draft += other.draft;
        self.verify += other.verify;
        self.fold += other.fold;
        self.teacher += other.teacher;
    }
}

/// One completed speculative round.
#[derive(Clone, Debug, Serialize)]
pub(super) struct Round {
    pub(super) base_past: usize,
    pub(super) proposals: Vec<u32>,
    pub(super) verify_tokens: Vec<u32>,
    pub(super) accepted: usize,
    pub(super) emitted: Vec<u32>,
    /// Accepted rows folded into the pre-verify GDN state; 0 on a full accept.
    pub(super) fold_rows: usize,
    pub(super) phase_seconds: PhaseSeconds,
}

impl Round {
    /// Every accepted proposal equals its verify row and the bonus token is the
    /// verify row after the accepted prefix: the emitted tokens are the verify
    /// forward's own argmax chain.
    pub(super) fn verify_chain_equal(&self) -> bool {
        let accepted = self.accepted;
        self.verify_tokens.len() > accepted
            && self.emitted.len() == accepted + 1
            && self.emitted == self.verify_tokens[..=accepted]
            && self.proposals.len() >= accepted
            && self.proposals[..accepted] == self.verify_tokens[..accepted]
    }
}

/// Totals over every round of one speculative decode.
#[derive(Debug, Default)]
pub(super) struct Totals {
    pub(super) rounds: usize,
    pub(super) drafted: usize,
    pub(super) accepted: usize,
    pub(super) all_accepted_rounds: usize,
    pub(super) verify_rows: usize,
    pub(super) fold_rows: usize,
    pub(super) chain_mismatched_rounds: usize,
    pub(super) phase_seconds: PhaseSeconds,
}

impl Totals {
    pub(super) fn record(&mut self, round: &Round) -> Result<()> {
        let drafted = round.proposals.len();
        ensure!(
            round.accepted <= drafted && round.emitted.len() == round.accepted + 1,
            "speculative round accounting is inconsistent"
        );
        let add = |total: usize, amount: usize| {
            total
                .checked_add(amount)
                .context("speculation counter overflows usize")
        };
        self.rounds = add(self.rounds, 1)?;
        self.drafted = add(self.drafted, drafted)?;
        self.accepted = add(self.accepted, round.accepted)?;
        let full = usize::from(drafted > 0 && round.accepted == drafted);
        self.all_accepted_rounds = add(self.all_accepted_rounds, full)?;
        // A round without proposals still forwards the pending token once.
        self.verify_rows = add(self.verify_rows, drafted + 1)?;
        self.fold_rows = add(self.fold_rows, round.fold_rows)?;
        self.chain_mismatched_rounds = add(
            self.chain_mismatched_rounds,
            usize::from(!round.verify_chain_equal()),
        )?;
        self.phase_seconds.accumulate(&round.phase_seconds);
        Ok(())
    }

    /// Accepted proposals over drafted proposals; `None` before any proposal.
    pub(super) fn acceptance_rate(&self) -> Option<f64> {
        ratio(self.accepted, self.drafted)
    }

    /// Accepted per-round counts in round order.
    pub(super) fn accepted_counts(rounds: &[Round]) -> Vec<usize> {
        rounds.iter().map(|round| round.accepted).collect()
    }
}

/// `numerator / denominator` without numeric casts; `None` when the denominator is 0.
pub(super) fn ratio(numerator: usize, denominator: usize) -> Option<f64> {
    let numerator = u32::try_from(numerator).ok()?;
    let denominator = u32::try_from(denominator).ok().filter(|&d| d > 0)?;
    Some(f64::from(numerator) / f64::from(denominator))
}

/// Tokens per second over a positive interval.
pub(super) fn per_second(tokens: usize, seconds: f64) -> Option<f64> {
    let tokens = u32::try_from(tokens).ok()?;
    (seconds > 0.0).then_some(f64::from(tokens) / seconds)
}

#[cfg(test)]
mod tests {
    use super::{
        PhaseSeconds, Round, Totals, first_divergence, kept_until_stop, per_second, proposal_count,
        ratio,
    };

    #[test]
    fn stop_keeps_the_first_stop_token_and_discards_the_rest() {
        assert_eq!(kept_until_stop(&[1, 2, 3], &[]), (&[1, 2, 3][..], 0));
        assert_eq!(kept_until_stop(&[1, 2, 3], &[9]), (&[1, 2, 3][..], 0));
        assert_eq!(kept_until_stop(&[1, 9, 3, 9], &[9, 8]), (&[1, 9][..], 2));
        assert_eq!(kept_until_stop(&[8], &[9, 8]), (&[8][..], 0));
    }

    fn round(proposals: &[u32], accepted: usize, fold_rows: usize) -> Round {
        let mut emitted = proposals[..accepted].to_vec();
        emitted.push(99);
        Round {
            base_past: 0,
            proposals: proposals.to_vec(),
            verify_tokens: emitted.clone(),
            accepted,
            emitted,
            fold_rows,
            phase_seconds: PhaseSeconds {
                draft: 1.0,
                ..PhaseSeconds::default()
            },
        }
    }

    #[test]
    fn proposals_stop_one_short_of_the_remaining_output() {
        assert_eq!(proposal_count(4, 10), 4);
        assert_eq!(proposal_count(4, 3), 2);
        assert_eq!(proposal_count(1, 2), 1);
        assert_eq!(proposal_count(4, 1), 0);
        assert_eq!(proposal_count(4, 0), 0);
    }

    #[test]
    fn divergence_reports_first_differing_index_or_length_mismatch() {
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 5, 3]), Some(1));
        assert_eq!(first_divergence(&[1, 2], &[1, 2, 3]), Some(2));
    }

    #[test]
    fn totals_sum_partial_full_and_final_rounds() {
        let rounds = [
            round(&[4, 5, 6, 7], 1, 2),
            round(&[8, 9, 1, 2], 4, 0),
            round(&[], 0, 0),
        ];
        let mut totals = Totals::default();
        for round in &rounds {
            totals.record(round).unwrap();
        }
        assert_eq!(totals.rounds, 3);
        assert_eq!(totals.drafted, 8);
        assert_eq!(totals.accepted, 5);
        assert_eq!(totals.all_accepted_rounds, 1);
        assert_eq!(totals.verify_rows, 11);
        assert_eq!(totals.fold_rows, 2);
        assert_eq!(totals.chain_mismatched_rounds, 0);
        assert_eq!(totals.acceptance_rate(), Some(0.625));
        assert_eq!(totals.phase_seconds.draft, 3.0);
        assert_eq!(Totals::accepted_counts(&rounds), [1, 4, 0]);
    }

    #[test]
    fn chain_requires_verify_rows_to_equal_accepted_proposals_and_bonus() {
        let good = round(&[4, 5, 6], 2, 3);
        assert!(good.verify_chain_equal());
        let mut wrong_row = good.clone();
        wrong_row.verify_tokens[1] = 8;
        assert!(!wrong_row.verify_chain_equal());
        let mut wrong_bonus = good.clone();
        wrong_bonus.emitted[2] = 7;
        assert!(!wrong_bonus.verify_chain_equal());
        let mut short = good;
        short.verify_tokens.truncate(2);
        assert!(!short.verify_chain_equal());
        let mut totals = Totals::default();
        totals.record(&wrong_row).unwrap();
        assert_eq!(totals.chain_mismatched_rounds, 1);
    }

    #[test]
    fn inconsistent_round_is_rejected() {
        let mut bad = round(&[4, 5], 1, 2);
        bad.accepted = 3;
        assert!(Totals::default().record(&bad).is_err());
    }

    #[test]
    fn ratios_reject_empty_denominators_and_intervals() {
        assert_eq!(ratio(1, 4), Some(0.25));
        assert_eq!(ratio(0, 0), None);
        assert_eq!(per_second(10, 2.0), Some(5.0));
        assert_eq!(per_second(10, 0.0), None);
    }

    #[test]
    fn committed_tails_count_retained_teacher_tokens_for_each_acceptance() {
        use crate::kernels::{
            committed_output_timing::CommittedOutputTiming,
            cuda::resident_speculation::teacher_tokens,
        };
        use std::time::{Duration, Instant};

        for limit in 2..=6 {
            let count = proposal_count(4, limit - 1);
            for accepted in 0..=count {
                let proposals = [4, 5, 6, 7];
                let emitted = teacher_tokens(&proposals[..accepted], 99);
                let mut completed = round(&proposals[..count], accepted, 0);
                completed.emitted = emitted;
                let mut totals = Totals::default();
                let mut timing = CommittedOutputTiming::default();
                let at = Instant::now();
                timing.record_commit(1, at);

                totals.record(&completed).unwrap();
                let (kept, discarded) = kept_until_stop(&completed.emitted, &[]);
                timing.record_commit(kept.len(), at + Duration::from_millis(30));
                let report = timing.report();

                assert_eq!(count, (limit - 2).min(4));
                assert_eq!(report.output_tokens, accepted + 2);
                assert!(report.output_tokens <= limit);
                assert_eq!(report.commit_groups, totals.rounds + 1);
                assert_eq!(discarded, 0);
            }
        }
    }

    #[test]
    fn committed_group_keeps_mid_group_eos_but_not_discarded_tokens() {
        use crate::kernels::{
            committed_output_timing::CommittedOutputTiming,
            cuda::resident_speculation::teacher_tokens,
        };
        use std::time::{Duration, Instant};
        let emitted = teacher_tokens(&[4, 9, 6], 99);
        let mut timing = CommittedOutputTiming::default();
        let at = Instant::now();
        timing.record_commit(1, at);

        let (kept, discarded) = kept_until_stop(&emitted, &[9]);
        timing.record_commit(kept.len(), at + Duration::from_millis(10));
        let report = timing.report();

        assert_eq!(kept, [4, 9]);
        assert_eq!(discarded, 2);
        assert_eq!((report.output_tokens, report.commit_groups), (3, 2));
    }

    #[test]
    fn pending_eos_commits_one_token_without_a_round() {
        use crate::kernels::committed_output_timing::CommittedOutputTiming;
        use std::time::Instant;
        let pending = 9;
        let stop = [9];
        let mut timing = CommittedOutputTiming::default();
        timing.record_commit(1, Instant::now());

        let stopped = stop.contains(&pending);
        let report = timing.report();

        assert!(stopped);
        assert_eq!((report.output_tokens, report.commit_groups), (1, 1));
        assert_eq!(report.wall_seconds, Some(0.0));
        assert_eq!(report.tokens_per_second, None);
    }
}
