//! Continuous wall interval between the first and last retained output commits.

use serde::Serialize;
use std::time::Instant;

#[derive(Default)]
pub(crate) struct CommittedOutputTiming {
    first: Option<Instant>,
    last: Option<Instant>,
    output_tokens: usize,
    commit_groups: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct CommittedOutputTimingReport {
    pub(crate) contract: &'static str,
    pub(crate) wall_seconds: Option<f64>,
    pub(crate) output_tokens: usize,
    pub(crate) commit_groups: usize,
    pub(crate) tokens_per_second: Option<f64>,
}

impl CommittedOutputTiming {
    pub(crate) fn record_commit(&mut self, count: usize, at: Instant) {
        if count == 0 {
            return;
        }
        self.first.get_or_insert(at);
        self.last = Some(at);
        self.output_tokens += count;
        self.commit_groups += 1;
    }

    pub(crate) fn report(&self) -> CommittedOutputTimingReport {
        let wall_seconds = self
            .first
            .zip(self.last)
            .map(|(first, last)| last.duration_since(first).as_secs_f64());
        let tokens_per_second = wall_seconds
            .filter(|&seconds| seconds > 0.0 && self.output_tokens >= 2)
            .and_then(|seconds| {
                u32::try_from(self.output_tokens - 1)
                    .ok()
                    .map(|intervals| f64::from(intervals) / seconds)
            });
        CommittedOutputTimingReport {
            contract: "accepted-output-commit-wall-v1",
            wall_seconds,
            output_tokens: self.output_tokens,
            commit_groups: self.commit_groups,
            tokens_per_second,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CommittedOutputTiming;
    use std::time::{Duration, Instant};

    #[test]
    fn empty_report_has_no_interval() {
        let timing = CommittedOutputTiming::default();

        let report = serde_json::to_value(timing.report()).unwrap();

        assert_eq!(report["contract"], "accepted-output-commit-wall-v1");
        assert!(report["wall_seconds"].is_null());
        assert!(report["tokens_per_second"].is_null());
        assert_eq!(report["output_tokens"], 0);
        assert_eq!(report["commit_groups"], 0);
    }

    #[test]
    fn singleton_has_zero_wall_and_no_rate() {
        let mut timing = CommittedOutputTiming::default();
        timing.record_commit(1, Instant::now());

        let report = timing.report();

        assert_eq!(report.wall_seconds, Some(0.0));
        assert_eq!(report.tokens_per_second, None);
        assert_eq!((report.output_tokens, report.commit_groups), (1, 1));
    }

    #[test]
    fn simultaneous_commits_have_no_rate() {
        let mut timing = CommittedOutputTiming::default();
        let at = Instant::now();
        timing.record_commit(1, at);
        timing.record_commit(3, at);

        let report = timing.report();

        assert_eq!(report.wall_seconds, Some(0.0));
        assert_eq!(report.tokens_per_second, None);
        assert_eq!((report.output_tokens, report.commit_groups), (4, 2));
    }

    #[test]
    fn grouped_commits_count_tokens_not_groups_for_rate() {
        let mut timing = CommittedOutputTiming::default();
        let at = Instant::now();
        timing.record_commit(1, at);
        timing.record_commit(3, at + Duration::from_millis(10));
        timing.record_commit(1, at + Duration::from_millis(30));

        let report = timing.report();

        assert_eq!((report.output_tokens, report.commit_groups), (5, 3));
        assert!((report.wall_seconds.unwrap() - 0.030).abs() < 1e-12);
        assert!((report.tokens_per_second.unwrap() - 4.0 / 0.030).abs() < 1e-12);
    }

    #[test]
    fn empty_groups_do_not_start_or_extend_the_interval() {
        let mut timing = CommittedOutputTiming::default();
        let at = Instant::now();
        timing.record_commit(0, at);
        timing.record_commit(1, at + Duration::from_millis(10));
        timing.record_commit(1, at + Duration::from_millis(30));
        timing.record_commit(0, at + Duration::from_secs(9));

        let report = timing.report();

        assert_eq!((report.output_tokens, report.commit_groups), (2, 2));
        assert!((report.wall_seconds.unwrap() - 0.020).abs() < 1e-12);
    }

    #[test]
    fn reporting_never_advances_the_commit_endpoint() {
        let mut timing = CommittedOutputTiming::default();
        let at = Instant::now();
        timing.record_commit(1, at);
        timing.record_commit(1, at + Duration::from_millis(30));

        let first = timing.report();
        let second = timing.report();

        assert_eq!(first, second);
        assert!((second.wall_seconds.unwrap() - 0.030).abs() < 1e-12);
    }

    #[test]
    fn singleton_commits_have_one_group_per_plain_output() {
        let mut timing = CommittedOutputTiming::default();
        let at = Instant::now();
        for step in 0..5 {
            timing.record_commit(1, at + Duration::from_millis(step * 10));
        }

        let report = timing.report();

        assert_eq!((report.output_tokens, report.commit_groups), (5, 5));
        assert!((report.tokens_per_second.unwrap() - 100.0).abs() < 1e-12);
    }
}
