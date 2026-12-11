//! Grace deadline for [`super::gather_workers_incremental`]: how long the
//! gather loop keeps collecting once enough qualifying answers are in.

use std::time::Duration;

/// Cap on how long collection-only grace (`grace_finalizes == false`) extends
/// past the first qualifying answer when `first_answer_grace` is a wide
/// dispatch budget (10s on a private mesh). Preserves the 10s dispatch ceiling
/// on normal `<7s` private-mesh turns while guaranteeing
/// `min(first_answer_grace, 3s)` of peer collection after slower generations.
pub(super) const MAX_POST_ANSWER_COLLECTION_GRACE: Duration = Duration::from_secs(3);

/// Time left before grace fires once armed. `since_qualified` is the time since
/// the first qualifying answer, `None` while grace isn't eligible. Finalizing
/// grace counts from dispatch only; collection-only grace also keeps a capped
/// post-first-answer floor so a slow first draft doesn't close the window at 0ms.
pub(super) fn armed_grace_remaining(
    first_answer_grace: Duration,
    since_dispatch: Duration,
    since_qualified: Option<Duration>,
    grace_finalizes: bool,
) -> Duration {
    let Some(since_qualified) = since_qualified else {
        return first_answer_grace;
    };
    let dispatch_remaining = first_answer_grace.saturating_sub(since_dispatch);
    if grace_finalizes {
        return dispatch_remaining;
    }
    let post_answer_floor = first_answer_grace
        .min(MAX_POST_ANSWER_COLLECTION_GRACE)
        .saturating_sub(since_qualified);
    dispatch_remaining.max(post_answer_floor)
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ms(millis: u64) -> Duration {
        Duration::from_millis(millis)
    }

    /// Remaining grace when the first qualifying answer landed at `qualified`
    /// and the loop is now at `now`, both measured from dispatch.
    fn remaining(grace: Duration, qualified: Duration, now: Duration, finalizes: bool) -> Duration {
        armed_grace_remaining(grace, now, Some(now.saturating_sub(qualified)), finalizes)
    }

    #[test]
    fn not_yet_eligible_reports_the_full_window() {
        for finalizes in [false, true] {
            assert_eq!(
                armed_grace_remaining(ms(1_500), ms(4_000), None, finalizes),
                ms(1_500),
                "finalizes={finalizes}"
            );
        }
    }

    #[test]
    fn finalizing_grace_counts_from_dispatch_only() {
        // A tool proposal landing past the window ships at once.
        assert_eq!(
            remaining(ms(1_500), ms(4_000), ms(4_000), true),
            Duration::ZERO
        );
        assert_eq!(remaining(ms(1_500), ms(500), ms(500), true), ms(1_000));
    }

    #[test]
    fn public_mesh_slow_first_answer_keeps_full_grace_for_peers() {
        // `1.5s` public profile, first draft at 4s: peers get the full 1.5s.
        assert_eq!(remaining(ms(1_500), ms(4_000), ms(4_000), false), ms(1_500));
        assert_eq!(remaining(ms(1_500), ms(4_000), ms(5_000), false), ms(500));
        assert_eq!(
            remaining(ms(1_500), ms(4_000), ms(5_500), false),
            Duration::ZERO
        );
    }

    #[test]
    fn private_mesh_fast_turn_keeps_the_dispatch_window() {
        // `10s` private profile, first draft at 2s: the 10s-from-dispatch cut-off
        // governs, not 2s + 3s.
        assert_eq!(
            remaining(ms(10_000), ms(2_000), ms(2_000), false),
            ms(8_000)
        );
        assert_eq!(
            remaining(ms(10_000), ms(2_000), ms(9_000), false),
            ms(1_000)
        );
    }

    #[test]
    fn private_mesh_slow_turn_floor_is_capped_at_three_seconds() {
        assert_eq!(
            remaining(ms(10_000), ms(9_000), ms(9_000), false),
            ms(3_000)
        );
        assert_eq!(
            remaining(ms(10_000), ms(12_000), ms(12_000), false),
            ms(3_000)
        );
        assert_eq!(
            remaining(ms(10_000), ms(12_000), ms(14_500), false),
            ms(500)
        );
    }

    /// Sweeps grace widths, first-answer times and loop times against the
    /// deadline the change promises: collection ends at
    /// `max(grace, qualified + min(grace, 3s))` from dispatch, finalizing grace
    /// at `grace`, and collection never ends before finalizing grace would.
    #[test]
    fn deadline_matches_the_promised_bound_across_a_sweep() {
        const STEP_MS: usize = 50;
        for grace in [ms(50), ms(600), ms(1_500), ms(3_000), ms(4_500), ms(10_000)] {
            let floor = grace.min(MAX_POST_ANSWER_COLLECTION_GRACE);
            for qualified_ms in (0..=15_000).step_by(STEP_MS) {
                let qualified = ms(qualified_ms);
                let collection_deadline = grace.max(qualified + floor);
                let mut previous = Duration::MAX;
                for now in (qualified_ms..=20_000).step_by(STEP_MS).map(ms) {
                    let collect = remaining(grace, qualified, now, false);
                    let finalize = remaining(grace, qualified, now, true);
                    let ctx = format!("grace={grace:?} qualified={qualified:?} now={now:?}");
                    assert_eq!(collect, collection_deadline.saturating_sub(now), "{ctx}");
                    assert_eq!(finalize, grace.saturating_sub(now), "{ctx}");
                    assert!(collect >= finalize, "{ctx}");
                    assert!(collect <= floor.max(grace.saturating_sub(now)), "{ctx}");
                    assert!(collect <= previous, "remaining grew: {ctx}");
                    previous = collect;
                }
            }
        }
    }
}
