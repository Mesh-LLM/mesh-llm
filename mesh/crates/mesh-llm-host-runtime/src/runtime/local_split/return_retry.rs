//! Backoff for a split relaunch the runtime loop declined.
//!
//! A peer can pass planning and still fail its stage load every time. Each
//! relaunch attempt stops the local runtime first, so retrying the same plan
//! on every health tick would interrupt local service again and again. A
//! declined plan is retried only after a delay that doubles on each decline;
//! a plan on a different set of nodes, a membership change that may fix the
//! failure, is tried at once.

use std::time::{Duration, Instant};

const FIRST_DELAY: Duration = Duration::from_secs(30);
const MAX_DELAY: Duration = Duration::from_secs(300);

#[derive(Debug)]
pub(super) struct ReturnRetryGate<K> {
    declined: Option<DeclinedPlan<K>>,
}

// Not derived: a derive would require `K: Default`, which node ids are not.
impl<K> Default for ReturnRetryGate<K> {
    fn default() -> Self {
        Self { declined: None }
    }
}

#[derive(Debug)]
struct DeclinedPlan<K> {
    stage_nodes: Vec<K>,
    retry_at: Instant,
    delay: Duration,
}

impl<K: PartialEq> ReturnRetryGate<K> {
    /// Whether a relaunch onto `stage_nodes` may be requested at `now`.
    pub(super) fn allows(&self, stage_nodes: &[K], now: Instant) -> bool {
        match &self.declined {
            Some(declined) if declined.stage_nodes.as_slice() == stage_nodes => {
                now >= declined.retry_at
            }
            _ => true,
        }
    }

    /// Records that the relaunch onto `stage_nodes` was declined at `now`.
    pub(super) fn record_decline(&mut self, stage_nodes: Vec<K>, now: Instant) {
        let delay = match &self.declined {
            Some(declined) if declined.stage_nodes == stage_nodes => {
                (declined.delay * 2).min(MAX_DELAY)
            }
            _ => FIRST_DELAY,
        };
        self.declined = Some(DeclinedPlan {
            stage_nodes,
            retry_at: now + delay,
            delay,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_declined_plan_waits_before_it_is_tried_again() {
        let start = Instant::now();
        let mut gate = ReturnRetryGate::default();
        assert!(gate.allows(&[1u8, 2], start));

        gate.record_decline(vec![1, 2], start);
        assert!(!gate.allows(&[1, 2], start + Duration::from_secs(29)));
        assert!(gate.allows(&[1, 2], start + FIRST_DELAY));
    }

    #[test]
    fn repeated_declines_back_off_up_to_the_cap() {
        let start = Instant::now();
        let mut gate = ReturnRetryGate::default();
        gate.record_decline(vec![1u8, 2], start);
        gate.record_decline(vec![1, 2], start);
        assert!(!gate.allows(&[1, 2], start + Duration::from_secs(59)));
        assert!(gate.allows(&[1, 2], start + Duration::from_secs(60)));

        for _ in 0..10 {
            gate.record_decline(vec![1, 2], start);
        }
        assert!(gate.allows(&[1, 2], start + MAX_DELAY));
    }

    #[test]
    fn a_plan_on_other_nodes_is_tried_at_once() {
        let start = Instant::now();
        let mut gate = ReturnRetryGate::default();
        gate.record_decline(vec![1u8, 2], start);
        assert!(gate.allows(&[1, 3], start));

        // A decline of the new plan starts its own backoff from the first delay.
        gate.record_decline(vec![1, 3], start);
        assert!(gate.allows(&[1, 3], start + FIRST_DELAY));
    }
}
