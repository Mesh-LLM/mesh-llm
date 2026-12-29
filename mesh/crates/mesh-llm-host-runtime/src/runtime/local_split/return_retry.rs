//! How long the split's peers must hold before the next return to it.
//!
//! A return stops the local model, so a laptop that comes and goes, or a stage
//! that dies on every request, would take the model down on every pass. The
//! first return is immediate. The next one waits until the split has been
//! possible without a gap for [`FIRST_STAY`], then twice as long each time,
//! until a split holds for [`STEADY_SPLIT`].
//!
//! Every split start brings its own coordinator, so the model task owns this
//! state and each coordinator shares it. The relaunch reads it too: it plans
//! again, and must not end up with layers a peer would have to download.

use super::RuntimeSliceStagePlan;
use super::coordinator::split_peers_keep_their_layers;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use tokio::time::Instant;

const FIRST_STAY: Duration = Duration::from_secs(5 * 60);
const MAX_STAY: Duration = STEADY_SPLIT;
const STEADY_SPLIT: Duration = Duration::from_secs(60 * 60);

/// Clones share the same state.
#[derive(Clone, Debug, Default)]
pub(in crate::runtime) struct ReturnRetryGate {
    state: Arc<Mutex<ReturnState>>,
}

#[derive(Debug, Default)]
struct ReturnState {
    /// How long the split must be possible before the next return.
    stay: Duration,
    /// Since when it has been possible at every check.
    possible_since: Option<Instant>,
    /// The stages of the lost split, while a relaunch brings it back.
    returning_to: Option<Vec<RuntimeSliceStagePlan>>,
}

impl ReturnRetryGate {
    /// Whether a return may go ahead now, given whether the split is `possible`.
    pub(super) fn allows(&self, possible: bool) -> bool {
        let now = Instant::now();
        let mut state = self.state();
        state.possible_since = possible.then(|| state.possible_since.unwrap_or(now));
        state
            .possible_since
            .is_some_and(|since| now - since >= state.stay)
    }

    /// Records a return that was tried, whether or not the split started.
    /// Returns how long the next one waits.
    pub(super) fn record_return(&self) -> Duration {
        let mut state = self.state();
        state.stay = (state.stay * 2).clamp(FIRST_STAY, MAX_STAY);
        state.possible_since = None;
        state.stay
    }

    /// Records the loss of a split that had held for `held`.
    pub(super) fn record_loss(&self, held: Duration) {
        if held >= STEADY_SPLIT {
            *self.state() = ReturnState::default();
        }
    }

    /// Holds the relaunch about to start to the layers the nodes of the lost
    /// split `ran`, until [`Self::relaunch_settled`].
    pub(super) fn hold_relaunch_to(&self, ran: &[RuntimeSliceStagePlan]) {
        self.state().returning_to = Some(ran.to_vec());
    }

    /// Whether a split start may go ahead with `planned`. Always true unless it
    /// brings a lost split back.
    pub(super) fn relaunch_keeps_layers(
        &self,
        planned: &[RuntimeSliceStagePlan],
        local: iroh::EndpointId,
    ) -> bool {
        self.state()
            .returning_to
            .as_ref()
            .is_none_or(|ran| split_peers_keep_their_layers(ran, planned, local))
    }

    /// Frees the next split start, whatever became of the relaunch. When neither
    /// the split nor the local model came up, a split that downloads is better
    /// than an offline model.
    pub(in crate::runtime) fn relaunch_settled(&self) {
        self.state().returning_to = None;
    }

    fn state(&self) -> MutexGuard<'_, ReturnState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_id, stage};
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);
    const MINUTE: Duration = Duration::from_secs(60);

    #[tokio::test(start_paused = true)]
    async fn each_return_waits_twice_as_long_until_a_split_holds() {
        let gate = ReturnRetryGate::default();
        assert!(gate.allows(true), "the first return is immediate");
        for minutes in [5u32, 10, 20, 40, 60, 60] {
            let stay = minutes * MINUTE;
            assert_eq!(gate.record_return(), stay);
            gate.record_loss(STEADY_SPLIT - SECOND);
            assert!(!gate.allows(true));
            tokio::time::advance(stay - SECOND).await;
            assert!(!gate.allows(true));
            tokio::time::advance(SECOND).await;
            assert!(gate.allows(true));
        }
        gate.record_return();
        gate.record_loss(STEADY_SPLIT);
        assert!(gate.allows(true));
        assert_eq!(gate.record_return(), FIRST_STAY);
    }

    #[test]
    fn a_relaunch_keeps_its_layers_until_it_is_settled() {
        let gate = ReturnRetryGate::default();
        let relaunch = gate.clone();
        let ran = [stage(1, 0, 0, 20), stage(2, 1, 20, 40)];
        let another_peer = [stage(1, 0, 0, 20), stage(3, 1, 20, 40)];
        let keeps = |planned| relaunch.relaunch_keeps_layers(planned, make_id(1));

        assert!(keeps(&another_peer), "a first split start is free");
        gate.hold_relaunch_to(&ran);
        assert!(keeps(&ran));
        assert!(!keeps(&another_peer));
        gate.relaunch_settled();
        assert!(keeps(&another_peer));
    }

    /// Plays a peer that is there for `up`, then away for `down`, over a day,
    /// and counts the returns: each one stops the local model.
    async fn returns_in_a_day(up: Duration, down: Duration) -> u32 {
        let gate = ReturnRetryGate::default();
        let started = Instant::now();
        let mut split_since = Some(started);
        let mut returns = 0;
        while started.elapsed() < 24 * 60 * MINUTE {
            let there = started.elapsed().as_secs() % (up + down).as_secs() < up.as_secs();
            match split_since {
                Some(since) if !there => {
                    gate.record_loss(since.elapsed());
                    split_since = None;
                }
                None if gate.allows(there) => {
                    gate.record_return();
                    returns += 1;
                    split_since = Some(Instant::now());
                }
                _ => {}
            }
            tokio::time::advance(5 * SECOND).await;
        }
        returns
    }

    #[tokio::test(start_paused = true)]
    async fn a_peer_that_comes_and_goes_stops_interrupting_the_local_model() {
        assert_eq!(returns_in_a_day(MINUTE, MINUTE).await, 1);
        assert_eq!(returns_in_a_day(12 * MINUTE, MINUTE).await, 3);
    }
}
