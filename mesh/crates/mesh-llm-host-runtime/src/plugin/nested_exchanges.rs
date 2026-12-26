//! Which exchange each running virtual-model turn answers.
//!
//! A plugin calls back into the host for its own inference on a different
//! task from the request it is handling, so the outer exchange's id does not
//! follow it. The host gives the turn an invocation id, and a plugin built on
//! an SDK with `invocation_callbacks.v1` echoes it on every callback made from
//! that turn. The echoed id names the turn exactly, so two turns the same
//! plugin runs at once never take each other's nested calls.
//!
//! A callback that echoes no id, or one this host did not give that plugin,
//! has no known parent. It is left without one rather than matched by timing.

use super::mcp::invocation;
use super::private_invocations::ABANDONED_LINGER;
use crate::network::openai::client_nonce::ClientNonce;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What a turn's nested calls take over from the request it answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParentTurn {
    /// Named only when the exchange's events are published.
    pub(crate) exchange_id: Option<String>,
    pub(crate) client_nonce: ClientNonce,
}

struct Turn {
    plugin: String,
    parent: ParentTurn,
    /// Set when the turn ends, answered or abandoned. The plugin may work on
    /// (the host sends no cancel), and its calls still belong to the turn.
    expires: Option<Instant>,
}

#[derive(Clone)]
pub(crate) struct NestedExchanges {
    turns: Arc<Mutex<BTreeMap<u64, Turn>>>,
    linger: Duration,
}

impl Default for NestedExchanges {
    fn default() -> Self {
        Self {
            turns: Arc::default(),
            linger: ABANDONED_LINGER,
        }
    }
}

/// One virtual-model turn's registration. Run the plugin call inside
/// [`scope`](Self::scope) so the plugin receives the turn's invocation id.
pub(crate) struct NestedExchangeGuard {
    exchanges: NestedExchanges,
    id: u64,
}

impl NestedExchanges {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, Turn>> {
        self.turns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Record that `plugin` is about to answer the request `parent` describes.
    pub(crate) fn begin(&self, plugin: &str, parent: ParentTurn) -> NestedExchangeGuard {
        let id = invocation::next_id();
        let mut turns = self.lock();
        reap(&mut turns, Instant::now());
        turns.insert(
            id,
            Turn {
                plugin: plugin.to_string(),
                parent,
                expires: None,
            },
        );
        NestedExchangeGuard {
            exchanges: self.clone(),
            id,
        }
    }

    /// The turn that a callback from `plugin` echoing `invocation_id` belongs
    /// to.
    pub(crate) fn parent_of(&self, plugin: &str, invocation_id: Option<u64>) -> Option<ParentTurn> {
        let mut turns = self.lock();
        reap(&mut turns, Instant::now());
        turns
            .get(&invocation_id?)
            .filter(|turn| turn.plugin == plugin)
            .map(|turn| turn.parent.clone())
    }

    /// How many turns are on record, ended ones that still linger included.
    #[cfg(test)]
    pub(crate) fn recorded(&self) -> usize {
        self.lock().len()
    }
}

fn reap(turns: &mut BTreeMap<u64, Turn>, now: Instant) {
    turns.retain(|_, turn| turn.expires.is_none_or(|expires| expires > now));
}

impl NestedExchangeGuard {
    pub(crate) async fn scope<T>(&self, call: impl Future<Output = T>) -> T {
        invocation::forward(self.id, call).await
    }
}

impl Drop for NestedExchangeGuard {
    fn drop(&mut self) {
        let now = Instant::now();
        let mut turns = self.exchanges.lock();
        if let Some(turn) = turns.get_mut(&self.id) {
            turn.expires = Some(now + self.exchanges.linger);
        }
        reap(&mut turns, now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parent(exchange_id: &str) -> ParentTurn {
        ParentTurn {
            exchange_id: Some(exchange_id.into()),
            client_nonce: ClientNonce::mint(),
        }
    }

    #[tokio::test]
    async fn concurrent_turns_of_one_plugin_keep_their_own_exchange() {
        let exchanges = NestedExchanges::default();
        let parents = ["exchange-1", "exchange-2"].map(parent);
        let first = exchanges.begin("p", parents[0].clone());
        let second = exchanges.begin("p", parents[1].clone());
        let first_id = first.scope(async { invocation::forwarded_id() }).await;
        let second_id = second.scope(async { invocation::forwarded_id() }).await;

        assert_eq!(exchanges.parent_of("p", first_id), Some(parents[0].clone()));
        assert_eq!(
            exchanges.parent_of("p", second_id),
            Some(parents[1].clone())
        );
    }

    #[tokio::test]
    async fn a_missing_unknown_or_foreign_id_names_no_parent() {
        let exchanges = NestedExchanges::default();
        let turn = exchanges.begin("p", parent("exchange-1"));
        let id = turn.scope(async { invocation::forwarded_id() }).await;

        assert_eq!(exchanges.parent_of("p", None), None);
        assert_eq!(exchanges.parent_of("p", Some(u64::MAX)), None);
        assert_eq!(exchanges.parent_of("other", id), None);
    }

    #[test]
    fn an_ended_turn_keeps_its_parent_until_the_linger_ends() {
        let lingering = NestedExchanges::default();
        let request = parent("exchange-1");
        let turn = lingering.begin("p", request.clone());
        let id = Some(turn.id);
        drop(turn);
        assert_eq!(lingering.parent_of("p", id), Some(request));

        let expired = NestedExchanges {
            linger: Duration::ZERO,
            ..NestedExchanges::default()
        };
        let turn = expired.begin("p", parent("exchange-1"));
        let id = Some(turn.id);
        drop(turn);
        assert_eq!(expired.parent_of("p", id), None);
        assert_eq!(expired.recorded(), 0);
    }
}
