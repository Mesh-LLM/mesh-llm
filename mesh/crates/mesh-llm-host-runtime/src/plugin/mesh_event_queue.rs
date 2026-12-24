//! The mesh events that wait for one plugin.
//!
//! Gossip, heartbeats and refusals only queue their events, so a plugin that
//! takes none holds up nothing but its own queue. When that is full, the events
//! in it are dropped, and the plugin hears of the peers known by then instead
//! (`mesh/plugin_events.rs`). It misses who came and went in between, but not who
//! is there and who is gone. It isn't restarted: a stranger that describes many
//! peers at once could do that to any plugin.

use super::{PluginManager, proto};
use anyhow::Result;
use proto::mesh_event::Kind;
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// As many as the connection to a plugin queues.
const MAX_WAITING_EVENTS: usize = 256;

#[derive(Default)]
pub(crate) struct MeshEventQueue(Mutex<Waiting>);

#[derive(Default)]
struct Waiting {
    events: VecDeque<proto::MeshEvent>,
    /// Events were dropped. Nothing waits until the plugin has caught up.
    missed: bool,
    /// The peers the plugin has heard of, but not that they are gone.
    listed: HashSet<String>,
    passed_on: bool,
}

pub(crate) enum NextMeshEvent {
    Event(Box<proto::MeshEvent>),
    /// The plugin missed events and has to hear what is true now.
    CatchUp,
}

impl MeshEventQueue {
    fn waiting(&self) -> MutexGuard<'_, Waiting> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds an event. Says whether the caller has to start passing them on.
    pub(crate) fn push(&self, event: proto::MeshEvent) -> bool {
        let mut waiting = self.waiting();
        if waiting.events.len() == MAX_WAITING_EVENTS {
            waiting.events.clear();
            waiting.missed = true;
        }
        if !waiting.missed {
            waiting.events.push_back(event);
        }
        !std::mem::replace(&mut waiting.passed_on, true)
    }

    /// What the plugin has to hear next. After `None`, the next event needs a
    /// new task to pass it on.
    pub(crate) fn next(&self) -> Option<NextMeshEvent> {
        let mut waiting = self.waiting();
        if std::mem::take(&mut waiting.missed) {
            return Some(NextMeshEvent::CatchUp);
        }
        let Some(event) = waiting.events.pop_front() else {
            waiting.passed_on = false;
            return None;
        };
        if let Some(peer) = &event.peer {
            if event.kind() == Kind::PeerDown {
                waiting.listed.remove(&peer.peer_id);
            } else {
                waiting.listed.insert(peer.peer_id.clone());
            }
        }
        Some(NextMeshEvent::Event(Box::new(event)))
    }

    /// Notes the peers of a snapshot the plugin is about to get.
    pub(crate) fn add_listed(&self, peers: impl Iterator<Item = String>) {
        self.waiting().listed.extend(peers);
    }

    /// Notes that the plugin is about to hear of `peers` alone. Returns those it
    /// has to forget.
    pub(crate) fn replace_listed(&self, peers: HashSet<String>) -> Vec<String> {
        let mut waiting = self.waiting();
        let gone = waiting.listed.difference(&peers).cloned().collect();
        waiting.listed = peers;
        gone
    }
}

impl PluginManager {
    pub(crate) fn mesh_event_queues(
        &self,
    ) -> impl Iterator<Item = (&String, &Arc<MeshEventQueue>)> {
        let plugins = self.inner.plugins.iter();
        plugins.map(|(name, plugin)| (name, &plugin.mesh_events))
    }

    /// How `plugin_name` hears of the peers there are after it missed events. One
    /// that only hears of changes may have missed one.
    pub(crate) async fn missed_peer_kind(&self, plugin_name: &str) -> Kind {
        let hears = |kind: Kind| self.plugin_subscribes_mesh_event(plugin_name, kind as i32);
        if hears(Kind::PeerUpdated).await && !hears(Kind::PeerUp).await {
            Kind::PeerUpdated
        } else {
            Kind::PeerUp
        }
    }

    /// [`Self::broadcast_mesh_event`] to `plugin_name` alone.
    pub(crate) async fn send_mesh_event(
        &self,
        plugin_name: &str,
        event: proto::MeshEvent,
    ) -> Result<()> {
        let Some(plugin) = self.inner.plugins.get(plugin_name) else {
            return Ok(());
        };
        if !self
            .plugin_subscribes_mesh_event(plugin_name, event.kind)
            .await
        {
            return Ok(());
        }
        plugin.send_mesh_event(event).await
    }
}
