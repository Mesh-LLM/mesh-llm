//! Tells the plugins what happens in the mesh, without ever waiting for one.

use super::*;
use crate::plugin::mesh_event_queue::{MeshEventQueue, NextMeshEvent};
use crate::plugin::{PluginManager, proto};
use proto::mesh_event::Kind;

impl Node {
    /// Queues an event for every plugin. Gossip holds memory that all new peers
    /// share while it gets here, so this must not wait for a plugin.
    pub(crate) async fn emit_plugin_mesh_event(
        &self,
        kind: Kind,
        peer: Option<&PeerInfo>,
        detail_json: String,
    ) {
        let Some(plugin_manager) = self.plugin_manager().await else {
            return;
        };
        let event = self
            .build_mesh_event(kind, peer.map(peer_info_to_mesh_peer), detail_json)
            .await;
        for (plugin, queue) in plugin_manager.mesh_event_queues() {
            if queue.push(event.clone()) {
                tokio::spawn(self.clone().pass_on_mesh_events(
                    plugin_manager.clone(),
                    plugin.clone(),
                    queue.clone(),
                ));
            }
        }
    }

    async fn pass_on_mesh_events(
        self,
        plugin_manager: PluginManager,
        plugin: String,
        queue: Arc<MeshEventQueue>,
    ) {
        while let Some(next) = queue.next() {
            let sent = match next {
                NextMeshEvent::Event(event) => {
                    plugin_manager.send_mesh_event(&plugin, *event).await
                }
                NextMeshEvent::CatchUp => {
                    tracing::debug!(plugin = %plugin, "Plugin missed mesh events; it gets the current peers");
                    self.send_missed_mesh_events(&plugin_manager, &plugin, &queue)
                        .await
                }
            };
            if let Err(error) = sent {
                tracing::debug!(plugin = %plugin, "Plugin did not take a mesh event: {error:#}");
            }
        }
    }

    /// Tells `plugin` which of the peers it lists are gone, and who is there now.
    async fn send_missed_mesh_events(
        &self,
        plugin_manager: &PluginManager,
        plugin: &str,
        queue: &MeshEventQueue,
    ) -> Result<()> {
        let (peers, gone) = {
            let state = self.state.lock().await;
            let ids = state.peers.keys().map(|id| endpoint_id_hex(*id)).collect();
            let peers = state.peers.values().cloned().collect();
            (peers, queue.replace_listed(ids))
        };
        let mut result = Ok(());
        for peer_id in gone {
            let peer = proto::MeshPeer {
                peer_id,
                ..Default::default()
            };
            let event = self
                .build_mesh_event(Kind::PeerDown, Some(peer), String::new())
                .await;
            result = result.and(plugin_manager.send_mesh_event(plugin, event).await);
        }
        result.and(
            self.send_mesh_snapshot(plugin_manager, Some((plugin, None)), peers)
                .await,
        )
    }

    /// The peers known now, for a snapshot to `plugin`, or to every plugin. Noted
    /// under the lock, so that a plugin that then misses events still hears which
    /// of these are gone.
    pub(super) async fn peers_for_mesh_snapshot(
        &self,
        plugin_manager: &PluginManager,
        plugin: Option<&str>,
    ) -> Vec<PeerInfo> {
        let state = self.state.lock().await;
        for (name, queue) in plugin_manager.mesh_event_queues() {
            if plugin.is_none_or(|plugin| plugin == name) {
                queue.add_listed(state.peers.keys().map(|id| endpoint_id_hex(*id)));
            }
        }
        state.peers.values().cloned().collect()
    }
}
