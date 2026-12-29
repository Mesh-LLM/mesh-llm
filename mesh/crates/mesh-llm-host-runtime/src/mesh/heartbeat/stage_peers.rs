//! Notice between heartbeats that a peer running a stage of a split is gone.
//!
//! iroh pings every connection each 5 s, and the peer's QUIC stack answers on
//! its own, whatever the node above it is doing. A peer that is loading a
//! model, generating or short of memory is therefore still heard, and a
//! connection that receives nothing at all leads to a peer that is gone or cut
//! off. Reading the receive counter sends nothing and dials nothing.

use super::{Node, is_relay_only_connection};
use crate::inference::skippy::{StageControlRequest, StageControlResponse};
use iroh::{EndpointId, endpoint::Connection};
use mesh_llm_membership::peer_health::heartbeat_failure_policy;
use std::{collections::HashMap, time::Duration};

const CHECK_INTERVAL: Duration = Duration::from_secs(1);
/// A heartbeat fails after 10 s without an answer.
const SILENT_CHECKS_PER_HEARTBEAT: u32 = 10;

/// For how many checks in a row a connection has received nothing. Checks and
/// not elapsed time, so a host that slept does not wake up to lost peers.
#[derive(Default)]
pub(super) struct Silence {
    /// The connection and its received datagrams when it was last heard.
    heard: Option<(usize, u64)>,
    checks: u32,
    allowed: u32,
}

impl Silence {
    /// Record one check. True once the silence has lasted as long as the
    /// failed heartbeats that remove a peer.
    pub(super) fn is_lost(&mut self, heard: (usize, u64), relay_only: bool) -> bool {
        if self.heard == Some(heard) {
            self.checks += 1;
            return self.checks >= self.allowed;
        }
        // The path kind counts while the peer is heard: iroh drops a silent
        // direct path first, and what is left would look relay-only.
        *self = Self {
            heard: Some(heard),
            checks: 0,
            allowed: heartbeat_failure_policy(relay_only).failure_threshold
                * SILENT_CHECKS_PER_HEARTBEAT,
        };
        false
    }
}

impl Node {
    /// Remove a peer that runs a stage of a split with this node once it goes
    /// silent, as failed heartbeats do. Runs until dropped.
    pub(crate) async fn watch_stage_peers(&self) {
        self.watch_stage_peers_every(CHECK_INTERVAL).await;
    }

    pub(in crate::mesh) async fn watch_stage_peers_every(&self, interval: Duration) {
        let mut silences: HashMap<EndpointId, Silence> = HashMap::new();
        loop {
            tokio::time::sleep(interval).await;
            let connections = self.stage_peer_connections().await;
            silences.retain(|peer, _| connections.contains_key(peer));
            for (peer, conn) in connections {
                let heard = (conn.stable_id(), conn.stats().udp_rx.datagrams);
                let silence = silences.entry(peer).or_default();
                if silence.is_lost(heard, is_relay_only_connection(&conn)) {
                    tracing::warn!(
                        peer = %peer.fmt_short(),
                        silent_checks = silence.checks,
                        "split stage peer went silent"
                    );
                    self.handle_peer_death(peer).await;
                }
            }
        }
    }

    /// The tracked connection of every peer that holds a stage. A peer without
    /// one is left to the redial, which removes it when it fails.
    async fn stage_peer_connections(&self) -> HashMap<EndpointId, Connection> {
        let statuses = self.stage_topologies.lock().await.active_statuses();
        let state = self.state.lock().await;
        statuses
            .into_iter()
            .filter_map(|status| status.node_id)
            .filter(|peer| state.peers.contains_key(peer))
            .filter_map(|peer| Some((peer, state.connections.get(&peer)?.clone())))
            .collect()
    }

    /// Send a stage-control request, and stop waiting for the answer once `peer`
    /// has left the mesh.
    pub(crate) async fn send_stage_control_to_member(
        &self,
        peer: EndpointId,
        request: StageControlRequest,
    ) -> anyhow::Result<StageControlResponse> {
        tokio::select! {
            response = self.send_stage_control(peer, request) => response,
            () = self.peer_left(peer) => {
                anyhow::bail!("stage peer {} left the mesh", peer.fmt_short())
            }
        }
    }

    /// Wait until `peer` is no longer in the mesh.
    pub(crate) async fn peer_left(&self, peer: EndpointId) {
        let mut changes = self.peer_change_rx.clone();
        while self.state.lock().await.peers.contains_key(&peer) {
            // Cannot fail: this node holds the sender.
            let _ = changes.changed().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checks_until_lost(silence: &mut Silence, heard: (usize, u64), relay_only: bool) -> u32 {
        (1..).find(|_| silence.is_lost(heard, relay_only)).unwrap()
    }

    #[test]
    fn a_silent_peer_gets_the_failures_its_heartbeats_would_get() {
        let mut direct = Silence::default();
        assert!(!direct.is_lost((1, 5), false));
        assert_eq!(checks_until_lost(&mut direct, (1, 5), false), 20);

        let mut relayed = Silence::default();
        assert!(!relayed.is_lost((1, 5), true));
        assert_eq!(checks_until_lost(&mut relayed, (1, 5), true), 50);

        // iroh dropped the direct path during the silence.
        let mut demoted = Silence::default();
        assert!(!demoted.is_lost((1, 5), false));
        assert_eq!(checks_until_lost(&mut demoted, (1, 5), true), 20);
    }

    #[test]
    fn one_datagram_or_a_new_connection_ends_the_silence() {
        let mut silence = Silence::default();
        for heard in [(1, 5), (1, 6), (2, 6)] {
            assert!(!silence.is_lost(heard, false));
            for _ in 0..19 {
                assert!(!silence.is_lost(heard, false));
            }
        }
        assert!(silence.is_lost((2, 6), false));
    }
}
