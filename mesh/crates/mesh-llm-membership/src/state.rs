//! Live peer, control-connection and admission state, independent of plugins.

use crate::connection_reservation::PendingConnectionHandshake;
use crate::peer_state::PeerInfo;
use crate::requirements::MeshRequirementRejectionEvent;
use crate::signed_record::{CACHE_AFFINITY_RECORD, HeldRecords, NODE_RECORD};
use iroh::{
    EndpointId,
    endpoint::{Connection, WeakConnectionHandle},
};
use mesh_llm_identity::{OwnershipStatus, SignedNodeOwnership};
use std::collections::{HashMap, HashSet, VecDeque};

/// The sender's own record can restart its sequence on a new connection.
/// Records learned from relays never set this value.
#[derive(Clone, Copy, Debug)]
pub struct DirectSnapshot {
    pub connection_id: usize,
    /// Absent for legacy announcements and when no matching record was verified.
    pub seq: Option<u64>,
}

impl DirectSnapshot {
    pub(crate) fn is_installed(self, connection: Option<&Connection>) -> bool {
        connection.is_some_and(|conn| conn.stable_id() == self.connection_id)
    }
}

pub struct MembershipState {
    pub peers: HashMap<EndpointId, PeerInfo>,
    pub direct_snapshots: HashMap<EndpointId, DirectSnapshot>,
    /// Old streams can outlive both their replacement and the peer entry.
    /// Track the old identity without keeping the transport open.
    pub(crate) retired_connections: HashMap<usize, WeakConnectionHandle>,
    pub connections: HashMap<EndpointId, Connection>,
    pub pending_connections: HashMap<EndpointId, PendingConnectionHandshake>,
    pub next_pending_connection_attempt: u64,
    /// Remote peers' tunnel maps: peer_endpoint_id → { target_endpoint_id → tunnel_port_on_that_peer }
    pub remote_tunnel_maps: HashMap<EndpointId, HashMap<EndpointId, u16>>,
    /// Peers confirmed dead — don't reconnect from gossip discovery.
    /// Cleared when the peer successfully reconnects via rejoin/join, and all
    /// together by [`MembershipState::forget_dead_peers_if_offline`].
    /// Entries expire after [`crate::peer_state::DEAD_PEER_TTL`] so that reconnection attempts
    /// resume. Transitive re-admission of the id stays blocked for
    /// [`crate::peer_state::DEPARTED_PEER_TRANSITIVE_BLOCK_TTL`] via [`MembershipState::departed_peers`]
    /// so stale bridge announcements cannot resurrect it (issue #1756).
    pub dead_peers: HashMap<EndpointId, std::time::Instant>,
    /// Peer ids whose departure was confirmed (heartbeat failure or accepted
    /// PeerDown), with the instant of confirmation. Direct proof of life
    /// clears this wherever [`MembershipState::dead_peers`] is cleared; otherwise
    /// entries expire after [`crate::peer_state::DEPARTED_PEER_TRANSITIVE_BLOCK_TTL`].
    pub departed_peers: HashMap<EndpointId, std::time::Instant>,
    /// Set once this node has told its peers that it leaves. It announces
    /// nothing after that: a peer lists whoever gossips with it, so it would
    /// list this node again.
    pub left: bool,
    /// The certificate each peer had when it left [`MembershipState::peers`], and
    /// when that was. A connection can outlive the entry, and has to close when
    /// this certificate is revoked.
    pub departed_certificates: HashMap<EndpointId, (std::time::Instant, SignedNodeOwnership)>,
    /// Tracks (reporter, target) pairs where a PeerDown claim was rejected
    /// (target was still reachable). Used to suppress repeated false reports
    /// from unreliable reporters (e.g. relay-partitioned nodes).
    pub peer_down_rejections: HashMap<(EndpointId, EndpointId), std::time::Instant>,
    /// Last accepted direct-path dial-back request per peer. This keeps path
    /// maintenance targeted even if a peer repeatedly asks us to reverse-dial.
    pub direct_path_request_last_at: HashMap<EndpointId, std::time::Instant>,
    /// Last policy-rejection status per peer — used to suppress duplicate log lines.
    /// Only logs when the status transitions (first rejection or status change).
    pub policy_rejected_peers: HashMap<EndpointId, OwnershipStatus>,
    /// Counts the changes of the trust store, so that a connection verifies its
    /// peer's certificate again only after one.
    pub trust_revision: u64,
    /// Peers rejected by immutable mesh requirements. Used to keep pre-admission
    /// streams from disclosing topology after a deterministic requirement reject.
    pub requirement_rejected_peers: HashSet<EndpointId>,
    pub recent_mesh_rejections: VecDeque<MeshRequirementRejectionEvent>,
    /// Test seam for healthy admitted peers when an opaque iroh connection
    /// cannot be fabricated. Production leaves this set empty.
    pub test_peer_liveness: HashSet<EndpointId>,
    /// Latest verified signed node record per node, plus this node's own,
    /// relayed byte-for-byte.
    pub node_records: HeldRecords,
    /// Latest verified signed cache-affinity record per node, plus this
    /// node's own, relayed byte-for-byte.
    pub cache_affinity_records: HeldRecords,
    /// Recent redials per peer, to back off from one that keeps closing (#3081).
    pub redial_backoff: crate::redial_backoff::RedialBackoff,
}

impl Default for MembershipState {
    fn default() -> Self {
        Self {
            peers: HashMap::new(),
            direct_snapshots: HashMap::new(),
            retired_connections: HashMap::new(),
            connections: HashMap::new(),
            pending_connections: HashMap::new(),
            next_pending_connection_attempt: 1,
            remote_tunnel_maps: HashMap::new(),
            dead_peers: HashMap::new(),
            departed_peers: HashMap::new(),
            left: false,
            departed_certificates: HashMap::new(),
            peer_down_rejections: HashMap::new(),
            direct_path_request_last_at: HashMap::new(),
            policy_rejected_peers: HashMap::new(),
            trust_revision: 0,
            requirement_rejected_peers: HashSet::new(),
            recent_mesh_rejections: VecDeque::new(),
            test_peer_liveness: HashSet::new(),
            node_records: HeldRecords::new(NODE_RECORD),
            cache_affinity_records: HeldRecords::new(CACHE_AFFINITY_RECORD),
            redial_backoff: crate::redial_backoff::RedialBackoff::default(),
        }
    }
}

impl MembershipState {
    /// Retire a replaced connection under the same lock as its replacement.
    pub fn track_connection(&mut self, id: EndpointId, conn: Connection) -> Option<Connection> {
        let current = conn.stable_id();
        let replaced = self.connections.insert(id, conn)?;
        if replaced.stable_id() != current {
            self.retired_connections
                .insert(replaced.stable_id(), replaced.weak_handle());
        }
        Some(replaced)
    }

    pub fn stale_direct_snapshot(&self, id: &EndpointId, incoming: DirectSnapshot) -> bool {
        // An outgoing handshake can precede connection installation. After
        // replacement, streams draining on the retired connection lose.
        if self
            .retired_connections
            .get(&incoming.connection_id)
            .is_some_and(|old| old.upgrade().is_some())
            || self.connections.get(id).is_some_and(|conn| {
                conn.stable_id() != incoming.connection_id && conn.close_reason().is_none()
            })
        {
            return true;
        }
        self.direct_snapshots.get(id).is_some_and(|last| {
            last.connection_id == incoming.connection_id
                && matches!((last.seq, incoming.seq), (Some(old), Some(new)) if old > new)
        })
    }

    pub fn peer_has_observed_liveness(&self, peer: &PeerInfo) -> bool {
        crate::peer_state::peer_has_observed_liveness(
            peer,
            self.connections.contains_key(&peer.id) || self.test_peer_liveness.contains(&peer.id),
        )
    }
}
