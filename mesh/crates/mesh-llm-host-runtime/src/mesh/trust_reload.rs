//! Applies trust store edits to a running node.
//!
//! `mesh-llm auth` only writes the file. The node reads it again on every
//! heartbeat and cuts off the peers it no longer accepts, so a revocation does
//! not wait for a restart.

use super::{Node, PeerInfo, current_time_unix_ms, policy_accepts_peer};
use crate::crypto::{OwnershipSummary, TrustStore, find_trust_store};
use iroh::EndpointId;
use iroh::endpoint::Connection;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;

/// Where a node's trust store came from.
#[derive(Clone, Debug)]
pub struct TrustStoreSource {
    pub path: PathBuf,
    /// The `--trust-owner` IDs, trusted on top of the owners in the file.
    pub extra_owners: Vec<String>,
}

impl Node {
    pub(super) async fn refresh_trust_on_heartbeat(&self) {
        self.reload_trust_store().await;
        self.refresh_membership_trust().await;
        self.cut_off_refused_peers().await;
    }

    /// Without a file that loads the node keeps the store it has: a removed or
    /// half-written file must not lift a revocation.
    async fn reload_trust_store(&self) {
        let Some(source) = &self.trust_store_source else {
            return;
        };
        let path = source.path.clone();
        let Ok(found) = tokio::task::spawn_blocking(move || find_trust_store(&path)).await else {
            return;
        };
        let mut store = match found {
            Ok(Some(store)) => store.merged_with_trusted_owners(&source.extra_owners),
            // Running without a trust store is normal.
            Ok(None) => return,
            Err(error) => {
                tracing::warn!(
                    path = %source.path.display(),
                    "could not reload the trust store, keeping the one last loaded: {error}"
                );
                return;
            }
        };
        // The policy applies at the next start, as `auth trust policy` says.
        store.policy = self.trust_store.lock().await.policy;
        self.replace_trust_store(store).await;
    }

    pub(super) async fn replace_trust_store(&self, store: TrustStore) {
        {
            let mut current = self.trust_store.lock().await;
            if *current == store {
                return;
            }
            *current = store;
        }
        tracing::info!("the owners and nodes this node trusts have changed");
        self.state.lock().await.trust_revision += 1;
        // Lets `refused_by_owner_policy` look again.
        self.peer_change_tx.send_modify(|_| {});
    }

    /// Checks every known peer against the current trust store.
    pub(super) async fn cut_off_refused_peers(&self) {
        let peers: Vec<_> = self.state.lock().await.peers.keys().copied().collect();
        for id in peers {
            self.cut_off_if_refused(id).await;
        }
    }

    async fn cut_off_if_refused(&self, id: EndpointId) {
        // Held until the verdict is applied, so that it can't hit a peer that
        // renewed its certificate in between.
        let mut state = self.state.lock().await;
        let Some(peer) = state.peers.get_mut(&id) else {
            return;
        };
        let owner_summary = self
            .peer_owner_summary(id, peer.owner_attestation.as_ref())
            .await;
        if policy_accepts_peer(self.trust_policy, &owner_summary) {
            peer.owner_summary = owner_summary;
        } else {
            self.refuse_peer(state, id, &owner_summary).await;
        }
    }

    /// Closes a mesh connection once the owner policy refuses the peer it
    /// admitted. `state.connections` can't do it: it holds one connection of a
    /// peer, and none after the peer left. The handle is weak, so the connection
    /// still ends with its last stream, which may outlive the dispatcher.
    ///
    /// The caller notifies the result when it accepts a stream that needs admission.
    pub(super) fn close_when_refused(&self, conn: &Connection, remote: EndpointId) -> Arc<Notify> {
        let admitted_stream = Arc::new(Notify::new());
        if policy_accepts_peer(self.trust_policy, &OwnershipSummary::default()) {
            return admitted_stream;
        }
        let (node, conn, admitted) = (self.clone(), conn.weak_handle(), admitted_stream.clone());
        let refused = async move {
            tokio::select! {
                () = node.admitted(remote) => {}
                // The peer may be gone before its admission is seen here.
                () = admitted.notified() => {}
            }
            node.refused_by_owner_policy(remote).await;
        };
        tokio::spawn(async move {
            tokio::select! {
                _ = conn.closed() => {}
                () = refused => if let Some(conn) = conn.upgrade() {
                    tracing::warn!(
                        "Closing connection to {}: refused by the owner policy",
                        remote.fmt_short()
                    );
                    conn.close(0u32.into(), b"owner-policy");
                }
            }
        });
        admitted_stream
    }

    pub(super) async fn admitted(&self, remote: EndpointId) {
        let mut peer_changes = self.peer_change_rx.clone();
        loop {
            let admitted = {
                let state = self.state.lock().await;
                state.peers.get(&remote).is_some_and(PeerInfo::is_admitted)
            };
            if admitted || peer_changes.changed().await.is_err() {
                return;
            }
        }
    }

    /// Completes once the owner policy refuses `remote`, and drops it. This goes
    /// by the last certificate it was known with, so a peer that is only
    /// unreachable for a while is not refused.
    ///
    /// Each connection wakes for every change in the peer table, so it verifies
    /// only a new certificate, against a new trust store, or at the expiry.
    pub(super) async fn refused_by_owner_policy(&self, remote: EndpointId) {
        if policy_accepts_peer(self.trust_policy, &OwnershipSummary::default()) {
            return std::future::pending().await;
        }
        let mut peer_changes = self.peer_change_rx.clone();
        let mut attestation = None;
        let mut verified_revision = None;
        loop {
            // Held until the verdict is applied, so that it can't hit a peer
            // that renewed its certificate in between.
            let state = self.state.lock().await;
            let latest = state.latest_certificate(&remote);
            if latest.is_some() && latest != attestation.as_ref() {
                attestation = latest.cloned();
                verified_revision = None;
            }
            let expiry = attestation
                .as_ref()
                .map_or(u64::MAX, |signed| signed.claim.expires_at_unix_ms);
            if verified_revision != Some(state.trust_revision) || expiry <= current_time_unix_ms() {
                let owner_summary = self.peer_owner_summary(remote, attestation.as_ref()).await;
                if !policy_accepts_peer(self.trust_policy, &owner_summary) {
                    // A peer that is still listed would be dialled again.
                    if state.peers.contains_key(&remote)
                        && !self.refuse_peer(state, remote, &owner_summary).await
                    {
                        // The trust store has changed since, and accepts it.
                        continue;
                    }
                    return;
                }
                verified_revision = Some(state.trust_revision);
            }
            drop(state);
            let valid_for = Duration::from_millis(expiry.saturating_sub(current_time_unix_ms()));
            if let Ok(Err(_)) = tokio::time::timeout(valid_for, peer_changes.changed()).await {
                return;
            }
        }
    }
}
