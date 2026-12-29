use super::{
    ClientSession, DISCOVERY_TIMEOUT, Directory, MAX_CONCURRENT_PROBES, REFRESH_AFTER,
    dispatch::{Replicas, Request},
    gossip::{Observation, PeerLink, observe},
};
use anyhow::{Result, anyhow, ensure};
use iroh::{Endpoint, EndpointAddr, EndpointId, TransportAddr};
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio::{task::JoinSet, time::Instant};

// A listing probes one batch. Targeted misses can consume the remaining
// candidates, without recursively following hints or extending the deadline.
pub(super) const MAX_HINTS: usize = MAX_CONCURRENT_PROBES;
pub(super) const MAX_CANDIDATES: usize = 8 * MAX_HINTS;
const OPTIONAL_PROBE_BUDGET: Duration = Duration::from_secs(3);
const RETRY_AFTER: Duration = Duration::from_secs(30);

enum Probe {
    Linked,
    Candidate,
}

#[derive(Default)]
struct Discovery {
    peers: BTreeMap<EndpointId, Arc<Observation>>,
    hints: Vec<EndpointAddr>,
    failure: Option<anyhow::Error>,
    has_provider: bool,
}

impl ClientSession {
    pub(super) async fn replicas(&self, request: &Request<'_>) -> Result<Replicas> {
        ensure!(!self.endpoint.is_closed(), "node is not running");
        let directory = self.directory.lock().await;
        // A newly joined seed may have no tool support. Give discovery a
        // chance to find a capable peer before accepting a fallback.
        let allow_fallback = directory.refreshed.is_some() && directory.untried.is_empty();
        let replicas = request.replicas(self.endpoint.id(), &directory, allow_fallback);
        if directory.fresh() && (!replicas.is_empty() || directory.untried.is_empty()) {
            return Ok(replicas);
        }
        if !replicas.is_empty() {
            if let Ok(writer) = self.writer.clone().try_lock_owned() {
                let endpoint = self.endpoint.clone();
                let shared = self.directory.clone();
                let snapshot = directory.clone();
                tokio::spawn(async move {
                    let _writer = writer;
                    if let Err(error) = snapshot.publish(&endpoint, &shared, false, |_| true).await
                    {
                        tracing::debug!(%error, "background mesh discovery failed");
                    }
                });
            }
            return Ok(replicas);
        }
        drop(directory);
        self.refresh_until(|d| !request.replicas(self.endpoint.id(), d, false).is_empty())
            .await?;
        let directory = self.directory.lock().await;
        Ok(request.replicas(self.endpoint.id(), &directory, true))
    }

    // Serialize writers (including joins), never readers, across network I/O.
    pub(super) async fn refresh_until(&self, ready: impl Fn(&Directory) -> bool) -> Result<()> {
        ensure!(!self.endpoint.is_closed(), "node is not running");
        let _writer = self.writer.lock().await;
        let directory = self.directory.lock().await;
        let fresh = directory.fresh();
        if fresh && (directory.untried.is_empty() || ready(&directory)) {
            return Ok(());
        }
        let snapshot = directory.clone();
        drop(directory);
        snapshot
            .publish(&self.endpoint, &self.directory, fresh, ready)
            .await
    }
}

impl Directory {
    async fn publish(
        mut self,
        endpoint: &Endpoint,
        shared: &tokio::sync::Mutex<Self>,
        fresh: bool,
        ready: impl Fn(&Directory) -> bool,
    ) -> Result<()> {
        // Publish evictions even if discovery lost its last provider. Otherwise
        // the next request can reuse a rejected peer over a still-open link.
        let result = self.discover(endpoint, fresh, ready).await;
        *shared.lock().await = self;
        result
    }

    async fn discover(
        &mut self,
        endpoint: &Endpoint,
        fresh: bool,
        ready: impl Fn(&Directory) -> bool,
    ) -> Result<()> {
        let deadline = Instant::now() + DISCOVERY_TIMEOUT;
        if !fresh {
            self.refresh(endpoint, DISCOVERY_TIMEOUT).await?;
        }
        while !self.untried.is_empty() && Instant::now() < deadline && !ready(self) {
            let mut found = Discovery {
                has_provider: self
                    .peers
                    .values()
                    .any(|p| super::catalog::has_available_model(p)),
                ..Default::default()
            };
            let batch = self.next_batch();
            self.probe(endpoint, batch, &mut found, deadline, Probe::Candidate)
                .await;
            self.peers.extend(found.peers);
        }
        Ok(())
    }

    fn fresh(&self) -> bool {
        self.refreshed
            .is_some_and(|last| last.elapsed() < REFRESH_AFTER)
            && self
                .peers
                .values()
                .all(|peer| peer.link.connection.close_reason().is_none())
    }

    pub(super) fn new(invite_relays: iroh::RelayMap) -> Self {
        Self {
            seeds: BTreeMap::new(),
            peers: BTreeMap::new(),
            scope: Default::default(),
            refreshed: None,
            invite_relays,
            retry_after: BTreeMap::new(),
            hint_offset: 0,
            untried: Vec::new(),
        }
    }

    pub(super) fn link(&self, id: EndpointId) -> Option<Arc<PeerLink>> {
        self.peers.get(&id).map(|peer| peer.link.clone())
    }

    pub(super) async fn refresh(&mut self, endpoint: &Endpoint, budget: Duration) -> Result<()> {
        ensure!(!endpoint.is_closed(), "node is not running");
        let start = Instant::now();
        let deadline = start + budget;
        self.retry_after.retain(|_, until| *until > start);
        let mut found = Discovery::default();
        let live = self
            .peers
            .values()
            .filter(|peer| peer.link.connection.close_reason().is_none())
            .map(|peer| EndpointAddr::new(peer.link.connection.remote_id()))
            .collect();
        // Reserve time for trusted seeds even if all existing links are silent.
        self.probe(
            endpoint,
            live,
            &mut found,
            start + budget / 2,
            Probe::Linked,
        )
        .await;
        // Reaching the batch deadline tells us nothing about an established
        // connection. Keep its last verified observation for a bounded time.
        // A rejected reply or closed connection must invalidate it immediately.
        for (&id, peer) in &self.peers {
            if !self.retry_after.contains_key(&id)
                && peer.link.connection.close_reason().is_none()
                && peer.observed_at.elapsed() < RETRY_AFTER
                && peer.announcement.mesh_id == self.scope.mesh_id
            {
                found.peers.entry(id).or_insert_with(|| peer.clone());
            }
        }
        let seeds = self.seeds.values().cloned().collect();
        self.probe(endpoint, seeds, &mut found, deadline, Probe::Candidate)
            .await;
        self.untried = std::mem::take(&mut found.hints);
        self.untried
            .retain(|addr| !found.peers.contains_key(&addr.id));
        let hints = self.next_batch();
        self.probe(endpoint, hints, &mut found, deadline, Probe::Candidate)
            .await;
        self.hint_offset = self.hint_offset.wrapping_add(MAX_HINTS);
        self.peers = found.peers;
        if self.peers.is_empty() && !self.seeds.is_empty() {
            self.refreshed = None;
            return Err(found
                .failure
                .unwrap_or_else(|| anyhow!("no mesh peer answered discovery")));
        }
        self.refreshed = Some(Instant::now());
        Ok(())
    }

    fn next_batch(&mut self) -> Vec<EndpointAddr> {
        self.untried
            .drain(..self.untried.len().min(MAX_HINTS))
            .collect()
    }

    async fn probe(
        &mut self,
        endpoint: &Endpoint,
        addresses: Vec<EndpointAddr>,
        found: &mut Discovery,
        mut deadline: Instant,
        kind: Probe,
    ) {
        let mut pending = addresses.into_iter();
        let mut probes = JoinSet::new();
        loop {
            // A slower established host must be able to renew its own model
            // list even when another host has already answered.
            if found.has_provider && matches!(kind, Probe::Candidate) {
                deadline = deadline.min(Instant::now() + OPTIONAL_PROBE_BUDGET);
            }
            if Instant::now() >= deadline {
                break;
            }
            while probes.len() < MAX_CONCURRENT_PROBES {
                let Some(addr) = pending.next() else { break };
                let id = addr.id;
                // An isolated client may need a trusted seed before its cooldown expires.
                let retry_seed = found.peers.is_empty() && self.seeds.contains_key(&id);
                if id == endpoint.id()
                    || found.peers.contains_key(&id)
                    || (self.retry_after.contains_key(&id) && !retry_seed)
                {
                    continue;
                }
                let endpoint = endpoint.clone();
                let previous = self.link(id);
                let scope = self.scope.clone();
                let offset = self.hint_offset;
                // Only unverified dials need a cooldown if the batch is cancelled.
                if previous
                    .as_ref()
                    .is_none_or(|p| p.connection.close_reason().is_some())
                {
                    self.retry_after.insert(id, Instant::now() + RETRY_AFTER);
                }
                probes.spawn(async move {
                    (id, observe(&endpoint, addr, previous, &scope, offset).await)
                });
            }
            match tokio::time::timeout_at(deadline, probes.join_next()).await {
                Ok(Some(Ok((id, Ok((peer, hints)))))) => {
                    self.retry_after.remove(&id);
                    found.has_provider =
                        found.has_provider || super::catalog::has_available_model(&peer);
                    found.peers.insert(id, Arc::new(peer));
                    if self.scope.mesh_id.is_some() {
                        self.collect_hints(found, hints);
                    }
                }
                Ok(Some(Ok((id, Err(error))))) => {
                    self.retry_after.insert(id, Instant::now() + RETRY_AFTER);
                    found.failure = Some(error);
                }
                Ok(Some(Err(error))) => found.failure = Some(error.into()),
                Ok(None) => break,
                Err(_) => {
                    found.failure = Some(anyhow!("timed out discovering mesh providers"));
                    break;
                }
            }
        }
    }

    fn collect_hints(&self, found: &mut Discovery, hints: Vec<EndpointAddr>) {
        for mut addr in hints {
            if found.hints.len() >= MAX_CANDIDATES {
                break;
            }
            if found.peers.contains_key(&addr.id)
                || self.retry_after.contains_key(&addr.id)
                || self.seeds.contains_key(&addr.id)
            {
                continue;
            }
            addr.addrs.retain(|transport| match transport {
                TransportAddr::Ip(_) => true,
                TransportAddr::Relay(url) => self.invite_relays.contains(url),
                _ => false,
            });
            if !addr.addrs.is_empty() && !found.hints.iter().any(|other| other.id == addr.id) {
                found.hints.push(addr);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::{RelayUrl, SecretKey};

    #[test]
    fn hints_use_only_invitation_relays_and_share_one_refresh_limit() {
        let trusted: RelayUrl = "https://localhost:4433".parse().unwrap();
        let other: RelayUrl = "https://localhost:4434".parse().unwrap();
        let directory = Directory::new(iroh::RelayMap::from_iter([trusted.clone()]));
        let mut found = Discovery::default();
        let addr = || EndpointAddr::new(SecretKey::generate().public());
        let direct = addr().with_ip_addr("127.0.0.1:9337".parse().unwrap());
        let allowed = addr().with_relay_url(trusted);
        directory.collect_hints(
            &mut found,
            vec![
                addr().with_relay_url(other.clone()),
                direct.clone().with_relay_url(other),
                allowed.clone(),
            ],
        );
        assert_eq!(found.hints.len(), 2);
        assert_eq!(found.hints, [direct, allowed]);
        for _ in 0..2 {
            let batch = (0..MAX_CANDIDATES)
                .map(|_| addr().with_ip_addr("127.0.0.1:9337".parse().unwrap()))
                .collect();
            directory.collect_hints(&mut found, batch);
            assert_eq!(found.hints.len(), MAX_CANDIDATES);
        }
    }
}
