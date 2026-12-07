use super::{
    Directory, MAX_CONCURRENT_PROBES, REFRESH_AFTER,
    gossip::{Observation, PeerLink, observe},
};
use anyhow::{Result, anyhow, ensure};
use iroh::{Endpoint, EndpointAddr, EndpointId, TransportAddr};
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio::{task::JoinSet, time::Instant};

// Every hint selected for this refresh can start in the same batch, regardless of ID order.
pub(super) const MAX_HINTS: usize = MAX_CONCURRENT_PROBES;
const OPTIONAL_PROBE_BUDGET: Duration = Duration::from_secs(3);
const RETRY_AFTER: Duration = Duration::from_secs(30);

#[derive(Default)]
struct Discovery {
    peers: BTreeMap<EndpointId, Observation>,
    hints: BTreeMap<EndpointId, EndpointAddr>,
    failure: Option<anyhow::Error>,
    has_provider: bool,
}

impl Directory {
    pub(super) fn new(invite_relays: iroh::RelayMap) -> Self {
        Self {
            seeds: BTreeMap::new(),
            peers: BTreeMap::new(),
            scope: Default::default(),
            refreshed: None,
            invite_relays,
            retry_after: BTreeMap::new(),
            hint_offset: 0,
        }
    }

    pub(super) fn link(&self, id: EndpointId) -> Option<Arc<PeerLink>> {
        self.peers.get(&id).map(|peer| peer.link.clone())
    }

    pub(super) async fn refresh(&mut self, endpoint: &Endpoint, budget: Duration) -> Result<()> {
        ensure!(!endpoint.is_closed(), "node is not running");
        if self
            .refreshed
            .is_some_and(|last| last.elapsed() < REFRESH_AFTER)
            && self
                .peers
                .values()
                .all(|peer| peer.link.connection.close_reason().is_none())
        {
            return Ok(());
        }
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
        self.probe(endpoint, live, &mut found, start + budget / 2)
            .await;
        let seeds = self.seeds.values().cloned().collect();
        self.probe(endpoint, seeds, &mut found, deadline).await;
        let hints = std::mem::take(&mut found.hints).into_values().collect();
        self.probe(endpoint, hints, &mut found, deadline).await;
        self.hint_offset = self.hint_offset.wrapping_add(MAX_HINTS);
        if found.peers.is_empty() && !self.seeds.is_empty() {
            return Err(found
                .failure
                .unwrap_or_else(|| anyhow!("no mesh peer answered discovery")));
        }
        self.peers = found.peers;
        self.refreshed = Some(Instant::now());
        Ok(())
    }

    async fn probe(
        &mut self,
        endpoint: &Endpoint,
        addresses: Vec<EndpointAddr>,
        found: &mut Discovery,
        mut deadline: Instant,
    ) {
        let mut pending = addresses.into_iter();
        let mut probes = JoinSet::new();
        loop {
            if found.has_provider {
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
                // Outstanding probes dropped at the deadline also get a cooldown.
                self.retry_after.insert(id, Instant::now() + RETRY_AFTER);
                probes.spawn(async move {
                    (id, observe(&endpoint, addr, previous, &scope, offset).await)
                });
            }
            match tokio::time::timeout_at(deadline, probes.join_next()).await {
                Ok(Some(Ok((id, Ok((peer, hints)))))) => {
                    self.retry_after.remove(&id);
                    found.has_provider =
                        found.has_provider || super::catalog::has_available_model(&peer);
                    found.peers.insert(id, peer);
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
            if found.hints.len() >= MAX_HINTS {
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
            if !addr.addrs.is_empty() {
                found.hints.entry(addr.id).or_insert(addr);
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
        assert_eq!(found.hints[&direct.id], direct);
        assert_eq!(found.hints[&allowed.id], allowed);
        for _ in 0..2 {
            let batch = (0..MAX_HINTS)
                .map(|_| addr().with_ip_addr("127.0.0.1:9337".parse().unwrap()))
                .collect();
            directory.collect_hints(&mut found, batch);
            assert_eq!(found.hints.len(), MAX_HINTS);
        }
    }
}
