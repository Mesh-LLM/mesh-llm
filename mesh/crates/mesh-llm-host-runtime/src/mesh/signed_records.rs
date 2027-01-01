//! Signed records in gossip: signing this node's records, admitting the
//! records peers relay, and merging them with unsigned announcements.
//!
//! Two kinds are gossiped mesh-wide: the node record (the node's
//! self-description) and its cache-affinity evidence. Both are relayed
//! byte-for-byte. A signed genesis policy can require origin-signed relayed
//! records. Existing meshes retain the legacy compatibility path until their
//! operator explicitly creates a strict mesh.

use super::{Node, PeerAnnouncement};
use crate::mesh::requirements::current_time_unix_ms;
use crate::proto::node::{
    CacheAffinityAdvertisement as WireCacheAffinity, LatencySource, MeshSubprotocol, NodeRecord,
    SignedCacheAffinity, SignedNodeRecord,
};
use crate::protocol::node_record::{
    hop_observation_from_ann, node_record_from_wire_ann, node_record_to_local,
};
use crate::protocol::{
    InboundGossip, OutboundGossip, local_ann_to_proto_ann, proto_cache_affinity_to_local,
    sanitize_cache_affinity_for_ann,
};
use iroh::{EndpointAddr, EndpointId};
use mesh_llm_membership::peer_index::PeerEntry;
use mesh_llm_membership::signed_record::{
    CACHE_AFFINITY_RECORD, HeldRecords, NODE_RECORD, RecordAdmission, RecordError, RecordHeader,
    RecordSkip, VerifiedRecord,
};
use mesh_llm_membership::state::DirectSnapshot;
use mesh_llm_protocol::COMPACT_GOSSIP_SUBPROTOCOL;
use mesh_llm_protocol::decode_limit::{cache_affinity_fits, node_record_memory};
use mesh_llm_routing::cache_inventory::CacheAffinityAdvertisement;
use prost::Message;
use std::collections::HashMap;

type Announcement = (EndpointAddr, PeerAnnouncement);

mod detail;
mod named;
mod verification;
mod verification_cache;
pub(super) use detail::Detail;
use detail::HeldCache;
pub(super) use named::{NamedRecords, describe_copies};
pub(crate) use verification::VerificationGate;

impl Node {
    pub(super) async fn collect_outbound_gossip(&self) -> OutboundGossip {
        let _snapshot = self.gossip_snapshot.lock().await;
        self.collect_gossip(self.collect_announcements().await, Detail::Full)
            .await
    }

    /// Gossip for one peer, which knows its own state better than this node.
    pub(super) async fn collect_gossip_for(
        &self,
        remote: EndpointId,
        detail: Detail<'_>,
    ) -> OutboundGossip {
        let _snapshot = if detail.opens_exchange() {
            Some(self.gossip_snapshot.lock().await)
        } else {
            None
        };
        let mut announcements = self.collect_announcements().await;
        announcements.retain(|ann| ann.addr.id != remote);
        self.collect_gossip(announcements, detail).await
    }

    async fn collect_gossip(
        &self,
        announcements: Vec<PeerAnnouncement>,
        detail: Detail<'_>,
    ) -> OutboundGossip {
        let mut outbound = self.collect_signed_records(announcements, detail).await;
        if self.requires_signed_gossip().await {
            // The direct entry retains admission proof and plugin keys.
            // Third-party descriptions travel only as signed bytes.
            outbound
                .announcements
                .retain(|ann| ann.addr.id == self.id());
        }
        outbound
    }

    /// Gossip describing only this node: its own announcement and signed
    /// records, with no rebroadcast of other peers.
    pub(super) async fn collect_own_outbound_gossip(&self) -> OutboundGossip {
        let _snapshot = self.gossip_snapshot.lock().await;
        let local = self.snapshot_local_announcement_data().await;
        let announcements = vec![self.build_local_announcement(local)];
        self.collect_signed_records(announcements, Detail::Full)
            .await
    }

    /// This node's own records plus the held records `detail` asks for, of the
    /// peers we are rebroadcasting. Each relayed node record carries our latency
    /// view of that peer as unsigned hop data. While a verifier is loaded, only
    /// providers whose evidence it accepts are rebroadcast: an unverified
    /// provider, and any client, reach only their direct peers.
    async fn collect_signed_records(
        &self,
        mut announcements: Vec<PeerAnnouncement>,
        detail: Detail<'_>,
    ) -> OutboundGossip {
        let gate = self.evidence_gate().await;
        let manager = self.plugin_manager().await;
        let local_id = self.endpoint.id();
        let now = current_time_unix_ms();
        let local_wire = announcements
            .iter()
            .find(|ann| ann.addr.id == local_id && detail.opens_exchange())
            .map(|ann| (local_ann_to_proto_ann(ann), &ann.addr));
        let node_record = local_wire
            .as_ref()
            .map(|(wire, addr)| node_record_from_wire_ann(wire, addr));
        let cache_body = local_wire
            .as_ref()
            .and_then(|(wire, _)| wire.cache_affinity.as_ref())
            .map(Message::encode_to_vec);
        let signing_key =
            ed25519_dalek::SigningKey::from_bytes(&self.endpoint_secret_key.to_bytes());
        let mut state = self.state.lock().await;
        // Read under the state lock, which orders the signing, so the record
        // signed last carries the newest publication when collections race.
        let node_body = node_record.map(|mut record| {
            if let Some(manager) = &manager {
                record.peer_evidence = manager.peer_evidence().publications();
            }
            record.subprotocols.push(MeshSubprotocol {
                name: COMPACT_GOSSIP_SUBPROTOCOL.into(),
                major: 1,
                ..Default::default()
            });
            body_to_sign(state.node_records.local(), record, now)
        });
        if let Some(gate) = &gate {
            // Judged on the records relayed below, under the same lock, so a
            // replaced record is not relayed before its evidence is verified.
            announcements.retain(|ann| {
                ann.addr.id == local_id
                    || state.peers.get(&ann.addr.id).is_some_and(|peer| {
                        gate.relays(peer, state.node_records.fresh(&ann.addr.id, now))
                    })
            });
        }
        let mut node_records = Vec::with_capacity(announcements.len());
        let mut cache_records = Vec::with_capacity(announcements.len());
        if let Some(body) = node_body {
            let own = state.node_records.refresh_local(&signing_key, &body, now);
            node_records.push(node_record_wire(own, None));
        }
        if let Some(body) = cache_body {
            let own = state
                .cache_affinity_records
                .refresh_local(&signing_key, &body, now);
            cache_records.push(cache_affinity_wire(own));
        }
        let mut listed = Vec::new();
        announcements.retain(|ann| {
            if ann.addr.id == local_id {
                return detail.opens_exchange();
            }
            let cache = state.cache_affinity_records.fresh(&ann.addr.id, now);
            let Some(record) = state.node_records.fresh(&ann.addr.id, now) else {
                if detail.opens_exchange() {
                    cache_records.extend(cache.map(cache_affinity_wire));
                }
                return detail.opens_exchange();
            };
            let held_cache = cache.map(|record| HeldCache {
                seq: record.header().seq,
                has_entries: ann
                    .cache_affinity
                    .as_ref()
                    .is_some_and(|cache| !cache.entries.is_empty()),
            });
            let entry = PeerEntry::new(record, listed_cache_seq(held_cache), direct_latency(ann));
            let copies = detail.copies(&entry, held_cache);
            if copies.signed {
                node_records.push(node_record_wire(
                    record,
                    Some(hop_observation_from_ann(ann)),
                ));
            }
            if copies.cache {
                cache_records.extend(cache.map(cache_affinity_wire));
            }
            if copies.listed {
                listed.push(entry);
            }
            copies.unsigned
        });
        OutboundGossip {
            announcements,
            signed_records: node_records,
            signed_cache_affinity: cache_records,
            peer_index: detail.index_of(listed),
        }
    }

    pub(super) async fn requires_signed_gossip(&self) -> bool {
        self.requirement_mesh_state.lock().await.as_ref().map_or(
            self.local_mesh_requirements.require_signed_gossip,
            |state| state.policy.requirements.require_signed_gossip,
        )
    }

    /// Strict meshes, and nodes that verify peer evidence, accept unsigned data
    /// only from the authenticated origin.
    pub(super) async fn accepts_only_signed_gossip(&self) -> bool {
        self.requires_signed_gossip().await || self.has_peer_evidence_verifier().await
    }

    pub(super) async fn resolve_inbound_gossip(
        &self,
        remote: EndpointId,
        inbound: InboundGossip,
    ) -> (Vec<Announcement>, NamedRecords) {
        let (announcements, named, _) = self.resolve_gossip_records(remote, inbound, None).await;
        (announcements, named)
    }

    /// Verify off the membership lock and commit against the current sequence.
    /// The records that the index names are for `apply_named_records`.
    pub(super) async fn resolve_gossip_records(
        &self,
        remote: EndpointId,
        mut inbound: InboundGossip,
        connection_id: Option<usize>,
    ) -> (Vec<Announcement>, NamedRecords, Option<DirectSnapshot>) {
        // Only a peer this node would relay describes other nodes, so a
        // client cannot plant peers here for this node to dial and report on.
        if !self.relays_peer(remote).await {
            keep_only_records_of(remote, &mut inbound);
        }
        let strict_mesh = self.requires_signed_gossip().await;
        let strict = self.accepts_only_signed_gossip().await;
        let describes_sender = inbound
            .announcements
            .iter()
            .any(|(addr, _)| addr.id == remote);
        let record_count = inbound.signed_records.len();
        let cache_count = inbound.signed_cache_affinity.len();
        let prepared = self.prepare_gossip_records(remote, &mut inbound).await;
        let verification_completed = prepared.is_some();
        let mut prepared = prepared.unwrap_or_default();
        let snapshot = connection_id.map(|connection_id| DirectSnapshot {
            connection_id,
            seq: prepared.direct_route_sequence(remote, &inbound.announcements),
        });
        let local_id = self.endpoint.id();
        let (mut node_records, cache_affinity, named, named_ids) = {
            let mut state = self.state.lock().await;
            let now = current_time_unix_ms();
            // A late stream must not replace the sender's newer relayed copy
            // either. Its descriptions of third parties remain independent.
            let stale = snapshot.is_some_and(|s| state.stale_direct_snapshot(&remote, s));
            if stale {
                prepared
                    .nodes
                    .retain(|node| node.record.endpoint_id() != remote);
                prepared
                    .caches
                    .retain(|(record, _)| record.endpoint_id() != remote);
            } else if let Some(snapshot) = snapshot.filter(|s| s.seq.is_some()) {
                state.direct_snapshots.insert(remote, snapshot);
            }
            let node_records = admit_node_records(
                &mut state.node_records,
                local_id,
                remote,
                prepared.nodes,
                now,
            );
            let cache_affinity = admit_cache_affinity(
                &mut state.cache_affinity_records,
                local_id,
                remote,
                prepared.caches,
                now,
            );
            // A sender that no longer signs its own records (for example, it
            // was downgraded) is described only by its unsigned entry, so
            // stop relaying the records we hold for it.
            let may_forget = !strict_mesh && verification_completed && describes_sender && !stale;
            if may_forget && !prepared.sender_node_record_present {
                state.direct_snapshots.remove(&remote);
                state.node_records.remove(&remote);
            }
            if may_forget && !prepared.sender_cache_record_present {
                state.cache_affinity_records.remove(&remote);
            }
            let named = inbound.peer_index.take().map(|index| {
                let unsigned = inbound.announcements.iter().map(|(addr, _)| addr.id);
                let unsigned = unsigned.filter(|_| !strict).collect();
                NamedRecords::find(remote, &index, &unsigned, &state.node_records, now)
            });
            let mut named = named.unwrap_or_default();
            let named_ids = named.settle(
                |id| node_records.replacements.contains_key(id),
                |id| {
                    let held = state.cache_affinity_records.fresh(id, now);
                    held.filter(|_| cache_affinity.advertisements.contains_key(id))
                        .map_or(0, |record| record.signed_bytes().len())
                },
            );
            (node_records, cache_affinity, named, named_ids)
        };
        let unsigned_received = inbound.announcements.len();
        inbound
            .announcements
            .retain(|(addr, _)| !named_ids.contains(&addr.id));
        let mut announcements = merge_unsigned(
            remote,
            strict,
            inbound.announcements,
            &mut node_records.replacements,
        );
        let unsigned_applied = announcements.len();
        let relayed_records_applied = node_records.replacements.len();
        announcements.extend(node_records.replacements.into_values());
        apply_signed_cache_affinity(&mut announcements, &cache_affinity.advertisements);
        tracing::debug!(
            sender = %remote.fmt_short(),
            records = record_count,
            records_named = named.len(),
            relayed_records_applied,
            cache_affinity_records = cache_count,
            cache_affinity_applied = cache_affinity.advertisements.len(),
            unsigned_received,
            unsigned_applied,
            "gossip: resolved signed records"
        );
        (announcements, named, snapshot)
    }
}

/// Drops the records `sender` relays about other nodes before any signature
/// work, keeping only its records about itself.
fn keep_only_records_of(sender: EndpointId, inbound: &mut InboundGossip) {
    let from_sender = |kind, signed: &[u8]| {
        RecordHeader::parse(kind, signed).is_ok_and(|header| header.endpoint_id == sender)
    };
    inbound
        .signed_records
        .retain(|wire| from_sender(&NODE_RECORD, &wire.signed));
    inbound
        .signed_cache_affinity
        .retain(|wire| from_sender(&CACHE_AFFINITY_RECORD, &wire.signed));
    inbound.peer_index = None;
}

fn listed_cache_seq(cache: Option<HeldCache>) -> u64 {
    cache
        .filter(|cache| cache.has_entries)
        .map_or(0, |cache| cache.seq)
}

/// This node's own measurement of a peer, never one it was told.
fn direct_latency(ann: &PeerAnnouncement) -> Option<(u32, u32)> {
    let age = u32::try_from(ann.latency_age_ms?).unwrap_or(u32::MAX);
    (ann.latency_source? == LatencySource::Direct).then_some((ann.latency_ms?, age))
}

/// Throughput changes with every request a node serves. A change to nothing
/// else waits until the last signature is a minute old, so that the relays'
/// copies stay equal. Direct peers read it from the unsigned entry at once.
const THROUGHPUT_SIGNING_INTERVAL_MS: u64 = 60_000;

fn body_to_sign(held: Option<&VerifiedRecord>, record: NodeRecord, now: u64) -> Vec<u8> {
    if let Some(held) = held
        // Receivers refuse a record from the future, so that one can't stay.
        && now
            .checked_sub(held.header().issued_at_unix_ms)
            .is_some_and(|age| age < THROUGHPUT_SIGNING_INTERVAL_MS)
        && let Ok(mut signed) = NodeRecord::decode(held.body())
    {
        signed.throughput.clone_from(&record.throughput);
        if signed == record {
            return held.body().to_vec();
        }
    }
    record.encode_to_vec()
}

fn node_record_wire(
    record: &VerifiedRecord,
    hop: Option<crate::proto::node::HopObservation>,
) -> SignedNodeRecord {
    SignedNodeRecord {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
        hop,
    }
}

fn cache_affinity_wire(record: &VerifiedRecord) -> SignedCacheAffinity {
    SignedCacheAffinity {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
    }
}

/// Keeps each unsigned entry unless an accepted record replaces it. A
/// replaced entry still lends its cache affinity to the record-derived
/// announcement, for senders that do not sign cache affinity.
fn merge_unsigned(
    remote: EndpointId,
    strict: bool,
    unsigned: Vec<Announcement>,
    replacements: &mut HashMap<EndpointId, Announcement>,
) -> Vec<Announcement> {
    let mut kept = Vec::with_capacity(unsigned.len());
    for (addr, ann) in unsigned {
        if strict && addr.id != remote {
            continue;
        }
        match replacements.get_mut(&addr.id) {
            Some((_, from_record)) if addr.id != remote => {
                from_record.cache_affinity = ann.cache_affinity;
            }
            _ => kept.push((addr, ann)),
        }
    }
    kept
}

/// Signed cache affinity replaces whatever unsigned copy an announcement
/// carries, then gets the same routable-model filter as unsigned evidence.
fn apply_signed_cache_affinity(
    announcements: &mut [Announcement],
    signed: &HashMap<EndpointId, CacheAffinityAdvertisement>,
) {
    for (addr, ann) in announcements {
        if let Some(advertisement) = signed.get(&addr.id) {
            ann.cache_affinity = Some(advertisement.clone());
            ann.cache_affinity = sanitize_cache_affinity_for_ann(ann);
        }
    }
}

struct AdmittedNodeRecords {
    /// Announcements rebuilt from accepted records about nodes other than
    /// the sender. Each replaces the frame's unsigned entry for that node.
    replacements: HashMap<EndpointId, Announcement>,
}

fn admit_node_records(
    held: &mut HeldRecords,
    local_id: EndpointId,
    remote: EndpointId,
    records: Vec<verification::PreparedNode>,
    now: u64,
) -> AdmittedNodeRecords {
    let mut admitted = AdmittedNodeRecords {
        replacements: HashMap::new(),
    };
    for wire in records {
        let admission = held.admit_verified(local_id, remote, wire.record, wire.body, now);
        match admission {
            RecordAdmission::Accepted { record, body } => {
                let id = record.endpoint_id();
                if id != remote
                    && let Some(entry) =
                        relayed_record_announcement(remote, id, &body, wire.hop.as_ref())
                {
                    admitted.replacements.insert(id, entry);
                }
            }
            RecordAdmission::Skipped {
                endpoint_id,
                reason,
            } => {
                log_skipped_record("node record", remote, endpoint_id, reason);
            }
        }
    }
    admitted
}

struct AdmittedCacheAffinity {
    advertisements: HashMap<EndpointId, CacheAffinityAdvertisement>,
}

fn admit_cache_affinity(
    held: &mut HeldRecords,
    local_id: EndpointId,
    remote: EndpointId,
    records: Vec<(VerifiedRecord, CacheAffinityAdvertisement)>,
    now: u64,
) -> AdmittedCacheAffinity {
    let mut admitted = AdmittedCacheAffinity {
        advertisements: HashMap::new(),
    };
    for (record, body) in records {
        let admission = held.admit_verified(local_id, remote, record, body, now);
        match admission {
            RecordAdmission::Accepted { record, body } => {
                let id = record.endpoint_id();
                admitted.advertisements.insert(id, body);
            }
            RecordAdmission::Skipped {
                endpoint_id,
                reason,
            } => {
                log_skipped_record("cache affinity", remote, endpoint_id, reason);
            }
        }
    }
    admitted
}

fn decode_node_record(
    body: &[u8],
    memory_left: &mut usize,
) -> Result<Box<NodeRecord>, RecordError> {
    let memory = node_record_memory(body)
        .filter(|memory| *memory <= *memory_left)
        .ok_or(RecordError::Decode)?;
    let record = NodeRecord::decode(body).map_err(|_| RecordError::Decode)?;
    mesh_llm_protocol::protocol::validate_node_record(&record).map_err(|_| RecordError::Decode)?;
    // Only a record that is kept goes on taking memory.
    *memory_left -= memory;
    Ok(Box::new(record))
}

/// Applies the same bounds and freshness checks as unsigned cache affinity.
fn decode_cache_affinity(body: &[u8]) -> Result<CacheAffinityAdvertisement, RecordError> {
    if !cache_affinity_fits(body) {
        return Err(RecordError::Decode);
    }
    let advertisement = WireCacheAffinity::decode(body).map_err(|_| RecordError::Decode)?;
    proto_cache_affinity_to_local(&advertisement).ok_or(RecordError::Decode)
}

fn relayed_record_announcement(
    remote: EndpointId,
    id: EndpointId,
    body: &NodeRecord,
    hop: Option<&crate::proto::node::HopObservation>,
) -> Option<Announcement> {
    let entry = node_record_to_local(id, body, hop);
    if entry.is_none() {
        tracing::debug!(
            peer = %id.fmt_short(),
            relay = %remote.fmt_short(),
            "gossip: signed node record could not be converted"
        );
    }
    entry
}

fn log_malformed_record(kind: &'static str, remote: EndpointId, error: RecordError) {
    tracing::debug!(
        relay = %remote.fmt_short(),
        kind,
        %error,
        "gossip: ignoring malformed signed record"
    );
}

fn log_skipped_record(
    kind: &'static str,
    remote: EndpointId,
    peer: EndpointId,
    reason: RecordSkip,
) {
    match reason {
        RecordSkip::OwnRecord | RecordSkip::Superseded => {}
        RecordSkip::Expired | RecordSkip::Invalid(RecordError::Decode) => tracing::debug!(
            peer = %peer.fmt_short(),
            relay = %remote.fmt_short(),
            kind,
            ?reason,
            "gossip: ignoring stale or unusable signed record"
        ),
        RecordSkip::Invalid(error) => tracing::warn!(
            peer = %peer.fmt_short(),
            relay = %remote.fmt_short(),
            kind,
            %error,
            "gossip: rejecting invalid signed record"
        ),
    }
}
