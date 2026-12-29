//! Held records that a peer's index names instead of sending them again.

use super::{Announcement, decode_cache_affinity, decode_node_record, relayed_record_announcement};
use crate::mesh::pre_admission::MAX_NAMED_RECORDS_BYTES;
use crate::proto::node::HopObservation;
use crate::protocol::sanitize_cache_affinity_for_ann;
use iroh::EndpointId;
use mesh_llm_membership::peer_index::{PeerEntry, PeerIndex};
use mesh_llm_membership::peer_state::PEER_STALE_SECS;
use mesh_llm_membership::signed_record::{HeldRecords, VerifiedRecord};
use mesh_llm_membership::state::MembershipState;
use mesh_llm_protocol::decode_limit::MAX_MESSAGE_MEMORY;
use rand::seq::SliceRandom;
use std::collections::HashSet;

/// How long a new record may take to reach the other nodes. After that, a node
/// that still lists an older one may be right: the peer's clock went back.
const NEWS_TRAVEL_MS: u64 = PEER_STALE_SECS * 1_000;

/// The held records that one frame names. They stay in the store until it's
/// their turn, so a frame that waits takes next to no memory.
#[derive(Default)]
pub(in crate::mesh) struct NamedRecords {
    records: Vec<NamedRecord>,
}

struct NamedRecord {
    id: EndpointId,
    held: PeerEntry,
    node_bytes: usize,
    /// The size of the cache record that the frame brought; 0 if it brought none.
    cache_bytes: usize,
    hop: Option<HopObservation>,
}

impl NamedRecord {
    /// What it would have taken in the frame.
    fn bytes(&self) -> usize {
        self.node_bytes + self.cache_bytes
    }
}

impl NamedRecords {
    /// The records in `held` that `remote` mentions with `index`. If it lists
    /// exactly the same record, it repeats what this node already verified. If
    /// it lists an older one, it has yet to hear of the held one, and the
    /// description of the peer in `unsigned` must not replace that. Without one,
    /// the older entry counts for nothing, as an older record does.
    pub(super) fn find(
        remote: EndpointId,
        index: &PeerIndex,
        unsigned: &HashSet<EndpointId>,
        held: &HeldRecords,
        now: u64,
    ) -> Self {
        if index.is_empty() {
            return Self::default();
        }
        let records = held
            .iter_fresh(now)
            .filter_map(|record| {
                let mine = PeerEntry::new(record, 0, None);
                let theirs = index.find(&mine)?;
                let header = record.header();
                let id = header.endpoint_id;
                let is_news = theirs.seq < header.seq
                    && now.abs_diff(header.issued_at_unix_ms) < NEWS_TRAVEL_MS
                    && unsigned.contains(&id);
                let counts = id != remote && (is_news || theirs.names_same_record(&mine));
                counts.then(|| NamedRecord {
                    id,
                    held: mine,
                    node_bytes: record.signed_bytes().len(),
                    cache_bytes: 0,
                    hop: theirs.hop(),
                })
            })
            .collect();
        Self { records }
    }

    pub(in crate::mesh) fn len(&self) -> usize {
        self.records.len()
    }

    pub(in crate::mesh) fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub(in crate::mesh) fn bytes(&self) -> usize {
        self.records.iter().map(NamedRecord::bytes).sum()
    }

    /// Leaves out what the frame describes itself, adds the cache records that it
    /// brought for the rest, and keeps what fits. Returns whom that describes.
    pub(super) fn settle(
        &mut self,
        described: impl Fn(&EndpointId) -> bool,
        cache_bytes: impl Fn(&EndpointId) -> usize,
    ) -> HashSet<EndpointId> {
        self.records.retain(|record| !described(&record.id));
        // If they are too many together, each exchange leaves out others.
        self.records.shuffle(&mut rand::rng());
        let mut room = MAX_NAMED_RECORDS_BYTES;
        self.records.retain_mut(|record| {
            record.cache_bytes = cache_bytes(&record.id);
            let left = room.checked_sub(record.bytes());
            room = left.unwrap_or(room);
            left.is_some()
        });
        self.records.iter().map(|record| record.id).collect()
    }

    /// Copies what is still held, and no more than was counted. A record that was
    /// replaced since then arrived with a mention of its own.
    pub(in crate::mesh) fn copy_from(self, state: &MembershipState, now: u64) -> Vec<HeldCopy> {
        self.records
            .into_iter()
            .filter_map(|named| {
                let node = state.node_records.fresh(&named.id, now)?;
                PeerEntry::new(node, 0, None)
                    .names_same_record(&named.held)
                    .then(|| HeldCopy {
                        node: node.clone(),
                        cache: state
                            .cache_affinity_records
                            .fresh(&named.id, now)
                            .filter(|cache| cache.signed_bytes().len() <= named.cache_bytes)
                            .cloned(),
                        hop: named.hop,
                    })
            })
            .collect()
    }
}

pub(in crate::mesh) struct HeldCopy {
    node: VerifiedRecord,
    cache: Option<VerifiedRecord>,
    hop: Option<HopObservation>,
}

impl HeldCopy {
    fn describe(self, remote: EndpointId, memory_left: &mut usize) -> Option<Announcement> {
        let id = self.node.endpoint_id();
        let body = decode_node_record(self.node.body(), memory_left).ok()?;
        let (addr, mut ann) = relayed_record_announcement(remote, id, &body, self.hop.as_ref())?;
        if let Some(cache) = self.cache {
            ann.cache_affinity = decode_cache_affinity(cache.body()).ok();
            ann.cache_affinity = sanitize_cache_affinity_for_ann(&ann);
        }
        Some((addr, ann))
    }
}

/// Rebuilds the announcements that the frame would have carried.
pub(in crate::mesh) fn describe_copies(
    remote: EndpointId,
    copies: Vec<HeldCopy>,
) -> Vec<Announcement> {
    let mut memory_left = MAX_MESSAGE_MEMORY;
    copies
        .into_iter()
        .filter_map(|copy| copy.describe(remote, &mut memory_left))
        .collect()
}

#[cfg(test)]
mod tests;
