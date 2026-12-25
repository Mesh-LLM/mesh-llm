//! The peer index of a gossip frame (`GossipFrame.peer_index`): which signed
//! node record the sender holds for each peer it relays, without the record.

use crate::signed_record::VerifiedRecord;
use mesh_llm_protocol::proto::node::{
    HopObservation, LatencySource, SignedCacheAffinity, SignedNodeRecord,
};

const ENTRY_LEN: usize = 64;
const COMPLETE: u8 = 1;
const NOT_MEASURED: u32 = u32::MAX;
/// The tag comes from the half of the signature that covers the record. The
/// first half depends only on the signer's nonce, so a signer could repeat it.
const TAG_START: usize = 32;
/// A node that relays more peers than this sends them as full records.
const MAX_SENT_ENTRIES: usize = 32_768;

/// One peer in an index: which signed node record the sender holds of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerEntry {
    id: [u8; 32],
    pub seq: u64,
    tag: [u8; 8],
    /// Sequence of the held cache-affinity record; 0 if there is none worth sending.
    pub cache_seq: u64,
    /// The sender's own latency measurement of the peer and its age, in ms.
    direct_latency: Option<(u32, u32)>,
}

impl PeerEntry {
    pub fn new(
        record: &VerifiedRecord,
        cache_seq: u64,
        direct_latency: Option<(u32, u32)>,
    ) -> Self {
        Self {
            id: *record.endpoint_id().as_bytes(),
            seq: record.header().seq,
            tag: std::array::from_fn(|i| record.signature()[TAG_START + i]),
            cache_seq,
            direct_latency,
        }
    }

    /// Whether both entries name the same signed record.
    pub fn names_same_record(&self, other: &Self) -> bool {
        (self.id, self.seq, self.tag) == (other.id, other.seq, other.tag)
    }

    /// The hop data a full record would have carried. Only a direct
    /// measurement counts as proof of contact, so nothing else is listed.
    pub fn hop(&self) -> Option<HopObservation> {
        self.direct_latency.map(|(latency, age)| HopObservation {
            latency_ms: Some(latency),
            latency_source: Some(LatencySource::Direct as i32),
            latency_age_ms: Some(age),
            latency_observer_id: Vec::new(),
        })
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        let (latency, age) = self.direct_latency.unwrap_or((NOT_MEASURED, 0));
        out.extend_from_slice(&self.id);
        out.extend_from_slice(&self.seq.to_be_bytes());
        out.extend_from_slice(&self.tag);
        out.extend_from_slice(&self.cache_seq.to_be_bytes());
        out.extend_from_slice(&latency.to_be_bytes());
        out.extend_from_slice(&age.to_be_bytes());
    }

    fn decode(bytes: &[u8; ENTRY_LEN]) -> Self {
        let field = |at: usize| -> [u8; 8] { std::array::from_fn(|i| bytes[at + i]) };
        let latency = u64::from_be_bytes(field(56));
        let (latency, age) = ((latency >> 32) as u32, latency as u32);
        Self {
            id: std::array::from_fn(|i| bytes[i]),
            seq: u64::from_be_bytes(field(32)),
            tag: field(40),
            cache_seq: u64::from_be_bytes(field(48)),
            direct_latency: (latency != NOT_MEASURED).then_some((latency, age)),
        }
    }
}

/// Entries sorted by id, at most one per peer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PeerIndex {
    complete: bool,
    entries: Vec<PeerEntry>,
}

impl PeerIndex {
    /// An index of every signed record the sender would relay. Too many
    /// entries leave it empty and incomplete.
    pub fn complete(entries: Vec<PeerEntry>) -> Self {
        if entries.len() > MAX_SENT_ENTRIES {
            return Self::default();
        }
        Self {
            complete: true,
            ..Self::partial(entries)
        }
    }

    pub fn partial(mut entries: Vec<PeerEntry>) -> Self {
        entries.sort_by_key(|entry| entry.id);
        entries.dedup_by_key(|entry| entry.id);
        Self {
            complete: false,
            entries,
        }
    }

    /// The records a frame carries in full, named without verifying them: a
    /// sender can only misstate what it holds itself.
    pub fn of_records(nodes: &[SignedNodeRecord], caches: &[SignedCacheAffinity]) -> Self {
        let mut index = Self::partial(
            nodes
                .iter()
                .filter_map(|record| {
                    let (id, seq) = id_and_seq(&record.signed)?;
                    Some(PeerEntry {
                        id,
                        seq,
                        tag: *record.signature.get(TAG_START..)?.first_chunk()?,
                        cache_seq: 0,
                        direct_latency: None,
                    })
                })
                .collect(),
        );
        for (id, seq) in caches.iter().filter_map(|cache| id_and_seq(&cache.signed)) {
            if let Ok(at) = index.position(&id) {
                index.entries[at].cache_seq = seq;
            }
        }
        index
    }

    /// Whether a peer that is not listed is one the sender lacks.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entry for the peer that `entry` is about.
    pub fn find(&self, entry: &PeerEntry) -> Option<&PeerEntry> {
        self.position(&entry.id).ok().map(|at| &self.entries[at])
    }

    fn position(&self, id: &[u8; 32]) -> Result<usize, usize> {
        self.entries.binary_search_by(|entry| entry.id.cmp(id))
    }

    /// Makes each entry that names an older record than `other` lists name that one.
    pub fn raise_older_to(&mut self, other: &Self) {
        for entry in &mut self.entries {
            if let Some(newer) = other.find(entry).filter(|it| it.seq > entry.seq) {
                (entry.seq, entry.tag) = (newer.seq, newer.tag);
            }
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + self.entries.len() * ENTRY_LEN);
        out.push(if self.complete { COMPLETE } else { 0 });
        for entry in &self.entries {
            entry.encode_into(&mut out);
        }
        out
    }

    /// `None` for anything malformed, which counts as a frame without an index.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (flags, entries) = bytes.split_first()?;
        let (entries, []) = entries.as_chunks::<ENTRY_LEN>() else {
            return None;
        };
        let entries: Vec<_> = entries.iter().map(PeerEntry::decode).collect();
        entries.is_sorted_by(|a, b| a.id < b.id).then_some(Self {
            complete: flags & COMPLETE != 0,
            entries,
        })
    }
}

/// The start of a signed record's header. Read without parsing the id as a
/// key, which would cost a sender nothing and this node a curve operation.
fn id_and_seq(signed: &[u8]) -> Option<([u8; 32], u64)> {
    let (id, rest) = signed.split_first_chunk::<32>()?;
    Some((*id, u64::from_be_bytes(*rest.first_chunk::<8>()?)))
}

#[cfg(test)]
mod tests;
