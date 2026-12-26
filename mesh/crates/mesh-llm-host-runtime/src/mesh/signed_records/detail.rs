//! How much of what this node relays goes into one gossip frame.

use mesh_llm_membership::peer_index::{PeerEntry, PeerIndex};
use mesh_llm_membership::signed_record::CACHE_AFFINITY_RECORD;

#[derive(Clone, Copy)]
pub(in crate::mesh) enum Detail<'a> {
    /// Every copy. The other side may hold nothing, or not know the index.
    Full,
    /// The index alone, plus peers without a signed record.
    Index,
    /// The index, plus the copies that `theirs` shows to be missing.
    Missing { theirs: &'a PeerIndex },
    /// What follows a frame with only the index `sent`: the copies that
    /// `theirs` shows to be missing, and nothing about this node.
    Push {
        theirs: &'a PeerIndex,
        sent: &'a PeerIndex,
    },
}

/// The cache-affinity record held for a peer.
#[derive(Clone, Copy)]
pub(super) struct HeldCache {
    pub seq: u64,
    pub has_entries: bool,
}

/// What a frame carries about one peer.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Copies {
    pub signed: bool,
    pub unsigned: bool,
    pub cache: bool,
    pub listed: bool,
}

impl Detail<'_> {
    /// Whether the frame describes this node and peers without a signed record.
    pub(super) fn opens_exchange(self) -> bool {
        !matches!(self, Self::Push { .. })
    }

    /// The index to send. A push lists only what its copies need.
    pub(super) fn index_of(self, listed: Vec<PeerEntry>) -> Option<PeerIndex> {
        match self {
            Self::Full => None,
            Self::Index | Self::Missing { .. } => Some(PeerIndex::complete(listed)),
            Self::Push { .. } => Some(PeerIndex::partial(listed)),
        }
    }

    /// The copies of a peer whose signed record `mine` this node holds.
    ///
    /// Only an exact match proves that the other side has the peer. A receiver
    /// may refuse a signed record, for example while its clock is wrong, so
    /// every other peer keeps its unsigned copy.
    pub(super) fn copies(self, mine: &PeerEntry, cache: Option<HeldCache>) -> Copies {
        let (theirs, sent) = match self {
            Self::Full => {
                return Copies {
                    signed: true,
                    unsigned: true,
                    cache: true,
                    listed: false,
                };
            }
            Self::Index => {
                return Copies {
                    listed: true,
                    ..Copies::default()
                };
            }
            Self::Missing { theirs } => (theirs.find(mine), None),
            Self::Push { theirs, sent } => (theirs.find(mine), Some(sent)),
        };
        let matches = theirs.is_some_and(|theirs| theirs.names_same_record(mine));
        let signed = theirs.is_none_or(|theirs| theirs.seq < mine.seq);
        let cache = signed || cache_is_due(cache, theirs.map_or(0, |theirs| theirs.cache_seq));
        let listed = match sent {
            None => true,
            // The first frame named another record, or the receiver needs the
            // peer to apply its cache record to.
            Some(sent) => {
                matches
                    && (cache
                        || sent
                            .find(mine)
                            .is_some_and(|sent| !sent.names_same_record(mine)))
            }
        };
        Copies {
            signed,
            unsigned: !matches,
            cache,
            listed,
        }
    }
}

/// Every node signs new cache affinity twice a minute, even an empty one. Only
/// a copy that is one refresh behind, with entries on either side, is replaced.
fn cache_is_due(mine: Option<HeldCache>, their_seq: u64) -> bool {
    mine.is_some_and(|mine| {
        (mine.has_entries || their_seq != 0)
            && mine.seq.saturating_sub(their_seq) >= CACHE_AFFINITY_RECORD.refresh_ms
    })
}

#[cfg(test)]
mod tests;
