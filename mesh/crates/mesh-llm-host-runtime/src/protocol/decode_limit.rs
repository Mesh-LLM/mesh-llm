//! Keeps bytes from a peer from decoding into far more memory than the peer sent.
//!
//! An empty repeated message takes 2 or 3 bytes on the wire and up to 2 KiB
//! once decoded, and prost has no limit on repeated fields. These checks add up
//! from the wire format alone, before decoding, what the messages would take.

use crate::proto::node as wire;
use anyhow::Result;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};
use prost::{DecodeError, Message};
use skippy_protocol::proto::stage;

/// Most memory the messages in a field may take, as a multiple of its bytes on
/// the wire. The smallest entry a node sends has its 32-byte id and a JSON
/// address and takes 16 times its size. One-letter model names, the worst case,
/// bring an entry to 25 times and a signed record to 29. Other lists and
/// text are not counted: the format keeps those under 20 times. The spare room
/// of the decoded lists isn't either, up to four slots for one message and twice
/// the messages in a long list: counting it would refuse valid records.
const MAX_GROWTH: usize = 32;

/// Most memory one message may take. In gossip the entries may take this much,
/// and again the bodies of the signed node records. This counts all lists with
/// their spare room, and all text. Full gossip from nodes with 40 models each
/// counts as 101 MB if the names have 30 letters. Only very short names leave
/// space for so many nodes, over 2,200, that some relayed entries no longer fit.
pub(crate) const MAX_MESSAGE_MEMORY: usize = 256 * 1024 * 1024;

/// A field that is a message or a list.
struct Field {
    tag: u32,
    kind: Kind,
}

enum Kind {
    /// One message, stored in the message around it.
    Message(&'static [Field]),
    /// A list of messages of this size, which doesn't include what they point to.
    Messages(usize, &'static [Field]),
    /// A list of other values of this size, one after the other on the wire.
    Values(usize),
    /// A list of numbers of this size, usually packed into one value on the wire.
    Numbers(usize),
}

const fn message(tag: u32, fields: &'static [Field]) -> Field {
    let kind = Kind::Message(fields);
    Field { tag, kind }
}

const fn messages<T>(tag: u32, fields: &'static [Field]) -> Field {
    let kind = Kind::Messages(size_of::<T>(), fields);
    Field { tag, kind }
}

/// A list of strings or bytes.
const fn texts(tag: u32) -> Field {
    let kind = Kind::Values(size_of::<String>());
    Field { tag, kind }
}

/// A map with text as keys. One entry already takes a tree node of 544 bytes,
/// and a hash table that grows holds the old and the new one for a moment.
const fn map(tag: u32) -> Field {
    let kind = Kind::Values(6 * size_of::<String>());
    Field { tag, kind }
}

const fn numbers<T>(tag: u32) -> Field {
    let kind = Kind::Numbers(size_of::<T>());
    Field { tag, kind }
}

const HARDWARE: &[Field] = &[messages::<wire::GpuInfo>(3, &[]), message(4, &[])];
const MODEL_METADATA: &[Field] = &[messages::<wire::SpecialToken>(12, &[])];
const EXPERTS: &[Field] = &[numbers::<u32>(3)];
const MOE: &[Field] = &[numbers::<u32>(6)];
const TOPOLOGY: &[Field] = &[message(1, MOE)];
const THINKING: &[Field] = &[texts(1)];
const SERVED_METADATA: &[Field] = &[
    message(14, THINKING),
    texts(16),
    texts(17),
    texts(18),
    messages::<wire::ModelSpecialty>(19, &[]),
];
const SERVED_MODEL: &[Field] = &[
    message(1, &[]),
    message(2, &[]),
    message(3, TOPOLOGY),
    message(5, SERVED_METADATA),
    messages::<wire::ChannelRequirement>(6, &[]),
];
const SUBPROTOCOL: &[Field] = &[texts(3)];
const RELEASE_KEYS: &[Field] = &[texts(2)];
const REQUIREMENTS: &[Field] = &[message(1, &[]), message(2, &[]), message(3, RELEASE_KEYS)];
const POLICY: &[Field] = &[message(4, REQUIREMENTS)];
const SIGNED_POLICY: &[Field] = &[message(2, POLICY)];
const CACHE_AFFINITY: &[Field] = &[messages::<wire::CacheAffinityEntry>(5, &[])];

const PEER_ANNOUNCEMENT: &[Field] = &[
    texts(9),
    texts(10),
    texts(11),
    messages::<wire::CompactModelMetadata>(12, MODEL_METADATA),
    message(13, EXPERTS),
    texts(15),
    messages::<wire::ModelDemandEntry>(20, &[]),
    map(21),
    texts(23),
    messages::<wire::ServedModelDescriptor>(25, SERVED_MODEL),
    messages::<wire::ServedModelIdentity>(26, &[]),
    messages::<wire::ModelRuntimeDescriptor>(27, &[]),
    message(28, &[]),
    message(33, HARDWARE),
    texts(35),
    messages::<wire::MeshSubprotocol>(37, SUBPROTOCOL),
    messages::<wire::AdvertisedModelThroughput>(44, &[]),
    message(46, SIGNED_POLICY),
    message(47, &[]),
    message(48, &[]),
    message(50, CACHE_AFFINITY),
    message(51, &[]),
    texts(52),
    messages::<wire::PluginKey>(53, &[]),
    messages::<wire::PluginKeyWithdrawal>(54, &[]),
    map(56),
];

const SIGNED_RECORD: &[Field] = &[message(3, &[])];

/// The tag of the peer entries in a frame.
const PEERS: u32 = 2;
/// The tag of the node id in a peer entry.
const ENDPOINT_ID: u32 = 1;

const GOSSIP_FRAME: &[Field] = &[
    messages::<wire::PeerAnnouncement>(PEERS, PEER_ANNOUNCEMENT),
    messages::<wire::SignedNodeRecord>(4, SIGNED_RECORD),
    messages::<wire::SignedCacheAffinity>(5, &[]),
];

const NODE_RECORD: &[Field] = &[
    messages::<wire::TransportAddr>(4, &[]),
    message(5, HARDWARE),
    texts(9),
    texts(10),
    messages::<wire::ServedModelDescriptor>(11, SERVED_MODEL),
    messages::<wire::ModelRuntimeDescriptor>(12, &[]),
    texts(13),
    texts(14),
    texts(15),
    message(17, EXPERTS),
    messages::<wire::MeshSubprotocol>(19, SUBPROTOCOL),
    messages::<wire::AdvertisedModelThroughput>(21, &[]),
    texts(22),
    message(23, &[]),
    message(24, SIGNED_POLICY),
    message(25, &[]),
    map(27),
];

const TUNNEL_MAP: &[Field] = &[messages::<wire::TunnelEntry>(2, &[])];

const PLUGIN: &[Field] = &[texts(4)];
const MODEL: &[Field] = &[message(5, &[]), message(6, &[])];
const CONFIG: &[Field] = &[
    message(2, &[]),
    messages::<wire::NodeModelEntry>(3, MODEL),
    messages::<wire::NodePluginEntry>(4, PLUGIN),
    message(6, REQUIREMENTS),
];
const APPROVAL: &[Field] = &[message(3, &[texts(1)])];
const APPLY_CONFIG: &[Field] = &[
    message(4, CONFIG),
    messages::<wire::OwnerControlPluginCommandApproval>(5, APPROVAL),
];
const MODEL_COMMAND: &[Field] = &[message(3, &[])];
const OWNER_REQUEST: &[Field] = &[
    message(2, &[]),
    message(3, &[]),
    message(4, APPLY_CONFIG),
    message(5, &[]),
    message(6, MODEL_COMMAND),
    message(7, MODEL_COMMAND),
    message(8, MODEL_COMMAND),
    message(9, MODEL_COMMAND),
    message(10, &[]),
];
const SNAPSHOT: &[Field] = &[message(4, CONFIG)];
const WATCH: &[Field] = &[message(1, &[]), message(2, SNAPSHOT), message(3, SNAPSHOT)];
const APPLIED: &[Field] = &[messages::<wire::ConfigDiagnostic>(6, &[])];
const INVENTORY: &[Field] = &[messages::<wire::OwnerControlInventoryEntry>(
    1,
    &[message(4, MODEL_METADATA)],
)];
const OWNER_RESPONSE: &[Field] = &[
    message(2, &[message(1, SNAPSHOT)]),
    message(3, WATCH),
    message(4, APPLIED),
    message(5, &[message(1, SNAPSHOT), message(2, INVENTORY)]),
    message(6, MODEL_COMMAND),
    message(7, MODEL_COMMAND),
    message(8, MODEL_COMMAND),
    message(9, MODEL_COMMAND),
    message(10, &[]),
];
const OWNER_CONTROL: &[Field] = &[
    message(2, &[message(1, &[])]),
    message(3, OWNER_REQUEST),
    message(4, OWNER_RESPONSE),
    message(5, &[]),
];

const ADMISSION_PROFILE: &[Field] = &[texts(8), texts(9), texts(10), texts(11)];
const ADMISSION: &[Field] = &[
    texts(6),
    messages::<stage::StageAdmissionSidecar>(7, &[]),
    messages::<stage::StageAdmissionProfile>(8, ADMISSION_PROFILE),
];
const LOAD_STAGE: &[Field] = &[
    message(11, &[]),
    message(18, &[]),
    message(19, &[]),
    message(38, &[]),
    message(43, ADMISSION),
    messages::<stage::StageTopologyStage>(48, &[]),
    message(50, &[numbers::<u32>(1), message(4, &[])]),
];
const STAGE_REQUEST: &[Field] = &[
    message(3, LOAD_STAGE),
    message(4, &[]),
    message(5, &[]),
    message(6, &[]),
    message(7, &[]),
    message(8, LOAD_STAGE),
];
const ACTIVATION_PART: &[Field] = &[numbers::<i64>(6), numbers::<u64>(7)];
const ACTIVATION_BOUNDARY: &[Field] = &[messages::<stage::ActivationPartDescriptor>(
    3,
    ACTIVATION_PART,
)];
const STAGE_STATUS: &[Field] = &[
    message(13, &[]),
    message(27, ACTIVATION_BOUNDARY),
    message(28, ACTIVATION_BOUNDARY),
    message(31, &[]),
    message(32, &[message(1, ADMISSION)]),
    message(37, &[numbers::<u32>(1), texts(3)]),
];
const LAYER_INVENTORY: &[Field] = &[
    messages::<stage::LayerRange>(5, &[]),
    messages::<stage::LayerRange>(6, &[]),
    messages::<stage::LayerRange>(7, &[]),
];
const STAGE_RESPONSE: &[Field] = &[
    message(2, &[message(2, STAGE_STATUS)]),
    message(3, LAYER_INVENTORY),
    message(4, &[messages::<stage::StageStatus>(1, STAGE_STATUS)]),
    message(5, &[message(2, &[])]),
];

pub(crate) fn decode_tunnel_map(buf: &[u8]) -> Result<wire::TunnelMap> {
    decode_within(TUNNEL_MAP, buf)
}

pub(crate) fn decode_owner_control(buf: &[u8]) -> Result<wire::OwnerControlEnvelope> {
    decode_within(OWNER_CONTROL, buf)
}

pub(crate) fn decode_stage_request(buf: &[u8]) -> Result<stage::StageControlRequest> {
    decode_within(STAGE_REQUEST, buf)
}

pub(crate) fn decode_stage_response(buf: &[u8]) -> Result<stage::StageControlResponse> {
    decode_within(STAGE_RESPONSE, buf)
}

/// Decodes a message that is all from one sender, so all of it is refused if it
/// would take too much. [`MAX_GROWTH`] isn't for these: a short but valid config
/// may grow more, and that does no harm.
fn decode_within<T: Message + Default>(fields: &[Field], buf: &[u8]) -> Result<T> {
    let size = decoded_size(buf, fields)?.total;
    anyhow::ensure!(
        size <= MAX_MESSAGE_MEMORY,
        "the message would take too much memory"
    );
    Ok(T::decode(buf)?)
}

/// Decodes a gossip frame without the entries about other nodes that would grow
/// past [`MAX_GROWTH`] or no longer fit in [`MAX_MESSAGE_MEMORY`]. The rest of
/// the frame still counts, because an honest node relays entries it got from
/// others: refusing its frames over one of them would cut it off from the mesh.
pub(crate) fn decode_gossip(sender: &[u8; 32], buf: &[u8]) -> Result<wire::GossipFrame> {
    decode_gossip_within(MAX_MESSAGE_MEMORY, sender, buf)
}

fn decode_gossip_within(
    memory: usize,
    sender: &[u8; 32],
    mut buf: &[u8],
) -> Result<wire::GossipFrame> {
    let mut frame = wire::GossipFrame::default();
    let mut memory_left = memory;
    let mut left_out = 0usize;
    while !buf.is_empty() {
        let start = buf;
        let (tag, _, value) = next_field(&mut buf)?;
        let entry = &start[..start.len() - buf.len()];
        let relayed = tag == PEERS && !describes(value, sender)?;
        // Nodes list themselves after the peers they relay, so relayed peers
        // leave a quarter for the sender's own entry and the signed records.
        let reserved = if relayed { memory / 4 } else { 0 };
        match size_within_growth(entry, GOSSIP_FRAME)? {
            Some(size) if size + reserved <= memory_left => {
                memory_left -= size;
                frame.merge(entry)?;
            }
            _ if relayed => left_out += 1,
            // Leaving out anything else would hide a second entry of the sender,
            // or how many signed records it sent.
            _ => anyhow::bail!("field {tag} would take too much memory"),
        }
    }
    if left_out > 0 {
        tracing::debug!(
            left_out,
            "gossip: ignoring entries that would take too much memory"
        );
    }
    Ok(frame)
}

/// Whether a peer entry is about the node with this id.
fn describes(mut peer: &[u8], id: &[u8; 32]) -> Result<bool, DecodeError> {
    let mut describes = false;
    while !peer.is_empty() {
        let (tag, _, value) = next_field(&mut peer)?;
        if tag == ENDPOINT_ID {
            describes = value == id;
        }
    }
    Ok(describes)
}

/// The memory the body of a signed node record takes once decoded, or `None` if
/// it is malformed or grows past [`MAX_GROWTH`].
pub(crate) fn node_record_memory(body: &[u8]) -> Option<usize> {
    let lists = size_within_growth(body, NODE_RECORD).ok()??;
    Some(size_of::<wire::NodeRecord>() + lists)
}

/// Whether the body of a signed cache affinity is well formed and stays within
/// [`MAX_GROWTH`]. It needs no total, because these are decoded one at a time.
pub(crate) fn cache_affinity_fits(body: &[u8]) -> bool {
    matches!(size_within_growth(body, CACHE_AFFINITY), Ok(Some(_)))
}

/// The total `buf` takes once decoded, or `None` if it grows past [`MAX_GROWTH`].
fn size_within_growth(buf: &[u8], fields: &[Field]) -> Result<Option<usize>, DecodeError> {
    let size = decoded_size(buf, fields)?;
    Ok((size.messages <= buf.len() * MAX_GROWTH).then_some(size.total))
}

#[derive(Default)]
struct DecodedSize {
    /// The messages in lists alone.
    messages: usize,
    /// At least everything: also other lists, their spare room, and text.
    total: usize,
}

/// What `buf` takes once decoded, on top of the message it is.
fn decoded_size(mut buf: &[u8], fields: &[Field]) -> Result<DecodedSize, DecodeError> {
    let mut size = DecodedSize::default();
    let mut last_tag = 0;
    while !buf.is_empty() {
        let (tag, wire_type, value) = next_field(&mut buf)?;
        // A list has 4 slots at first and doubles when full, so never more than
        // 2 per item and 2 extra. Parts of one list can be apart on the wire,
        // even in repeats of the message around it: each part gets the extra.
        let slots = |items: usize| 2 * items + if tag == last_tag { 0 } else { 2 };
        // The smallest text on the heap takes 8 bytes.
        let text = value.len().max(8);
        match fields.iter().find(|field| field.tag == tag) {
            Some(field) => match field.kind {
                Kind::Message(fields) => {
                    let nested = decoded_size(value, fields)?;
                    size.messages += nested.messages;
                    size.total += nested.total;
                }
                Kind::Messages(item, fields) => {
                    let nested = decoded_size(value, fields)?;
                    size.messages += item + nested.messages;
                    size.total += item * slots(1) + nested.total;
                }
                Kind::Values(item) => size.total += item * slots(1) + text,
                // Each number takes at least a byte on the wire.
                Kind::Numbers(item) => size.total += item * slots(value.len()),
            },
            None if wire_type == WireType::LengthDelimited => size.total += text,
            None => {}
        }
        last_tag = tag;
    }
    Ok(size)
}

/// Takes the next field off `buf`. Returns its tag, its wire type, and its value
/// without the length in front.
fn next_field<'a>(buf: &mut &'a [u8]) -> Result<(u32, WireType, &'a [u8]), DecodeError> {
    let (tag, wire_type) = decode_key(buf)?;
    let mut value = *buf;
    skip_field(wire_type, tag, buf, DecodeContext::default())?;
    value = &value[..value.len() - buf.len()];
    if wire_type == WireType::LengthDelimited {
        decode_varint(&mut value)?;
    }
    Ok((tag, wire_type, value))
}

#[cfg(test)]
mod tests;
