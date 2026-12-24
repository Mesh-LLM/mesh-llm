//! Keeps gossip bytes from a peer from decoding into far more memory than the
//! peer sent.
//!
//! An empty repeated message takes 2 or 3 bytes on the wire and up to 2 KiB
//! once decoded, and prost has no limit on repeated fields. These checks add up
//! from the wire format alone, before decoding, what the messages would take.

use crate::proto::node as wire;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};
use prost::{DecodeError, Message};

/// Most memory the messages in a field may take, as a multiple of its bytes on
/// the wire. The smallest entry a node sends has its 32-byte id and a JSON
/// address and takes 16 times its size. One-letter model names, the worst case,
/// bring an entry to 25 times and a signed record to 29. Strings and numbers
/// are not counted: the format keeps those under 20 times. The spare room of
/// the decoded lists isn't either, up to four slots for one message and twice
/// the messages in a long list: counting it would refuse valid records.
const MAX_GROWTH: usize = 32;

/// Most memory the entries of one gossip message may take, and again the bodies
/// of the signed node records in it. This does count the spare room and the
/// lists of text. A full message from nodes with 40 models each counts as 98 MB
/// if the names have 30 letters. Only very short names leave space for so many
/// nodes, over 2,200, that some relayed entries no longer fit.
pub(crate) const MAX_MESSAGE_MEMORY: usize = 256 * 1024 * 1024;

/// A field that holds messages, or leads to a repeated one.
struct MessageField {
    tag: u32,
    /// What one decoded message takes, without what it points to.
    size: usize,
    fields: &'static [MessageField],
}

const fn field<T>(tag: u32, fields: &'static [MessageField]) -> MessageField {
    MessageField {
        tag,
        size: size_of::<T>(),
        fields,
    }
}

const HARDWARE: &[MessageField] = &[field::<wire::GpuInfo>(3, &[])];
const MODEL_METADATA: &[MessageField] = &[field::<wire::SpecialToken>(12, &[])];
const SERVED_MODEL: &[MessageField] = &[field::<wire::ChannelRequirement>(6, &[])];
const CACHE_AFFINITY: &[MessageField] = &[field::<wire::CacheAffinityEntry>(5, &[])];

const PEER_ANNOUNCEMENT: &[MessageField] = &[
    field::<wire::CompactModelMetadata>(12, MODEL_METADATA),
    field::<wire::ModelDemandEntry>(20, &[]),
    field::<wire::ServedModelDescriptor>(25, SERVED_MODEL),
    field::<wire::ServedModelIdentity>(26, &[]),
    field::<wire::ModelRuntimeDescriptor>(27, &[]),
    field::<wire::HardwareInfo>(33, HARDWARE),
    field::<wire::MeshSubprotocol>(37, &[]),
    field::<wire::AdvertisedModelThroughput>(44, &[]),
    field::<wire::CacheAffinityAdvertisement>(50, CACHE_AFFINITY),
    field::<wire::PluginKey>(53, &[]),
    field::<wire::PluginKeyWithdrawal>(54, &[]),
];

const PEERS: u32 = 2;
const GOSSIP_FRAME: &[MessageField] = &[
    field::<wire::PeerAnnouncement>(PEERS, PEER_ANNOUNCEMENT),
    field::<wire::SignedNodeRecord>(4, &[]),
    field::<wire::SignedCacheAffinity>(5, &[]),
];

const NODE_RECORD: &[MessageField] = &[
    field::<wire::TransportAddr>(4, &[]),
    field::<wire::HardwareInfo>(5, HARDWARE),
    field::<wire::ServedModelDescriptor>(11, SERVED_MODEL),
    field::<wire::ModelRuntimeDescriptor>(12, &[]),
    field::<wire::MeshSubprotocol>(19, &[]),
    field::<wire::AdvertisedModelThroughput>(21, &[]),
];

/// Decodes a gossip frame without the entries that would grow past
/// [`MAX_GROWTH`] or no longer fit in [`MAX_MESSAGE_MEMORY`]. The rest of the
/// frame still counts, because an honest node relays entries it got from
/// others: refusing its frames over one of them would cut it off from the mesh.
pub(crate) fn decode_gossip(
    sender: &[u8; 32],
    buf: &[u8],
) -> Result<wire::GossipFrame, DecodeError> {
    decode_gossip_within(MAX_MESSAGE_MEMORY, sender, buf)
}

fn decode_gossip_within(
    memory: usize,
    sender: &[u8; 32],
    mut buf: &[u8],
) -> Result<wire::GossipFrame, DecodeError> {
    let mut frame = wire::GossipFrame::default();
    let mut memory_left = memory;
    let mut left_out = 0usize;
    while !buf.is_empty() {
        let start = buf;
        let (tag, wire_type) = decode_key(&mut buf)?;
        skip_field(wire_type, tag, &mut buf, DecodeContext::default())?;
        let entry = &start[..start.len() - buf.len()];
        // Nodes list themselves after the peers they relay, so relayed peers
        // leave a quarter for the sender's own entry and the signed records.
        let reserved = if tag == PEERS && !describes(entry, sender)? {
            memory / 4
        } else {
            0
        };
        match size_within_growth(entry, GOSSIP_FRAME)? {
            Some(size) if size + reserved <= memory_left => {
                memory_left -= size;
                frame.merge(entry)?;
            }
            _ => left_out += 1,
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

/// Whether a peer entry starts with this id, as the entries of every release do.
fn describes(mut entry: &[u8], id: &[u8; 32]) -> Result<bool, DecodeError> {
    decode_key(&mut entry)?;
    decode_varint(&mut entry)?;
    Ok(entry
        .strip_prefix(&[0x0a, 32])
        .is_some_and(|rest| rest.starts_with(id)))
}

/// Whether the body of a signed node record is well formed, stays within
/// [`MAX_GROWTH`], and fits in `memory_left`, which it is then taken from.
pub(crate) fn node_record_fits(body: &[u8], memory_left: &mut usize) -> bool {
    let Ok(Some(size)) = size_within_growth(body, NODE_RECORD) else {
        return false;
    };
    let fits = size <= *memory_left;
    if fits {
        *memory_left -= size;
    }
    fits
}

/// Whether the body of a signed cache affinity is well formed and stays within
/// [`MAX_GROWTH`]. It needs no total, because these are decoded one at a time.
pub(crate) fn cache_affinity_fits(body: &[u8]) -> bool {
    matches!(size_within_growth(body, CACHE_AFFINITY), Ok(Some(_)))
}

/// The total `buf` takes once decoded, or `None` if it grows past [`MAX_GROWTH`].
fn size_within_growth(buf: &[u8], fields: &[MessageField]) -> Result<Option<usize>, DecodeError> {
    let size = decoded_size(buf, fields)?;
    Ok((size.messages <= buf.len() * MAX_GROWTH).then_some(size.total))
}

#[derive(Default)]
struct DecodedSize {
    messages: usize,
    /// The same with the spare room of the lists, and with the lists of text.
    total: usize,
}

/// What `buf` takes once decoded.
fn decoded_size(mut buf: &[u8], fields: &[MessageField]) -> Result<DecodedSize, DecodeError> {
    let mut size = DecodedSize::default();
    let mut lengths = vec![0; fields.len()];
    while !buf.is_empty() {
        let (tag, wire_type) = decode_key(&mut buf)?;
        let mut value = buf;
        skip_field(wire_type, tag, &mut buf, DecodeContext::default())?;
        value = &value[..value.len() - buf.len()];
        if wire_type != WireType::LengthDelimited {
            continue;
        }
        if let Some(index) = fields.iter().position(|field| field.tag == tag) {
            decode_varint(&mut value)?;
            let field = &fields[index];
            let nested = decoded_size(value, field.fields)?;
            size.messages += field.size + nested.messages;
            size.total += field.size * new_slots(lengths[index]) + nested.total;
            lengths[index] += 1;
        } else {
            // Perhaps a text in a list, the only one in it at worst.
            size.total += new_slots(0) * size_of::<String>();
        }
    }
    Ok(size)
}

/// How many slots a list of `length` entries adds to take one more: 4 at first,
/// and as many as it has whenever it's full.
fn new_slots(length: usize) -> usize {
    match length {
        0 => 4,
        4.. if length.is_power_of_two() => length,
        _ => 0,
    }
}

#[cfg(test)]
mod tests;
