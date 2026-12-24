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

const GOSSIP_FRAME: &[MessageField] = &[
    field::<wire::PeerAnnouncement>(2, PEER_ANNOUNCEMENT),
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
/// [`MAX_GROWTH`]. The rest of the frame still counts, because an honest node
/// relays entries it got from others: refusing its frames over one of them
/// would cut it off from the mesh.
pub(crate) fn decode_gossip(mut buf: &[u8]) -> Result<wire::GossipFrame, DecodeError> {
    let mut frame = wire::GossipFrame::default();
    let mut left_out = 0usize;
    while !buf.is_empty() {
        let start = buf;
        let (tag, wire_type) = decode_key(&mut buf)?;
        skip_field(wire_type, tag, &mut buf, DecodeContext::default())?;
        let entry = &start[..start.len() - buf.len()];
        if fits(entry, GOSSIP_FRAME)? {
            frame.merge(entry)?;
        } else {
            left_out += 1;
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

/// Whether the body of a signed node record is well formed and stays within
/// [`MAX_GROWTH`].
pub(crate) fn node_record_fits(body: &[u8]) -> bool {
    fits(body, NODE_RECORD).unwrap_or(false)
}

/// Like [`node_record_fits`], for the body of a signed cache affinity.
pub(crate) fn cache_affinity_fits(body: &[u8]) -> bool {
    fits(body, CACHE_AFFINITY).unwrap_or(false)
}

fn fits(buf: &[u8], fields: &[MessageField]) -> Result<bool, DecodeError> {
    Ok(decoded_size(buf, fields)? <= buf.len() * MAX_GROWTH)
}

/// What the messages in `buf` take once decoded.
fn decoded_size(mut buf: &[u8], fields: &[MessageField]) -> Result<usize, DecodeError> {
    let mut size = 0;
    while !buf.is_empty() {
        let (tag, wire_type) = decode_key(&mut buf)?;
        let mut value = buf;
        skip_field(wire_type, tag, &mut buf, DecodeContext::default())?;
        value = &value[..value.len() - buf.len()];
        if wire_type == WireType::LengthDelimited
            && let Some(field) = fields.iter().find(|field| field.tag == tag)
        {
            decode_varint(&mut value)?;
            size += field.size + decoded_size(value, field.fields)?;
        }
    }
    Ok(size)
}

#[cfg(test)]
mod tests;
