//! Decode limits for the host's tunnel and Skippy stage messages.

use super::*;
use skippy_protocol::proto::stage;

#[cfg(test)]
mod tests;

const TUNNEL_MAP: &[Field] = &[messages::<wire::TunnelEntry>(2, &[])];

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

pub fn decode_tunnel_map(buf: &[u8]) -> Result<wire::TunnelMap> {
    decode_within(TUNNEL_MAP, buf)
}

pub fn decode_stage_request(buf: &[u8]) -> Result<stage::StageControlRequest> {
    decode_within(STAGE_REQUEST, buf)
}

pub fn decode_stage_response(buf: &[u8]) -> Result<stage::StageControlResponse> {
    decode_within(STAGE_RESPONSE, buf)
}

/// Decodes a message that is all from one sender, so all of it is refused if it
/// would take too much. [`MAX_GROWTH`] isn't for these: a short but valid message
/// may grow more, and that does no harm.
fn decode_within<T: Message + Default>(fields: &[Field], buf: &[u8]) -> Result<T> {
    let size = decoded_size(buf, fields)?.total;
    anyhow::ensure!(
        size <= MAX_MESSAGE_MEMORY,
        "the message would take too much memory"
    );
    Ok(T::decode(buf)?)
}
