//! Device-resident draft token chain for the native MTP speculative round.
//!
//! `MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on` keeps the M=1 draft steps of one round
//! on the device: step `k` writes its greedy record into slot `k` of a small
//! per-round buffer, `native_mtp_proposal_token` turns the selected shortlist row
//! into its target token id in the same slot, and step `k + 1` embeds that id
//! straight from the slot. The round reads every slot in one download before
//! verify. This is the default (w74: draft 2.05 -> 1.98 ms/round, identical tokens);
//! `off` keeps the per-step selector drain, 16-byte readback and host token upload. The same selection and draft kernels run on the same inputs
//! either way, so proposals are identical; the host checks each record, flag and id
//! after the batched download.
//!
//! A record that is not a finite in-range selection (every proposal logit
//! nonfinite leaves its row at `u32::MAX`) never indexes the map: the kernel writes
//! the in-vocabulary placeholder id 0 and a rejected flag, so the next step's
//! embedding stays in range, and `decode_proposals` fails the round with the same
//! error as host selection.

use super::{PROPOSAL_ROWS, VOCABULARY};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    resident_greedy,
};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use std::{ffi::c_void, sync::OnceLock};

const ENV: &str = "MESH_SPECIALIZE_MTP_DEVICE_TOKENS";
const TOKEN_KERNEL: &str = "native_mtp_proposal_token";

/// Draft steps one chain can hold (four slots cover MTP4's three steps and MTP5).
pub(super) const MAX_STEPS: usize = 4;
/// Bytes per slot: the 16-byte greedy record, the 4-byte target id and the 4-byte
/// flag `native_mtp_proposal_token` writes, and 8 reserved bytes that keep every
/// record 16-byte aligned (never written or decoded).
const SLOT_BYTES: usize = 32;
const RECORD_OFFSET: usize = 0;
const RECORD_BYTES: usize = 16;
const ID_OFFSET: usize = 16;
const FLAG_OFFSET: usize = 20;
/// The kernel's flag for an id read from the map (`REJECTED`, 1, means placeholder).
const FLAG_ACCEPTED: u32 = 0;

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(other) => bail!("{ENV} must be on or off (found {other:?})"),
    }
}

/// Process-fixed device token chain switch.
pub(super) fn enabled() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(format!("{ENV}: {error}")),
    });
    parsed.clone().map_err(|error| anyhow!(error))
}

/// The slot whose id step `step` embeds: `None` for the first step, which takes
/// the round's cached proposal from the host.
pub(super) fn input_slot(step: usize) -> Option<usize> {
    step.checked_sub(1)
}

fn slot_offset(slot: usize) -> Result<usize> {
    ensure!(
        slot < MAX_STEPS,
        "device token slot {slot} exceeds {MAX_STEPS}"
    );
    Ok(slot * SLOT_BYTES)
}

/// Bytes of the batched readback for `steps` draft steps.
fn readback_bytes(steps: usize) -> Result<usize> {
    ensure!(
        (1..=MAX_STEPS).contains(&steps),
        "device token chain takes 1..={MAX_STEPS} draft steps (found {steps})"
    );
    Ok(steps * SLOT_BYTES)
}

/// Device addresses of one slot's lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ChainSlot {
    pub(super) record: u64,
    pub(super) id: u64,
    pub(super) flag: u64,
}

fn slot_lanes(base: u64, slot: usize) -> Result<ChainSlot> {
    let start = base
        .checked_add(u64::try_from(slot_offset(slot)?)?)
        .context("device token slot address overflows")?;
    let lane = |offset: usize| -> Result<u64> {
        start
            .checked_add(u64::try_from(offset)?)
            .context("device token lane address overflows")
    };
    Ok(ChainSlot {
        record: lane(RECORD_OFFSET)?,
        id: lane(ID_OFFSET)?,
        flag: lane(FLAG_OFFSET)?,
    })
}

/// One round's slots. The record, id and flag lanes of a used slot are written by
/// its step before they are read, so the buffer needs no initialization.
pub(in crate::kernels::cuda) struct TokenChain<'ctx> {
    buffer: Buffer<'ctx>,
    steps: usize,
}

impl<'ctx> TokenChain<'ctx> {
    pub(super) fn new(context: &'ctx Context, steps: usize) -> Result<Self> {
        let buffer = Buffer::new(context, readback_bytes(steps)?)?;
        Ok(Self { buffer, steps })
    }

    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        self.buffer.belongs_to(context)
    }

    pub(super) fn slot(&self, step: usize) -> Result<ChainSlot> {
        ensure!(
            step < self.steps,
            "device token step {step} is outside a {}-step chain",
            self.steps
        );
        slot_lanes(self.buffer.pointer(), step)
    }

    /// One synchronous download of the first `steps` slots. It is ordered after
    /// every draft launch on the legacy stream, so it also completes the chain.
    pub(super) fn read(&self, steps: usize) -> Result<Vec<u8>> {
        ensure!(
            steps <= self.steps,
            "device token readback exceeds the chain"
        );
        let mut bytes = vec![0; readback_bytes(steps)?];
        self.buffer.download(&mut bytes)?;
        Ok(bytes)
    }
}

/// One step of a round's chain.
#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) struct ChainStep<'c, 'ctx> {
    pub(in crate::kernels::cuda) chain: &'c TokenChain<'ctx>,
    /// Zero-based draft step; it writes slot `step`.
    pub(in crate::kernels::cuda) step: usize,
    /// The round's cached proposal, which step 0 embeds from the host.
    pub(in crate::kernels::cuda) first_token: u32,
}

/// Encode the proposal-row to target-id map as little-endian u32 words.
pub(super) fn encode_map(target_id: impl Fn(usize) -> Option<u32>) -> Result<Vec<u8>> {
    let vocabulary = u32::try_from(VOCABULARY)?;
    let mut bytes = Vec::with_capacity(PROPOSAL_ROWS * 4);
    for row in 0..PROPOSAL_ROWS {
        let id = target_id(row).context("native proposal map row is missing")?;
        ensure!(
            id < vocabulary,
            "native proposal target ID exceeds vocabulary"
        );
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    Ok(bytes)
}

/// Upload the checked map once; `native_mtp_proposal_token` reads it each step.
pub(super) fn upload_map<'a>(
    context: &'a Context,
    target_id: impl Fn(usize) -> Option<u32>,
) -> Result<Buffer<'a>> {
    let bytes = encode_map(target_id)?;
    let map = Buffer::new(context, bytes.len())?;
    map.upload(&bytes)?;
    Ok(map)
}

/// Enqueue `native_mtp_proposal_token` after the selection that wrote
/// `slot.record`: it writes `slot.id` (the map entry, or placeholder 0) and
/// `slot.flag`, with no drain or readback.
pub(super) fn enqueue_token(
    context: &Context,
    module: &Module<'_>,
    map: &Buffer<'_>,
    slot: ChainSlot,
) -> Result<()> {
    ensure!(
        module.belongs_to(context) && map.belongs_to(context),
        "device proposal token kernel belongs to another context"
    );
    ensure!(
        map.len() == PROPOSAL_ROWS * 4,
        "device proposal map extent mismatch"
    );
    let mut pointers = [slot.record, map.pointer(), slot.id, slot.flag];
    let mut rows = u32::try_from(PROPOSAL_ROWS)?;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|pointer| (pointer as *mut u64).cast())
        .collect();
    args.push((&mut rows as *mut u32).cast());
    let function = module
        .function(TOKEN_KERNEL)
        .with_context(|| format!("resolve {TOKEN_KERNEL}; rebuild the NVPTX module"))?;
    // SAFETY: Arguments follow the kernel's four-pointer-plus-u32 ABI with the
    // documented [1,1,1] x [1,1,1] launch. `slot` lanes come from `slot_lanes` on a
    // live chain buffer (record 16 bytes, id and flag 4 bytes each, disjoint and
    // 4-byte aligned) and the record is written earlier on this legacy stream; the
    // map holds exactly `rows` u32 words (checked above). The chain and the map
    // outlive the round's synchronous readback, which is ordered after this launch.
    let launch = unsafe { function.launch([1, 1, 1], [1, 1, 1], 0, &mut args) };
    // Every operand is persistent or chain-owned, so success needs no drain.
    launch.map_err(|error| {
        let drain = context.synchronize();
        error.context(format!(
            "{TOKEN_KERNEL} launch failed; synchronized drain: {drain:?}"
        ))
    })
}

fn word(bytes: &[u8], offset: usize) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .context("device token word offset overflows")?;
    let chunk = bytes
        .get(offset..end)
        .context("device token readback is truncated")?;
    Ok(u32::from_le_bytes(chunk.try_into()?))
}

/// Proposal ids from a batched readback of `steps` slots. Each record gets the
/// checks the per-step readback applied (finite, in-range selection), so a
/// nonfinite record fails with host selection's error whatever the device flag
/// says. A record the host accepts must carry the accepted flag, and its id must
/// equal the host map entry for the selected row and lie in the vocabulary.
pub(super) fn decode_proposals(
    bytes: &[u8],
    steps: usize,
    target_id: impl Fn(usize) -> Option<u32>,
) -> Result<Vec<u32>> {
    ensure!(
        bytes.len() == readback_bytes(steps)?,
        "device token readback extent mismatch"
    );
    let rows = u32::try_from(PROPOSAL_ROWS)?;
    let vocabulary = u32::try_from(VOCABULARY)?;
    (0..steps)
        .map(|slot| {
            let base = slot_offset(slot)?;
            let mut record = [0_u32; RECORD_BYTES / 4];
            for (index, value) in record.iter_mut().enumerate() {
                *value = word(bytes, base + RECORD_OFFSET + index * 4)?;
            }
            let row = resident_greedy::selected_row(record, rows)
                .with_context(|| format!("device token slot {slot}"))?;
            let flag = word(bytes, base + FLAG_OFFSET)?;
            ensure!(
                flag == FLAG_ACCEPTED,
                "device token slot {slot} flag {flag} rejects a finite selection of row {row}"
            );
            let id = word(bytes, base + ID_OFFSET)?;
            let expected = target_id(usize::try_from(row)?)
                .context("native proposal row is missing from target token map")?;
            ensure!(
                id == expected,
                "device token slot {slot} id {id} differs from map entry {expected}"
            );
            ensure!(
                id < vocabulary,
                "device token slot {slot} id {id} exceeds the vocabulary"
            );
            Ok(id)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_STEPS, SLOT_BYTES, decode_proposals, encode_map, input_slot, parse, readback_bytes,
        slot_lanes,
    };

    fn map(row: usize) -> Option<u32> {
        u32::try_from(row).ok().map(|row| row + 7)
    }

    /// One slot with a finite record, the accepted flag and junk reserved bytes.
    fn slot(row: u32, bits: u32, id: u32) -> Vec<u8> {
        raw_slot([row, 0, u32::MAX, bits], id, 0)
    }

    fn raw_slot(record: [u32; 4], id: u32, flag: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        for word in record
            .into_iter()
            .chain([id, flag, 0xdead_beef, 0xdead_beef])
        {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(bytes.len(), SLOT_BYTES);
        bytes
    }

    #[test]
    fn device_tokens_default_to_on() {
        assert!(parse(None).unwrap());
        assert!(!parse(Some("off")).unwrap());
        assert!(parse(Some("on")).unwrap());
    }

    #[test]
    fn device_tokens_reject_other_values() {
        for junk in ["", "On", "true", "1", "on "] {
            assert!(parse(Some(junk)).is_err(), "{junk:?} must be rejected");
        }
    }

    #[test]
    fn steps_chain_through_the_previous_slot() {
        let inputs: Vec<Option<usize>> = (0..MAX_STEPS).map(input_slot).collect();
        assert_eq!(inputs, [None, Some(0), Some(1), Some(2)]);
    }

    #[test]
    fn slot_lanes_are_disjoint_and_aligned() {
        let lanes = slot_lanes(0x1000, 2).unwrap();
        assert_eq!(lanes.record, 0x1040);
        assert_eq!(lanes.id, 0x1050);
        assert_eq!(lanes.flag, 0x1054);
        assert!(slot_lanes(0x1000, MAX_STEPS).is_err());
        assert!(slot_lanes(u64::MAX - 8, 0).is_err());
    }

    #[test]
    fn readback_covers_only_the_steps_run() {
        assert_eq!(readback_bytes(1).unwrap(), 32);
        assert_eq!(readback_bytes(3).unwrap(), 96);
        assert!(readback_bytes(0).is_err());
        assert!(readback_bytes(MAX_STEPS + 1).is_err());
    }

    #[test]
    fn decodes_each_proposal_count() {
        let rows = [5_u32, 131_071, 0, 42];
        for steps in 1..=MAX_STEPS {
            let bytes: Vec<u8> = rows[..steps]
                .iter()
                .flat_map(|&row| slot(row, 0x3f80, row + 7))
                .collect();
            let ids = decode_proposals(&bytes, steps, map).unwrap();
            let expected: Vec<u32> = rows[..steps].iter().map(|row| row + 7).collect();
            assert_eq!(ids, expected);
        }
    }

    #[test]
    fn rejects_ids_that_differ_from_the_map() {
        let bytes = slot(5, 0x3f80, 99);
        assert!(decode_proposals(&bytes, 1, map).is_err());
    }

    #[test]
    fn rejects_ids_outside_the_vocabulary() {
        let wide = |_row: usize| Some(248_320);
        let bytes = slot(5, 0x3f80, 248_320);
        assert!(decode_proposals(&bytes, 1, wide).is_err());
        assert!(encode_map(wide).is_err());
    }

    #[test]
    fn rejects_nonfinite_and_out_of_range_records() {
        let mut nonfinite = slot(5, 0x3f80, 12);
        nonfinite[4..8].copy_from_slice(&1_u32.to_le_bytes());
        assert!(decode_proposals(&nonfinite, 1, map).is_err());
        let outside = slot(131_072, 0x3f80, 7);
        assert!(decode_proposals(&outside, 1, map).is_err());
        let infinite = slot(5, 0x7f80, 12);
        assert!(decode_proposals(&infinite, 1, map).is_err());
    }

    #[test]
    fn rejects_a_flagged_slot_whose_record_is_finite() {
        let bytes = raw_slot([5, 0, u32::MAX, 0x3f80], 12, 1);
        let error = decode_proposals(&bytes, 1, map).unwrap_err();
        assert!(error.to_string().contains("flag 1"), "{error:#}");
        let junk = raw_slot([5, 0, u32::MAX, 0x3f80], 12, 0xdead_beef);
        assert!(decode_proposals(&junk, 1, map).is_err());
    }

    #[test]
    fn flagged_nonfinite_slot_fails_like_host_selection() {
        // Every logit nonfinite: row u32::MAX, status 1, first nonfinite at 3; the
        // kernel wrote placeholder id 0 and the rejected flag.
        let bytes = raw_slot([u32::MAX, 1, 3, 0], 0, 1);
        let error = decode_proposals(&bytes, 1, map).unwrap_err();
        assert_eq!(error.root_cause().to_string(), "nonfinite logit at 3");
        let partial = raw_slot([5, 1, 9, 0x3f80], 0, 1);
        let error = decode_proposals(&partial, 1, map).unwrap_err();
        assert_eq!(error.root_cause().to_string(), "nonfinite logit at 9");
    }

    #[test]
    fn a_later_flagged_slot_fails_the_round() {
        let mut bytes = slot(5, 0x3f80, 12);
        bytes.extend(raw_slot([u32::MAX, 1, 0, 0], 0, 1));
        assert!(decode_proposals(&bytes, 2, map).is_err());
    }

    #[test]
    fn rejects_truncated_or_oversized_readback() {
        let bytes = slot(5, 0x3f80, 12);
        assert!(decode_proposals(&bytes[..SLOT_BYTES - 1], 1, map).is_err());
        assert!(decode_proposals(&bytes, 2, map).is_err());
    }

    #[test]
    fn encodes_the_map_little_endian() {
        let bytes = encode_map(map).unwrap();
        assert_eq!(bytes.len(), 131_072 * 4);
        assert_eq!(&bytes[4..8], &8_u32.to_le_bytes());
    }
}
