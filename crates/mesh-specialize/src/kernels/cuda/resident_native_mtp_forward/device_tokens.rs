//! Device-resident draft token chain for the native MTP speculative round.
//!
//! `MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on` remains the recursive-chain default.
//! With `MESH_SPECIALIZE_MTP_TEACHER_SEED=off` (default), prefill/teacher heads
//! return a host seed. The first recursive forward embeds that seed and produces
//! suffix slot 0; later forwards embed the preceding slot. One read validates
//! exactly count-1 suffix slots. Count 1 needs no recursive launch or read.
//! Teacher seed `on` instead routes the genuine prefill/teacher head to slot 0,
//! validates count slots per round, and checks any unused terminal seed once.
//! Both native modes retain request owners through whole-context completion.
//! Device tokens `off` keeps ordinary host selection and uploads.
//!
//! A record that is not a finite in-range selection (every proposal logit
//! nonfinite leaves its row at `u32::MAX`) never indexes the map: the kernel writes
//! the in-vocabulary placeholder id 0 and a rejected flag, so the next step's
//! embedding stays in range, and `decode_proposals` fails the round with the same
//! error as host selection.

mod completion;
pub(super) mod mode;
mod progress;
mod routing;
pub(in crate::kernels::cuda) use completion::{ChainCompletion, drain_chain_context};
pub(in crate::kernels::cuda) use mode::TokenMode;
pub(in crate::kernels::cuda) use routing::ChainRoutes;

use super::{PROPOSAL_ROWS, VOCABULARY};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    resident_greedy,
};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use std::{ffi::c_void, sync::OnceLock};

const ENV: &str = "MESH_SPECIALIZE_MTP_DEVICE_TOKENS";
const TOKEN_KERNEL: &str = "native_mtp_proposal_token";

/// Proposals including the seed, independent of the teacher's 1..5 input rows.
pub(super) const MAX_PROPOSALS: usize = 4;
/// Bytes per slot: the 16-byte greedy record, the 4-byte target id and the 4-byte
/// flag `native_mtp_proposal_token` writes, and 8 reserved bytes that keep every
/// record 16-byte aligned (zeroed once at allocation, never decoded).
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

fn slot_offset(slot: usize) -> Result<usize> {
    ensure!(
        slot < MAX_PROPOSALS,
        "device token slot {slot} exceeds {MAX_PROPOSALS}"
    );
    Ok(slot * SLOT_BYTES)
}

/// Bytes of the prefix readback for `count` proposals, including the seed.
fn readback_bytes(count: usize) -> Result<usize> {
    ensure!(
        (1..=MAX_PROPOSALS).contains(&count),
        "device token chain takes 1..={MAX_PROPOSALS} proposals (found {count})"
    );
    Ok(count * SLOT_BYTES)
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

/// Persistent request slots. Every used record, id and flag is written by a real
/// proposal head before reading. Reserved bytes and stale suffix slots are ignored;
/// the allocation is zeroed so the contiguous prefix download never copies
/// uninitialized reserved bytes.
pub(in crate::kernels::cuda) struct TokenChain<'ctx> {
    buffer: Buffer<'ctx>,
    progress: progress::ProducedPrefix,
}

impl<'ctx> TokenChain<'ctx> {
    pub(super) fn new(context: &'ctx Context, capacity: usize) -> Result<Self> {
        let progress = progress::ProducedPrefix::new(capacity)?;
        let buffer = Buffer::new(context, readback_bytes(capacity)?)?;
        buffer.zero_at(0, buffer.len())?;
        // Complete the memset before any draft stream can write a slot.
        buffer.synchronize()?;
        Ok(Self { buffer, progress })
    }

    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        self.buffer.belongs_to(context)
    }

    pub(super) fn slot(&self, slot: usize) -> Result<ChainSlot> {
        ensure!(slot < MAX_PROPOSALS, "device token slot exceeds the chain");
        self.progress.validate_count(slot + 1)?;
        slot_lanes(self.buffer.pointer(), slot)
    }

    pub(in crate::kernels::cuda) fn has_unread_seed(&self) -> bool {
        self.progress.has_unread_seed()
    }

    pub(in crate::kernels::cuda) fn validate_round(&self, count: usize) -> Result<()> {
        self.progress.validate_round(count)
    }

    pub(in crate::kernels::cuda) fn validate_suffix_round(&self, count: usize) -> Result<()> {
        self.progress.validate_suffix_round(count)
    }

    /// Target-id lane addresses of exactly the produced `count` slots, in slot order,
    /// for a device consumer ordered after the producing launches.
    pub(in crate::kernels::cuda) fn id_lanes(&self, count: usize) -> Result<Vec<u64>> {
        self.progress.validate_read(count)?;
        (0..count)
            .map(|slot| Ok(slot_lanes(self.buffer.pointer(), slot)?.id))
            .collect()
    }

    /// One synchronous download of the first `count` slots. It is ordered after
    /// every draft launch on the legacy stream, so it also completes the chain.
    pub(super) fn read(&self, count: usize) -> Result<Vec<u8>> {
        self.progress.validate_count(count)?;
        let mut bytes = vec![0; readback_bytes(count)?];
        self.buffer.download(&mut bytes)?;
        Ok(bytes)
    }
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
        module.belongs_to(context),
        "device proposal token kernel belongs to another context"
    );
    let [map, id, flag] = proposal_outputs(context, map, slot)?;
    let mut pointers = [slot.record, map, id, flag];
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

pub(super) fn proposal_outputs(
    context: &Context,
    map: &Buffer<'_>,
    slot: ChainSlot,
) -> Result<[u64; 3]> {
    ensure!(
        map.belongs_to(context),
        "device proposal map belongs to another context"
    );
    ensure!(
        map.len() == PROPOSAL_ROWS * 4,
        "device proposal map extent mismatch"
    );
    Ok([map.pointer(), slot.id, slot.flag])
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

/// Proposal ids from a batched readback of `count` slots. Each record gets the
/// checks the per-step readback applied (finite, in-range selection), so a
/// nonfinite record fails with host selection's error whatever the device flag
/// says. A record the host accepts must carry the accepted flag, and its id must
/// equal the host map entry for the selected row and lie in the vocabulary.
pub(super) fn decode_proposals(
    bytes: &[u8],
    count: usize,
    target_id: impl Fn(usize) -> Option<u32>,
) -> Result<Vec<u32>> {
    ensure!(
        bytes.len() == readback_bytes(count)?,
        "device token readback extent mismatch"
    );
    let rows = u32::try_from(PROPOSAL_ROWS)?;
    let vocabulary = u32::try_from(VOCABULARY)?;
    (0..count)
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
        MAX_PROPOSALS, SLOT_BYTES, decode_proposals, encode_map, parse, readback_bytes, slot_lanes,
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
    fn slot_lanes_are_disjoint_and_aligned() {
        let lanes = slot_lanes(0x1000, 2).unwrap();
        assert_eq!(lanes.record, 0x1040);
        assert_eq!(lanes.id, 0x1050);
        assert_eq!(lanes.flag, 0x1054);
        assert!(slot_lanes(0x1000, MAX_PROPOSALS).is_err());
        assert!(slot_lanes(u64::MAX - 8, 0).is_err());
    }

    #[test]
    fn readback_covers_only_the_produced_proposals() {
        let bytes = [1, 2, 3, 4].map(|count| readback_bytes(count).unwrap());
        assert_eq!(bytes, [32, 64, 96, 128]);
        assert!(readback_bytes(0).is_err());
        assert!(readback_bytes(MAX_PROPOSALS + 1).is_err());
    }

    #[test]
    fn decodes_each_proposal_count() {
        let rows = [5_u32, 131_071, 0, 42];
        for count in 1..=MAX_PROPOSALS {
            let bytes: Vec<u8> = rows[..count]
                .iter()
                .flat_map(|&row| slot(row, 0x3f80, row + 7))
                .collect();
            let ids = decode_proposals(&bytes, count, map).unwrap();
            let expected: Vec<u32> = rows[..count].iter().map(|row| row + 7).collect();
            assert_eq!(ids, expected);
        }
    }

    #[test]
    fn rejects_each_malformed_record_in_every_used_slot_including_seed() {
        let malformed = [
            ([5, 1, 9, 0x3f80], 0, 1),
            ([5, 2, u32::MAX, 0x3f80], 12, 0),
            ([131_072, 0, u32::MAX, 0x3f80], 12, 0),
            ([5, 0, 0, 0x3f80], 12, 0),
            ([5, 0, u32::MAX, 0x1_3f80], 12, 0),
            ([5, 0, u32::MAX, 0x7f80], 12, 0),
            ([5, 0, u32::MAX, 0x7fc0], 12, 0),
            ([5, 1, 131_072, 0x3f80], 0, 1),
            ([5, 0, u32::MAX, 0x3f80], 12, 1),
            ([5, 0, u32::MAX, 0x3f80], 12, 0xdead_beef),
            ([5, 0, u32::MAX, 0x3f80], 99, 0),
        ];
        for count in 1..=MAX_PROPOSALS {
            for poisoned in 0..count {
                for (record, id, flag) in malformed {
                    let mut bytes = slot(5, 0x3f80, 12).repeat(count);
                    bytes[poisoned * SLOT_BYTES..(poisoned + 1) * SLOT_BYTES]
                        .copy_from_slice(&raw_slot(record, id, flag));

                    let error = decode_proposals(&bytes, count, map).unwrap_err();

                    if record[1] == 1 && record[2] == 9 {
                        assert_eq!(error.root_cause().to_string(), "nonfinite logit at 9");
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_out_of_vocabulary_ids_in_every_used_slot_including_seed() {
        for count in 1..=MAX_PROPOSALS {
            for poisoned in 0..count {
                let mut bytes = slot(5, 0x3f80, 12).repeat(count);
                bytes[poisoned * SLOT_BYTES..(poisoned + 1) * SLOT_BYTES]
                    .copy_from_slice(&slot(6, 0x3f80, 248_320));

                let result = decode_proposals(&bytes, count, |row| {
                    if row == 6 { Some(248_320) } else { map(row) }
                });

                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn ignores_reserved_bytes_and_unused_poisoned_slots_in_a_short_prefix() {
        for count in 1..MAX_PROPOSALS {
            let mut allocation = slot(5, 0x3f80, 12).repeat(count);
            allocation.resize(MAX_PROPOSALS * SLOT_BYTES, 0xff);

            let proposals = decode_proposals(&allocation[..count * SLOT_BYTES], count, map);

            assert_eq!(proposals.unwrap(), vec![12; count]);
            assert!(decode_proposals(&allocation, count, map).is_err());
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
