//! Immutable Qwen3.8-27B target checkpoints, not retained request allocations.
//!
//! Capture only at the terminal target-prefill boundary, before any continuation
//! or other target forward. The caller supplies the exact execution identity and
//! tokens that produced the session and the accumulated, full-prefix hidden export.
//! Session/Buffer do not themselves record token or weight provenance. Extent and
//! frontier checks cannot certify the contents of an unrelated same-sized buffer.
//!
//! Only diagnostic address intervals are exposed, never buffers. Restore makes synchronous,
//! independent copies before returning, so cache eviction cannot invalidate a graph
//! reader. Graph bindings of the returned session remain the caller's responsibility.

use crate::{
    engine::{layout::Layout, prefix_cache::PrefixIdentity, session::Cursor},
    kernels::{
        kv_dtype::KvDtype,
        prefill_boundary_check::{Kv, compare},
    },
    packages::qwen3_8_27b::schedule::Schedule,
};
use anyhow::{Context as _, Result, ensure};

const HIDDEN: usize = 5_120;
const VOCABULARY: usize = 248_320;

/// Successful copy work only. Allocation initialization is not included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyStats {
    pub state_bytes: usize,
    pub state_ranges: usize,
    pub hidden_bytes: usize,
    pub hidden_copies: usize,
    /// Capture validates every active FP8 status byte by synchronous readback.
    pub status_read_bytes: usize,
}

/// A saved selection is usable only when the request ends at the saved frontier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Continuation {
    Selected(u32),
    /// Feed request[first..] as actual prompt tokens, then select again.
    Suffix {
        first: usize,
    },
}

struct Entry {
    range: compare::Range,
    packed_offset: usize,
}

struct Plan {
    layout: Layout,
    entries: Vec<Entry>,
    state_bytes: usize,
    hidden_bytes: usize,
    total_bytes: usize,
}

impl Plan {
    fn new(layout: &Layout, past: usize, capacity: usize, kv: KvDtype) -> Result<Self> {
        ensure!(past > 0 && past <= capacity, "invalid checkpoint frontier");
        let canonical = Schedule::with_kv_dtype(capacity, kv)?.states;
        ensure!(
            *layout == canonical,
            "checkpoint requires the complete Qwen state layout"
        );
        let dtype = match kv {
            KvDtype::Bf16 => Kv::Bf16,
            KvDtype::Fp8 => Kv::Fp8,
        };
        let mut state_bytes = 0_usize;
        let entries = compare::defined_ranges(layout, past, capacity, dtype)?
            .into_iter()
            .map(|range| {
                let packed_offset = state_bytes;
                state_bytes = state_bytes
                    .checked_add(range.bytes)
                    .context("checkpoint state extent overflow")?;
                Ok(Entry {
                    range,
                    packed_offset,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let hidden_bytes = hidden_extent(past)?;
        let total_bytes = state_bytes
            .checked_add(hidden_bytes)
            .context("checkpoint payload extent overflow")?;
        Ok(Self {
            layout: canonical,
            entries,
            state_bytes,
            hidden_bytes,
            total_bytes,
        })
    }
}

fn hidden_extent(rows: usize) -> Result<usize> {
    ensure!(rows > 0, "checkpoint token prefix is empty");
    rows.checked_mul(HIDDEN)
        .and_then(|values| values.checked_mul(2))
        .context("checkpoint hidden extent overflow")
}

fn validate_capture(
    cursor: &Cursor,
    tokens: &[u32],
    hidden_bytes: usize,
    selection: (usize, u32),
) -> Result<()> {
    ensure!(!cursor.is_poisoned(), "checkpoint session is poisoned");
    ensure!(
        cursor.past() == tokens.len(),
        "stale checkpoint token frontier"
    );
    ensure!(
        selection.0 == cursor.past(),
        "stale checkpoint selection frontier"
    );
    ensure!(
        cursor.past() <= cursor.capacity(),
        "checkpoint exceeds capacity"
    );
    ensure!(
        hidden_bytes == hidden_extent(tokens.len())?,
        "full-prefix hidden extent mismatch"
    );
    validate_tokens(tokens)?;
    ensure!(
        usize::try_from(selection.1)? < VOCABULARY,
        "checkpoint selection outside vocabulary"
    );
    Ok(())
}

fn validate_tokens(tokens: &[u32]) -> Result<()> {
    for &token in tokens {
        ensure!(
            usize::try_from(token)? < VOCABULARY,
            "checkpoint token outside vocabulary"
        );
    }
    Ok(())
}

fn continuation(
    stored: &PrefixIdentity,
    requested: &PrefixIdentity,
    prefix: &[u32],
    request: &[u32],
    capacity: usize,
    selected: u32,
) -> Result<Continuation> {
    ensure!(
        stored == requested,
        "checkpoint execution identity mismatch"
    );
    ensure!(
        !prefix.is_empty() && request.starts_with(prefix),
        "checkpoint token prefix mismatch"
    );
    ensure!(
        request.len() <= capacity,
        "checkpoint request exceeds capacity"
    );
    validate_tokens(request)?;
    Ok(if request.len() == prefix.len() {
        Continuation::Selected(selected)
    } else {
        Continuation::Suffix {
            first: prefix.len(),
        }
    })
}

// The range/boundary tests are host-only; a parent may path-include this
// file on a non-Linux test target without loading libcuda.
#[cfg(target_os = "linux")]
pub(in crate::kernels::cuda) use device::{PrefixCheckpoint, RestoredPrefix};

#[cfg(target_os = "linux")]
mod device {
    use super::super::{StreamForward, StreamOutput};
    use super::*;
    use crate::{
        engine::prefix_cache::PrefixCache,
        kernels::{
            cuda::{driver::Buffer, resident_model::Session, resident_state::ResidentState},
            kv_v_format::SessionVFormat,
        },
    };

    /// Private packed storage: defined state ranges followed by every hidden row.
    pub(in crate::kernels::cuda) struct PrefixCheckpoint<'ctx> {
        packed: Buffer<'ctx>,
        plan: Plan,
        identity: PrefixIdentity,
        tokens: Vec<u32>,
        cursor: Cursor,
        format: SessionVFormat,
        selected: u32,
        captured: CopyStats,
    }

    /// A fresh target owner plus an independent full-prefix hidden export.
    pub(in crate::kernels::cuda) struct RestoredPrefix<'ctx> {
        pub session: Session<'ctx>,
        pub prefix_hidden: Buffer<'ctx>,
        pub continuation: Continuation,
        pub copied: CopyStats,
    }

    impl<'ctx> PrefixCheckpoint<'ctx> {
        /// Snapshot a completed terminal target prefill, never a verify export.
        ///
        /// `selection` must be that prefill's actual terminal StreamOutput, and
        /// `hidden` must accumulate all chunks via export_hidden[_into]. Do not
        /// substitute the latest chunk or an allocation retained from a prior run.
        pub(in crate::kernels::cuda) fn capture(
            forward: &StreamForward<'_, '_, 'ctx>,
            identity: PrefixIdentity,
            tokens: &[u32],
            session: &mut Session<'_>,
            hidden: &Buffer<'_>,
            selection: &StreamOutput,
        ) -> Result<Self> {
            session.state.require_canonical_gdn_bank()?;
            validate_capture(
                &session.cursor,
                tokens,
                hidden.len(),
                (selection.past, selection.token),
            )?;
            validate_forward(forward, session.cursor.capacity(), session.state.v_format())?;
            ensure!(
                session.state.belongs_to(forward.context) && hidden.belongs_to(forward.context),
                "checkpoint source context mismatch"
            );
            ensure!(
                (1..=tokens.len()).contains(&forward.completed_rows.get()),
                "checkpoint source has no completed forward"
            );
            let plan = Plan::new(
                session.state.layout(),
                tokens.len(),
                session.cursor.capacity(),
                forward.kv_dtype,
            )?;
            ensure!(
                session.state.extent().1 == usize::try_from(plan.layout.bytes)?,
                "checkpoint source arena extent mismatch"
            );
            // Perform completion, not a caller-supplied boolean. The context fence
            // includes exports and any interleaved draft work on the legacy stream.
            if let Err(error) = forward.context.synchronize() {
                session.mark_poisoned();
                return Err(error.context("checkpoint source completion failed"));
            }
            ensure!(
                forward.read_selection()? == selection.token,
                "stale checkpoint selection"
            );
            let packed = Buffer::new(forward.context, plan.total_bytes)?;
            let copied = capture_ranges(session, hidden, &packed, &plan);
            let captured = match copied {
                Ok(stats) => stats,
                Err(error) => {
                    session.mark_poisoned();
                    return Err(error);
                }
            };
            Ok(Self {
                packed,
                plan,
                identity,
                tokens: tokens.to_vec(),
                cursor: session.cursor.fork()?,
                format: session.state.v_format().clone(),
                selected: selection.token,
                captured,
            })
        }

        /// Create independent owners. No cursor is published until every copy and
        /// the real completion boundary succeed; partial owners drop on error.
        pub(in crate::kernels::cuda) fn restore(
            &self,
            forward: &StreamForward<'_, '_, 'ctx>,
            identity: &PrefixIdentity,
            request: &[u32],
        ) -> Result<RestoredPrefix<'ctx>> {
            let continuation = continuation(
                &self.identity,
                identity,
                &self.tokens,
                request,
                self.cursor.capacity(),
                self.selected,
            )?;
            ensure!(
                self.packed.belongs_to(forward.context),
                "checkpoint restore context mismatch"
            );
            validate_forward(forward, self.cursor.capacity(), &self.format)?;
            forward.context.synchronize()?;
            let mut state = ResidentState::for_prefix_restore(
                forward.context,
                &self.plan.layout,
                self.format.clone(),
            )?;
            ensure!(
                state.layout() == &self.plan.layout,
                "checkpoint restore layout mismatch"
            );
            state.v_format().ensure_same_storage(&self.format)?;
            let hidden = Buffer::new(forward.context, self.plan.hidden_bytes)?;
            let copied = restore_ranges(&mut state, &hidden, &self.packed, &self.plan)?;
            let session = Session {
                state,
                cursor: self.cursor.fork()?,
            };
            Ok(RestoredPrefix {
                session,
                prefix_hidden: hidden,
                continuation,
                copied,
            })
        }

        /// Device payload charged to the LRU; excludes Rust/cache metadata and
        /// allocator pool reservations. No padding or unused capacity is copied.
        pub(in crate::kernels::cuda) fn bytes(&self) -> usize {
            self.packed.len()
        }

        /// Diagnostic address interval only, not access or physical-page provenance.
        pub(in crate::kernels::cuda::stream_forward) fn diagnostic_extent(&self) -> (u64, usize) {
            (self.packed.pointer(), self.packed.len())
        }

        pub(in crate::kernels::cuda) fn capture_stats(&self) -> CopyStats {
            self.captured
        }

        /// Keep the LRU key and byte charge bound to the owned payload.
        pub(in crate::kernels::cuda) fn insert(self, cache: &mut PrefixCache<Self>) -> Result<()> {
            cache.insert(
                self.identity.clone(),
                self.tokens.clone(),
                self.bytes(),
                self,
            )
        }
    }

    fn validate_forward(
        forward: &StreamForward<'_, '_, '_>,
        capacity: usize,
        format: &SessionVFormat,
    ) -> Result<()> {
        let shape = &forward.shapes;
        ensure!(
            shape.hidden == HIDDEN
                && shape.vocabulary == VOCABULARY
                && shape.intermediate == 17_408
                && shape.query_heads == 24
                && shape.kv_heads == 4
                && shape.attention_width == 256
                && shape.rotary_dim == 64
                && shape.gdn_key_heads == 16
                && shape.gdn_value_heads == 48
                && shape.gdn_head_width == 128,
            "checkpoint requires Qwen3.8-27B geometry"
        );
        ensure!(
            forward.rope.positions == capacity,
            "checkpoint capacity differs from forward"
        );
        forward.v_format.ensure_same_storage(format)?;
        Ok(())
    }

    fn capture_ranges(
        session: &Session<'_>,
        hidden: &Buffer<'_>,
        packed: &Buffer<'_>,
        plan: &Plan,
    ) -> Result<CopyStats> {
        let mut stats = CopyStats::default();
        // Status validation is bounded host scratch, not a host checkpoint.
        let mut scratch = [0_u8; 4096];
        for entry in &plan.entries {
            let range = &entry.range;
            session.state.copy_region_to(
                &range.name,
                range.offset,
                packed,
                entry.packed_offset,
                range.bytes,
            )?;
            stats.state_bytes += range.bytes;
            stats.state_ranges += 1;
            if range.name.ends_with("_status") {
                for offset in (0..range.bytes).step_by(scratch.len()) {
                    let bytes = (range.bytes - offset).min(scratch.len());
                    packed.download_at(entry.packed_offset + offset, &mut scratch[..bytes])?;
                    stats.status_read_bytes += bytes;
                    ensure!(
                        scratch[..bytes].iter().all(|&byte| byte == 0),
                        "checkpoint FP8 encode status is nonzero"
                    );
                }
            }
        }
        packed.copy_from_at(plan.state_bytes, hidden, 0, plan.hidden_bytes)?;
        stats.hidden_bytes = plan.hidden_bytes;
        stats.hidden_copies = 1;
        packed.synchronize()?;
        Ok(stats)
    }

    fn restore_ranges(
        state: &mut ResidentState<'_>,
        hidden: &Buffer<'_>,
        packed: &Buffer<'_>,
        plan: &Plan,
    ) -> Result<CopyStats> {
        state.ensure_regions(plan.entries.iter().map(|entry| {
            let range = &entry.range;
            (range.name.as_str(), range.offset, range.bytes)
        }))?;
        let mut stats = CopyStats::default();
        for entry in &plan.entries {
            let range = &entry.range;
            state.copy_region_from_at(
                &range.name,
                range.offset,
                packed,
                entry.packed_offset,
                range.bytes,
            )?;
            stats.state_bytes += range.bytes;
            stats.state_ranges += 1;
        }
        hidden.copy_from_at(0, packed, plan.state_bytes, plan.hidden_bytes)?;
        stats.hidden_bytes = plan.hidden_bytes;
        stats.hidden_copies = 1;
        packed.synchronize()?;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(profile: &str) -> PrefixIdentity {
        PrefixIdentity::new("weights-sha", profile, "bf16", "qwen-capacity-8").unwrap()
    }

    #[test]
    fn ranges_pack_all_recurrence_and_only_active_kv() {
        for (kv, count, stride) in [(KvDtype::Bf16, 128, 65_536), (KvDtype::Fp8, 192, 33_536)] {
            let layout = Schedule::with_kv_dtype(8, kv).unwrap().states;
            for past in [1, 3, 8] {
                let plan = Plan::new(&layout, past, 8, kv).unwrap();
                assert_eq!(plan.entries.len(), count);
                assert_eq!(plan.state_bytes, 153_944_064 + past * stride);
                assert_eq!(plan.hidden_bytes, past * HIDDEN * 2);
                assert_eq!(plan.total_bytes, plan.state_bytes + plan.hidden_bytes);
                let mut offset = 0;
                for entry in &plan.entries {
                    assert_eq!(entry.packed_offset, offset);
                    assert_eq!(entry.range.offset, 0);
                    let region = layout.region(&entry.range.name).unwrap();
                    let expected = if region.name.contains(".gdn.") {
                        usize::try_from(region.length).unwrap()
                    } else {
                        usize::try_from(region.length).unwrap() / 8 * past
                    };
                    assert_eq!(entry.range.bytes, expected);
                    offset += expected;
                }
                assert_eq!(offset, plan.state_bytes);
            }
        }
    }

    #[test]
    fn plans_reject_foreign_missing_or_forged_state() {
        let layout = Schedule::new(8).unwrap().states;
        assert!(Plan::new(&layout, 0, 8, KvDtype::Bf16).is_err());
        assert!(Plan::new(&layout, 9, 8, KvDtype::Bf16).is_err());
        assert!(Plan::new(&layout, 1, 7, KvDtype::Bf16).is_err());
        assert!(Plan::new(&layout, 1, 8, KvDtype::Fp8).is_err());
        let mut missing = layout.clone();
        missing.regions.pop();
        assert!(Plan::new(&missing, 1, 8, KvDtype::Bf16).is_err());
        let mut forged = layout;
        forged.regions[0].offset += 256;
        assert!(Plan::new(&forged, 1, 8, KvDtype::Bf16).is_err());
    }

    #[test]
    fn capture_rejects_stale_hidden_selection_and_poison() {
        let mut cursor = Cursor::new(8).unwrap();
        assert!(validate_capture(&cursor, &[], 0, (0, 1)).is_err());
        cursor.begin(3).unwrap().commit();
        let bytes = hidden_extent(3).unwrap();
        assert!(validate_capture(&cursor, &[1, 2, 3], bytes, (3, 4)).is_ok());
        assert!(validate_capture(&cursor, &[1, 2], bytes, (3, 4)).is_err());
        for wrong in [0, bytes - 1, bytes + 1, hidden_extent(1).unwrap()] {
            assert!(validate_capture(&cursor, &[1, 2, 3], wrong, (3, 4)).is_err());
        }
        assert!(validate_capture(&cursor, &[1, 2, 3], bytes, (2, 4)).is_err());
        assert!(validate_capture(&cursor, &[1, 2, u32::MAX], bytes, (3, 4)).is_err());
        assert!(validate_capture(&cursor, &[1, 2, 3], bytes, (3, u32::MAX)).is_err());
        drop(cursor.begin(1).unwrap());
        assert!(validate_capture(&cursor, &[1, 2, 3], bytes, (3, 4)).is_err());
        assert!(hidden_extent(usize::MAX).is_err());
    }

    #[test]
    fn exact_hit_selects_but_different_suffixes_must_prefill() {
        let id = identity("exact");
        assert_eq!(
            continuation(&id, &id, &[1, 2], &[1, 2], 8, 7).unwrap(),
            Continuation::Selected(7)
        );
        for request in [&[1, 2, 3][..], &[1, 2, 4, 5][..]] {
            assert_eq!(
                continuation(&id, &id, &[1, 2], request, 8, 7).unwrap(),
                Continuation::Suffix { first: 2 }
            );
        }
        for request in [&[][..], &[1][..], &[1, 3][..], &[1, 2, u32::MAX][..]] {
            assert!(continuation(&id, &id, &[1, 2], request, 8, 7).is_err());
        }
        assert!(continuation(&id, &id, &[1, 2], &[1, 2, 3], 2, 7).is_err());
        assert!(continuation(&id, &id, &[], &[1], 8, 7).is_err());
    }

    #[test]
    fn every_identity_component_is_exact() {
        let id = identity("exact");
        for other in [
            PrefixIdentity::new("other", "exact", "bf16", "qwen-capacity-8").unwrap(),
            identity("other"),
            PrefixIdentity::new("weights-sha", "exact", "fp8", "qwen-capacity-8").unwrap(),
            PrefixIdentity::new("weights-sha", "exact", "bf16", "other").unwrap(),
        ] {
            assert!(continuation(&id, &other, &[1], &[1], 8, 2).is_err());
        }
    }

    #[test]
    fn saved_cursor_forks_without_advancing_checkpoint() {
        let mut source = Cursor::new(8).unwrap();
        source.begin(3).unwrap().commit();
        let saved = source.fork().unwrap();
        let mut first = saved.fork().unwrap();
        let mut second = saved.fork().unwrap();
        first.begin(1).unwrap().commit();
        second.begin(2).unwrap().commit();
        assert_eq!(
            (source.past(), saved.past(), first.past(), second.past()),
            (3, 3, 4, 5)
        );
    }
}
