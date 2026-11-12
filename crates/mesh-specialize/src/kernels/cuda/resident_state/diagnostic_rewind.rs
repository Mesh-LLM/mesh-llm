//! Check-only GDN rewind of one independent serial target branch.
//!
//! The branch retains its original full-capacity KV arena and valid prefix.
//! Serial forwards append KV without changing earlier rows. Restoring every GDN
//! byte and rewinding its cursor hides the rejected suffix; the accepted replay
//! overwrites that suffix before exposing it again. No target state is borrowed
//! as the expected result, and no runnable state layout or capacity is reduced.
use super::super::resident_model::Session;
use crate::{
    engine::{layout::Layout, session::Cursor},
    kernels::{
        kv_v_format::SessionVFormat,
        prefill_boundary_check::{Kv, compare},
    },
};
use anyhow::{Context as _, Result, ensure};
use std::ops::Range;

const CHUNK_BYTES: usize = 1024 * 1024;

struct Entry {
    source: Range<usize>,
    packed: Range<usize>,
}

struct Plan {
    layout: Layout,
    entries: Vec<Entry>,
    bytes: usize,
    past: usize,
    capacity: usize,
}

impl Plan {
    fn new(layout: &Layout, cursor: &Cursor, kv: Kv) -> Result<Self> {
        ensure!(
            !cursor.is_poisoned(),
            "cannot checkpoint a poisoned serial branch"
        );
        // Validate every state plane and its capacity-dependent extent, including
        // FP8 code/scale/status prefixes, before selecting the mutable GDN state.
        let defined = compare::defined_ranges(layout, cursor.past(), cursor.capacity(), kv)?;
        let mut entries = Vec::new();
        let mut bytes = 0_usize;
        for range in defined {
            if !range.name.ends_with(".gdn.history") && !range.name.ends_with(".gdn.recurrent") {
                continue;
            }
            let region = layout.region(&range.name)?;
            let start = usize::try_from(region.offset)?;
            let end = start
                .checked_add(range.bytes)
                .context("diagnostic GDN source extent overflow")?;
            ensure!(
                range.offset == 0
                    && range.bytes == usize::try_from(region.length)?
                    && end <= usize::try_from(layout.bytes)?,
                "diagnostic GDN range is incomplete"
            );
            let next = bytes
                .checked_add(range.bytes)
                .context("diagnostic GDN packed extent overflow")?;
            entries.push(Entry {
                source: start..end,
                packed: bytes..next,
            });
            bytes = next;
        }
        ensure!(!entries.is_empty(), "diagnostic rewind has no GDN state");
        Ok(Self {
            layout: layout.clone(),
            entries,
            bytes,
            past: cursor.past(),
            capacity: cursor.capacity(),
        })
    }
}

struct Image {
    plan: Plan,
    bytes: Vec<u8>,
}

impl Image {
    fn capture(plan: Plan, mut read: impl FnMut(usize, &mut [u8]) -> Result<()>) -> Result<Self> {
        let mut bytes = vec![0_u8; plan.bytes];
        for entry in &plan.entries {
            for (index, chunk) in bytes[entry.packed.clone()]
                .chunks_mut(CHUNK_BYTES)
                .enumerate()
            {
                read(entry.source.start + index * CHUNK_BYTES, chunk)?;
            }
        }
        Ok(Self { plan, bytes })
    }

    fn restore(
        &self,
        cursor: &mut Cursor,
        mut write: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            !cursor.is_poisoned()
                && cursor.capacity() == self.plan.capacity
                && cursor.past() >= self.plan.past,
            "diagnostic rewind cursor changed"
        );
        let restored = (|| {
            for entry in &self.plan.entries {
                for (index, chunk) in self.bytes[entry.packed.clone()]
                    .chunks(CHUNK_BYTES)
                    .enumerate()
                {
                    write(entry.source.start + index * CHUNK_BYTES, chunk)?;
                }
            }
            cursor.rewind(self.plan.past)
        })();
        if restored.is_err() {
            // A partial upload is not rollback. Keep the owner and reject reuse;
            // the enclosing diagnostic's existing cleanup drains its readers.
            cursor.mark_poisoned();
        }
        restored
    }
}

pub(in crate::kernels::cuda) struct DiagnosticRewind {
    image: Image,
    extent: (u64, usize),
    format: SessionVFormat,
}

impl DiagnosticRewind {
    /// Caller owns the independent serial branch at a completed forward boundary.
    /// Host reads are synchronous and allocate no additional device state.
    pub(in crate::kernels::cuda) fn capture(session: &Session<'_>, kv: Kv) -> Result<Self> {
        let plan = Plan::new(session.state.layout(), &session.cursor, kv)?;
        let image = Image::capture(plan, |offset, bytes| {
            session.state.arena.download_at(offset, bytes)
        })?;
        Ok(Self {
            image,
            extent: session.state.extent(),
            format: session.state.v_format().clone(),
        })
    }

    /// Restore only this retained branch, never the actual batched target.
    /// KV rows before the saved cursor remain the branch's independent prefix;
    /// rows after it are left unchanged but hidden until replay overwrites them.
    pub(in crate::kernels::cuda) fn restore(self, session: &mut Session<'_>) -> Result<()> {
        ensure!(
            session.state.extent() == self.extent
                && session.state.layout() == &self.image.plan.layout,
            "diagnostic rewind owner or layout changed"
        );
        session.state.v_format().ensure_same_storage(&self.format)?;
        for entry in &self.image.plan.entries {
            session
                .state
                .arena
                .check_mapped(entry.source.start, entry.source.len())?;
        }
        let state = &mut session.state;
        self.image.restore(&mut session.cursor, |offset, bytes| {
            state.arena.upload_at(offset, bytes)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{kernels::kv_dtype::KvDtype, packages::qwen3_8_27b::schedule::Schedule};
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    struct Arena {
        bytes: RefCell<Vec<u8>>,
        drops: Rc<Cell<usize>>,
    }

    impl Drop for Arena {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    fn layout(capacity: usize) -> Layout {
        Layout::new([
            (
                "layers.0.attention.k".into(),
                u64::try_from(capacity * 2048).unwrap(),
            ),
            (
                "layers.0.attention.v".into(),
                u64::try_from(capacity * 2048).unwrap(),
            ),
            ("layers.1.gdn.history".into(), 7),
            ("layers.1.gdn.recurrent".into(), 11),
        ])
        .unwrap()
    }

    fn cursor(capacity: usize, past: usize) -> Cursor {
        let mut cursor = Cursor::new(capacity).unwrap();
        if past > 0 {
            cursor.begin(past).unwrap().commit();
        }
        cursor
    }

    fn memory(layout: &Layout) -> Vec<u8> {
        (0..usize::try_from(layout.bytes).unwrap())
            .map(|index| u8::try_from(index % 251).unwrap())
            .collect()
    }

    fn capture(layout: &Layout, cursor: &Cursor, memory: &[u8]) -> Image {
        Image::capture(
            Plan::new(layout, cursor, Kv::Bf16).unwrap(),
            |offset, bytes| {
                bytes.copy_from_slice(&memory[offset..offset + bytes.len()]);
                Ok(())
            },
        )
        .unwrap()
    }

    #[test]
    fn actual_target_plan_retains_capacity_and_saves_only_complete_gdn_planes() {
        for (dtype, kv) in [(KvDtype::Bf16, Kv::Bf16), (KvDtype::Fp8, Kv::Fp8)] {
            let layout = Schedule::with_kv_dtype(40960, dtype).unwrap().states;
            for past in [0, 8192, 32767, 40960] {
                let mut cursor = Cursor::new(40960).unwrap();
                let mut remaining = past;
                while remaining > 0 {
                    let rows = remaining.min(2048);
                    cursor.begin(rows).unwrap().commit();
                    remaining -= rows;
                }
                let plan = Plan::new(&layout, &cursor, kv).unwrap();
                let expected = layout
                    .regions
                    .iter()
                    .filter(|region| region.name.contains(".gdn."))
                    .collect::<Vec<_>>();
                assert_eq!(plan.entries.len(), expected.len());
                assert_eq!(plan.entries.len(), 96);
                assert_eq!(plan.bytes, 153_944_064);
                assert_eq!(plan.layout, layout);
                assert_eq!((plan.past, plan.capacity), (past, 40960));
                for (entry, region) in plan.entries.iter().zip(expected) {
                    assert_eq!(entry.source.start, usize::try_from(region.offset).unwrap());
                    assert_eq!(entry.source.len(), usize::try_from(region.length).unwrap());
                    assert_eq!(entry.packed.len(), entry.source.len());
                }
            }
        }
    }

    #[test]
    fn rewind_restores_gdn_preserves_independent_kv_and_hides_rejected_tail() {
        let layout = layout(8);
        let mut cursor = cursor(8, 3);
        let original = memory(&layout);
        let mut branch = original.clone();
        let image = capture(&layout, &cursor, &branch);
        cursor.begin(3).unwrap().commit();
        for entry in &image.plan.entries {
            branch[entry.source.clone()].fill(0xE1);
        }
        for name in ["layers.0.attention.k", "layers.0.attention.v"] {
            let start = usize::try_from(layout.region(name).unwrap().offset).unwrap();
            branch[start + 3 * 2048..start + 6 * 2048].fill(0xA7);
        }
        image
            .restore(&mut cursor, |offset, bytes| {
                branch[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!((cursor.past(), cursor.capacity()), (3, 8));
        assert!(!cursor.is_poisoned());
        for entry in &image.plan.entries {
            assert_eq!(branch[entry.source.clone()], original[entry.source.clone()]);
        }
        for name in ["layers.0.attention.k", "layers.0.attention.v"] {
            let start = usize::try_from(layout.region(name).unwrap().offset).unwrap();
            assert_eq!(
                branch[start..start + 3 * 2048],
                original[start..start + 3 * 2048]
            );
            assert!(
                branch[start + 3 * 2048..start + 6 * 2048]
                    .iter()
                    .all(|b| *b == 0xA7)
            );
            let transaction = cursor.begin(1).unwrap();
            assert_eq!(transaction.past(), 3);
            drop(transaction);
            assert!(cursor.is_poisoned());
            cursor = super::tests::cursor(8, 3);
        }
        assert_eq!(original, memory(&layout));
    }

    #[test]
    fn capture_read_failure_does_not_mutate_source_cursor_or_release_owner() {
        let layout = layout(8);
        let drops = Rc::new(Cell::new(0));
        let source = Rc::new(Arena {
            bytes: RefCell::new(memory(&layout)),
            drops: Rc::clone(&drops),
        });
        let retained = Rc::downgrade(&source);
        let cursor = cursor(8, 3);
        let calls = Cell::new(0);
        let result = Image::capture(
            Plan::new(&layout, &cursor, Kv::Bf16).unwrap(),
            |offset, bytes| {
                calls.set(calls.get() + 1);
                if calls.get() == 2 {
                    return Err(std::io::Error::from_raw_os_error(17).into());
                }
                bytes.copy_from_slice(&source.bytes.borrow()[offset..offset + bytes.len()]);
                Ok(())
            },
        );
        let error = result.err().unwrap();
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(17)
        );
        assert_eq!(calls.get(), 2);
        assert_eq!(*source.bytes.borrow(), memory(&layout));
        assert_eq!(
            (cursor.past(), cursor.capacity(), cursor.is_poisoned()),
            (3, 8, false)
        );
        assert!(retained.upgrade().is_some());
        assert_eq!(drops.get(), 0);
        drop(source);
        assert!(retained.upgrade().is_none());
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn partial_restore_failure_poisons_without_rewinding_or_releasing_owner() {
        let layout = layout(8);
        let mut cursor = cursor(8, 3);
        let drops = Rc::new(Cell::new(0));
        let branch = Rc::new(Arena {
            bytes: RefCell::new(memory(&layout)),
            drops: Rc::clone(&drops),
        });
        let retained = Rc::downgrade(&branch);
        let image = capture(&layout, &cursor, &branch.bytes.borrow());
        cursor.begin(3).unwrap().commit();
        for entry in &image.plan.entries {
            branch.bytes.borrow_mut()[entry.source.clone()].fill(0xE1);
        }
        let calls = Cell::new(0);
        let error = image
            .restore(&mut cursor, |offset, bytes| {
                calls.set(calls.get() + 1);
                if calls.get() == 2 {
                    return Err(std::io::Error::from_raw_os_error(23).into());
                }
                branch.bytes.borrow_mut()[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(23)
        );
        assert_eq!(cursor.past(), 6);
        assert_eq!(cursor.capacity(), 8);
        assert!(cursor.is_poisoned());
        assert!(cursor.fork().is_err());
        assert!(cursor.begin(1).is_err());
        assert_eq!(calls.get(), 2);
        assert!(retained.upgrade().is_some());
        assert_eq!(drops.get(), 0);
        let first = &image.plan.entries[0];
        assert_eq!(
            branch.bytes.borrow()[first.source.clone()],
            image.bytes[first.packed.clone()]
        );
        let second = &image.plan.entries[1];
        assert!(
            branch.bytes.borrow()[second.source.clone()]
                .iter()
                .all(|byte| *byte == 0xE1)
        );
        drop(image);
        assert!(retained.upgrade().is_some());
        assert_eq!(drops.get(), 0);
        drop(branch);
        assert!(retained.upgrade().is_none());
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn malformed_layout_and_wrong_cursor_are_rejected_before_copy() {
        let layout = layout(8);
        let saved_cursor = cursor(8, 3);
        let image = capture(&layout, &saved_cursor, &memory(&layout));
        let calls = Cell::new(0);
        for mut cursor in [cursor(7, 4), cursor(8, 2)] {
            assert!(
                image
                    .restore(&mut cursor, |_, _| {
                        calls.set(calls.get() + 1);
                        Ok(())
                    })
                    .is_err()
            );
            assert!(!cursor.is_poisoned());
        }
        assert_eq!(calls.get(), 0);
        let mut poisoned = cursor(8, 3);
        drop(poisoned.begin(1).unwrap());
        assert!(Plan::new(&layout, &poisoned, Kv::Bf16).is_err());
        assert!(Plan::new(&layout, &cursor(7, 3), Kv::Bf16).is_err());
        let unknown = Layout::new([("unclassified".into(), 8)]).unwrap();
        assert!(Plan::new(&unknown, &cursor(8, 3), Kv::Bf16).is_err());
    }
}
