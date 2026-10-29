use super::{DraftCache, Pending, export_offset, prefill_chunks, unused_seed_read_count};
use anyhow::{Result, bail};
use std::{cell::RefCell, rc::Rc};

#[test]
fn only_device_seed_mode_reads_an_unused_terminal_teacher() {
    use super::{TokenMode, terminal_seed_read_count};
    for mode in [
        TokenMode::Host,
        TokenMode::HostSeedDeviceSuffix,
        TokenMode::DeviceSeed,
    ] {
        let scheduled = [0, 1, 2, 3, 4].map(|count| terminal_seed_read_count(mode, count, true));

        let expected = match mode {
            TokenMode::Host | TokenMode::HostSeedDeviceSuffix => [None; 5],
            TokenMode::DeviceSeed => [Some(1), None, None, None, None],
        };
        assert_eq!(scheduled, expected);
    }
}

const MAX_ROWS: usize = 2_048;
const ROW_BYTES: usize = 5_120 * 2;

/// Each chunk's in-place export starts where the previous one ended and the
/// last ends at the whole-prompt extent.
fn assert_exports_tile(rows: usize, expected: &[(usize, usize)]) {
    let chunks: Vec<_> = prefill_chunks(rows, MAX_ROWS).collect();
    assert_eq!(chunks.first(), expected.first(), "{rows}");
    assert_eq!(chunks.last(), expected.last(), "{rows}");
    let mut next = 0;
    for &(first, count) in &chunks {
        assert!((1..=MAX_ROWS).contains(&count), "{rows}");
        assert_eq!(export_offset(first, ROW_BYTES).unwrap(), next, "{rows}");
        next += count * ROW_BYTES;
    }
    assert_eq!(next, rows * ROW_BYTES, "{rows}");
}

#[test]
fn chunk_exports_tile_the_prompt_at_boundaries() {
    assert_exports_tile(2_047, &[(0, 2_047)]);
    assert_exports_tile(2_048, &[(0, 2_048)]);
    assert_exports_tile(2_049, &[(0, 2_048), (2_048, 1)]);
    assert_exports_tile(4_096, &[(0, 2_048), (2_048, 2_048)]);
    assert_exports_tile(32_767, &[(0, 2_048), (30_720, 2_047)]);
    assert_eq!(prefill_chunks(2_049, MAX_ROWS).count(), 2);
    assert_eq!(prefill_chunks(32_767, MAX_ROWS).count(), 16);
    assert_eq!(prefill_chunks(32_768, MAX_ROWS).count(), 16);
}

#[test]
fn chunks_match_slice_chunks() {
    for rows in [1, 5, 2_047, 2_048, 2_049, 4_096, 32_767] {
        let prompt: Vec<u32> = (0_u32..).take(rows).collect();
        let sliced: Vec<_> = prompt.chunks(MAX_ROWS).collect();
        let ranged: Vec<_> = prefill_chunks(rows, MAX_ROWS)
            .map(|(first, count)| &prompt[first..first + count])
            .collect();
        assert_eq!(sliced, ranged, "{rows}");
    }
}

#[test]
fn export_offset_rejects_overflow() {
    assert_eq!(export_offset(2_048, ROW_BYTES).unwrap(), 2_048 * ROW_BYTES);
    assert!(export_offset(usize::MAX, ROW_BYTES).is_err());
}

#[test]
fn uninitialized_host_cache_cannot_manufacture_a_proposal() {
    let cache = DraftCache::Host { ready: None };

    let result = cache.last_hidden();

    assert!(result.is_err());
}

#[test]
fn unread_seed_is_validated_only_before_target_only_or_terminal_work() {
    let counts = [0, 1, 2, 3, 4];

    let scheduled = counts.map(|count| unused_seed_read_count(count, true));

    assert_eq!(scheduled, [Some(1), None, None, None, None]);
    assert!(
        counts
            .into_iter()
            .all(|count| unused_seed_read_count(count, false).is_none())
    );
}

#[test]
fn output_tails_schedule_seed_validation_for_the_final_target_only_step() {
    let output_limits = [2, 3, 4, 5, 6];

    let reads = output_limits.map(|limit| {
        let count = super::accounting::proposal_count(4, limit - 1);
        unused_seed_read_count(count, true)
    });

    assert_eq!(reads, [Some(1), None, None, None, None]);
}

struct Owner {
    name: &'static str,
    events: Rc<RefCell<Vec<&'static str>>>,
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.events.borrow_mut().push(self.name);
    }
}

fn request_owners(events: &Rc<RefCell<Vec<&'static str>>>) -> [Owner; 4] {
    ["target", "draft", "chain", "cache"].map(|name| Owner {
        name,
        events: Rc::clone(events),
    })
}

#[test]
fn pending_request_finishes_before_owner_release_on_success_or_error() {
    for success in [true, false] {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut request = Pending::new(request_owners(&events), || {
            events.borrow_mut().push("complete");
            Ok(())
        });
        let operation = if success {
            Ok(())
        } else {
            Err(anyhow::anyhow!("teacher failure"))
        };

        let result = super::super::super::complete(operation, request.finish());
        drop(request);

        assert_eq!(result.is_ok(), success);
        assert_eq!(
            *events.borrow(),
            ["complete", "target", "draft", "chain", "cache"]
        );
    }
}

#[test]
fn pending_request_retains_owners_through_early_and_late_failure() {
    for failure in [
        "normalize",
        "seed extraction",
        "round initialization",
        "teacher",
    ] {
        let events = Rc::new(RefCell::new(Vec::new()));

        let result = (|| -> Result<()> {
            let _request = Pending::new(request_owners(&events), || {
                events.borrow_mut().push("complete");
                Ok(())
            });
            events.borrow_mut().push(failure);
            bail!(failure)
        })();

        assert!(result.is_err());
        assert_eq!(
            *events.borrow(),
            [failure, "complete", "target", "draft", "chain", "cache"]
        );
    }
}

#[test]
fn pending_request_completes_before_owner_release_during_unwind() {
    let events = Rc::new(RefCell::new(Vec::new()));

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _request = Pending::new(request_owners(&events), || {
            events.borrow_mut().push("complete");
            Ok(())
        });
        panic!("seed unwind");
    }));

    assert!(result.is_err());
    assert_eq!(
        *events.borrow(),
        ["complete", "target", "draft", "chain", "cache"]
    );
}
