//! Transactional sequence cursor for a stateful decoder session.

use anyhow::{Context, Result, ensure};
#[cfg(any(target_os = "linux", test))]
use std::sync::Arc;

const MAX_CAPACITY: usize = 262_144;
const MAX_ROWS: usize = 2_048;

/// Tracks committed rows and prevents reuse after a partially failed decoder step.
#[derive(Debug)]
pub struct Cursor {
    past: usize,
    capacity: usize,
    poisoned: bool,
    #[cfg(any(target_os = "linux", test))]
    lease: Option<Arc<()>>,
}

impl Cursor {
    /// Create a cursor with a fixed, nonzero context capacity.
    pub fn new(capacity: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_CAPACITY).contains(&capacity),
            "session capacity must be in 1..={MAX_CAPACITY}"
        );
        Ok(Self {
            past: 0,
            capacity,
            poisoned: false,
            #[cfg(any(target_os = "linux", test))]
            lease: None,
        })
    }

    pub fn past(&self) -> usize {
        self.past
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn mark_poisoned(&mut self) {
        self.poisoned = true;
    }

    /// Copy the committed cursor position into an independent, usable cursor.
    pub fn fork(&self) -> Result<Self> {
        ensure!(!self.poisoned, "session cursor is poisoned");
        Ok(Self {
            past: self.past,
            capacity: self.capacity,
            poisoned: false,
            #[cfg(any(target_os = "linux", test))]
            lease: None,
        })
    }

    /// Move the committed position back to `past` after the caller restored every
    /// state region that rows `past..` modified (speculative rejection).
    ///
    /// Only an unpoisoned cursor may rewind, and never forward: rows beyond the
    /// current committed position were never written by a committed step.
    pub fn rewind(&mut self, past: usize) -> Result<()> {
        ensure!(!self.poisoned, "session cursor is poisoned");
        ensure!(
            past <= self.past,
            "cursor rewind to {past} exceeds committed position {}",
            self.past
        );
        self.past = past;
        Ok(())
    }

    /// Move the actual cursor into an owned transaction, leaving an unusable lease.
    /// The device owner must remain retained until retirement, even on cancellation.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn begin_owned(&mut self, rows: usize) -> Result<OwnedTransaction> {
        let end = validate_request(self.past, self.capacity, self.poisoned, rows)?;
        let lease = Arc::new(());
        let replacement = Self {
            past: self.past,
            capacity: self.capacity,
            poisoned: true,
            lease: Some(Arc::clone(&lease)),
        };
        Ok(OwnedTransaction {
            cursor: Some(std::mem::replace(self, replacement)),
            lease,
            rows,
            end,
        })
    }

    /// Begin a bounded decoder transaction.
    ///
    /// The caller must keep this transaction alive across every decoder layer and
    /// final logits calculation, and commit it only after the entire step succeeds.
    /// Dropping it early poisons the cursor because device state may be partially updated.
    pub fn begin(&mut self, rows: usize) -> Result<Transaction<'_>> {
        let end = validate_request(self.past, self.capacity, self.poisoned, rows)?;
        Ok(Transaction {
            past: self.past,
            rows,
            end,
            cursor: self,
            committed: false,
        })
    }
}

/// Movable transaction holding the original cursor, never a fork or self-reference.
#[cfg(any(target_os = "linux", test))]
pub(crate) struct OwnedTransaction {
    cursor: Option<Cursor>,
    lease: Arc<()>,
    rows: usize,
    end: usize,
}

#[cfg(any(target_os = "linux", test))]
impl OwnedTransaction {
    pub(crate) fn past(&self) -> Result<usize> {
        Ok(self
            .cursor
            .as_ref()
            .context("owned cursor already resolved")?
            .past)
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn capacity(&self) -> Result<usize> {
        Ok(self
            .cursor
            .as_ref()
            .context("owned cursor already resolved")?
            .capacity)
    }

    pub(crate) fn end(&self) -> usize {
        self.end
    }

    /// Resolve only after all physical readers and result validation complete.
    pub(crate) fn resolve(&mut self, destination: &mut Cursor, publish: bool) -> Result<usize> {
        ensure!(
            destination.poisoned
                && destination
                    .lease
                    .as_ref()
                    .is_some_and(|lease| Arc::ptr_eq(lease, &self.lease)),
            "owned cursor lease does not match destination"
        );
        let mut cursor = self
            .cursor
            .take()
            .context("owned cursor already resolved")?;
        if publish {
            cursor.past = self.end;
        } else {
            // Cancellation is not rollback of device writes; this session is unusable.
            cursor.poisoned = true;
        }
        *destination = cursor;
        Ok(self.end)
    }
}

/// Exclusive lease on a cursor while one complete decoder step is in flight.
pub struct Transaction<'a> {
    cursor: &'a mut Cursor,
    past: usize,
    rows: usize,
    end: usize,
    committed: bool,
}

impl Transaction<'_> {
    /// The committed prefix length at the start of this transaction.
    pub fn past(&self) -> usize {
        self.past
    }

    /// Number of rows reserved by this transaction.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Fixed capacity of the session.
    pub fn capacity(&self) -> usize {
        self.cursor.capacity
    }

    /// Commit the new prefix length after all decoder layers and final logits succeed.
    pub fn commit(mut self) -> usize {
        self.cursor.past = self.end;
        self.committed = true;
        self.end
    }
}

impl Drop for Transaction<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.cursor.poisoned = true;
        }
    }
}

fn validate_request(past: usize, capacity: usize, poisoned: bool, rows: usize) -> Result<usize> {
    ensure!(!poisoned, "session cursor is poisoned");
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "rows must be in 1..={MAX_ROWS}"
    );
    let end = past
        .checked_add(rows)
        .context("session cursor position overflows usize")?;
    ensure!(end <= capacity, "session request exceeds context capacity");
    Ok(end)
}

#[cfg(test)]
mod tests {
    use super::{Cursor, MAX_CAPACITY, MAX_ROWS, validate_request};

    #[test]
    fn owned_cursor_is_exclusive_movable_and_resolves_once() {
        let mut cursor = Cursor::new(8).unwrap();
        cursor.begin(2).unwrap().commit();
        let mut pending = Box::new(cursor.begin_owned(3).unwrap());
        assert_eq!(pending.past().unwrap(), 2);
        assert_eq!(pending.rows(), 3);
        assert_eq!(pending.capacity().unwrap(), 8);
        assert_eq!(pending.end(), 5);
        assert!(cursor.is_poisoned());
        assert!(cursor.begin(1).is_err());
        assert!(cursor.begin_owned(1).is_err());
        assert!(cursor.fork().is_err());
        assert_eq!(pending.resolve(&mut cursor, true).unwrap(), 5);
        assert_eq!(cursor.past(), 5);
        assert!(!cursor.is_poisoned());
        assert!(pending.resolve(&mut cursor, true).is_err());
        let _next = cursor.begin_owned(1).unwrap();
        assert!(pending.resolve(&mut cursor, true).is_err());
    }

    #[test]
    fn owned_cursor_discard_partial_failure_and_foreign_destination_fail_closed() {
        let mut cursor = Cursor::new(8).unwrap();
        let mut other = Cursor::new(8).unwrap();
        let mut pending = cursor.begin_owned(2).unwrap();
        assert!(pending.resolve(&mut other, true).is_err());
        assert!(!other.is_poisoned());
        assert_eq!(pending.resolve(&mut cursor, false).unwrap(), 2);
        assert_eq!(cursor.past(), 0);
        assert!(cursor.is_poisoned());
        let mut partial = Cursor::new(8).unwrap();
        drop(partial.begin_owned(1).unwrap());
        assert!(partial.is_poisoned());
        assert!(partial.begin(1).is_err());
        let mut rejected = Cursor::new(2).unwrap();
        assert!(rejected.begin_owned(3).is_err());
        assert!(!rejected.is_poisoned());
    }

    #[test]
    fn successful_transactions_advance_only_when_committed() {
        let mut cursor = Cursor::new(20).unwrap();
        {
            let transaction = cursor.begin(17).unwrap();
            assert_eq!(transaction.past(), 0);
            assert_eq!(transaction.rows(), 17);
            assert_eq!(transaction.capacity(), 20);
            assert_eq!(transaction.commit(), 17);
        }
        assert_eq!(cursor.past(), 17);
        assert_eq!(cursor.begin(1).unwrap().commit(), 18);
        assert_eq!(cursor.past(), 18);
        assert!(!cursor.is_poisoned());
    }

    #[test]
    fn dropping_an_uncommitted_transaction_poisons_the_cursor() {
        let mut cursor = Cursor::new(32).unwrap();
        drop(cursor.begin(4).unwrap());
        assert_eq!(cursor.past(), 0);
        assert!(cursor.is_poisoned());
        assert!(cursor.begin(1).is_err());
    }

    #[test]
    fn rejected_requests_leave_the_cursor_unchanged_and_usable() {
        let mut cursor = Cursor::new(2_048).unwrap();
        for rows in [0, MAX_ROWS + 1, 2_049] {
            assert!(cursor.begin(rows).is_err());
            assert_eq!(cursor.past(), 0);
            assert!(!cursor.is_poisoned());
        }
        assert!(validate_request(usize::MAX, usize::MAX, false, 1).is_err());
        assert_eq!(cursor.past(), 0);
        assert!(!cursor.is_poisoned());

        let mut short = Cursor::new(2).unwrap();
        assert!(short.begin(3).is_err());
        assert_eq!(short.past(), 0);
        assert!(!short.is_poisoned());
    }

    #[test]
    fn full_capacity_commit_rejects_more_rows_without_poisoning() {
        let mut cursor = Cursor::new(3).unwrap();
        assert_eq!(cursor.begin(3).unwrap().commit(), 3);
        assert!(cursor.begin(1).is_err());
        assert_eq!(cursor.past(), 3);
        assert!(!cursor.is_poisoned());
    }

    #[test]
    fn forked_cursors_advance_independently() {
        let mut original = Cursor::new(20).unwrap();
        original.begin(4).unwrap().commit();

        let mut fork = original.fork().unwrap();
        assert_eq!(fork.past(), 4);
        assert_eq!(fork.capacity(), 20);
        assert_eq!(fork.begin(3).unwrap().commit(), 7);
        assert_eq!(fork.past(), 7);
        assert_eq!(original.past(), 4);
        assert!(!original.is_poisoned());
        assert!(!fork.is_poisoned());
    }

    #[test]
    fn poisoned_cursor_cannot_be_forked() {
        let mut cursor = Cursor::new(20).unwrap();
        drop(cursor.begin(1).unwrap());
        assert!(cursor.is_poisoned());
        assert!(cursor.fork().is_err());
    }

    #[test]
    fn rewind_moves_back_to_an_earlier_committed_position() {
        let mut cursor = Cursor::new(20).unwrap();
        cursor.begin(9).unwrap().commit();
        cursor.rewind(4).unwrap();
        assert_eq!(cursor.past(), 4);
        assert_eq!(cursor.begin(2).unwrap().commit(), 6);
        cursor.rewind(6).unwrap();
        assert_eq!(cursor.past(), 6);
        cursor.rewind(0).unwrap();
        assert_eq!(cursor.past(), 0);
    }

    #[test]
    fn rewind_past_the_committed_position_fails_and_leaves_cursor_usable() {
        let mut cursor = Cursor::new(20).unwrap();
        cursor.begin(3).unwrap().commit();
        assert!(cursor.rewind(4).is_err());
        assert_eq!(cursor.past(), 3);
        assert!(!cursor.is_poisoned());
    }

    #[test]
    fn poisoned_cursor_cannot_rewind() {
        let mut cursor = Cursor::new(20).unwrap();
        cursor.begin(3).unwrap().commit();
        drop(cursor.begin(1).unwrap());
        assert!(cursor.rewind(1).is_err());
        assert_eq!(cursor.past(), 3);
    }

    #[test]
    fn enforces_capacity_bounds() {
        assert!(Cursor::new(0).is_err());
        assert_eq!(Cursor::new(MAX_CAPACITY).unwrap().capacity(), MAX_CAPACITY);
        assert!(Cursor::new(MAX_CAPACITY + 1).is_err());
    }
}
