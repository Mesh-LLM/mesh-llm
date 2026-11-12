//! Thread-bound byte reservations. Physical owners decide when a lease may drop.
use std::{cell::Cell, fmt, num::NonZeroUsize, rc::Rc};

struct Ledger {
    limit: usize,
    used: Cell<usize>,
}

/// Clones share one ledger; no lease can be forged or moved across threads.
#[derive(Clone)]
pub struct ContextBudget {
    ledger: Rc<Ledger>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityError {
    Exhausted { requested: usize, available: usize },
    InvalidSplit { requested: usize, held: usize },
}

impl fmt::Display for CapacityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exhausted {
                requested,
                available,
            } => write!(
                formatter,
                "target VMM budget exhausted: requested {requested} bytes, available {available}"
            ),
            Self::InvalidSplit { requested, held } => write!(
                formatter,
                "cannot split {requested} bytes from a {held}-byte lease"
            ),
        }
    }
}
impl std::error::Error for CapacityError {}

/// Move-only credit. Drop refunds bytes; it is not a CUDA retirement receipt.
pub struct Lease {
    ledger: Rc<Ledger>,
    bytes: usize,
}

impl ContextBudget {
    pub fn new(limit: NonZeroUsize) -> Self {
        Self {
            ledger: Rc::new(Ledger {
                limit: limit.get(),
                used: Cell::new(0),
            }),
        }
    }

    pub fn limit_bytes(&self) -> usize {
        self.ledger.limit
    }

    pub fn used_bytes(&self) -> usize {
        self.ledger.used.get()
    }

    pub fn try_reserve(&self, bytes: usize) -> Result<Lease, CapacityError> {
        let used = self.ledger.used.get();
        let available = self.ledger.limit - used;
        if bytes > available {
            return Err(CapacityError::Exhausted {
                requested: bytes,
                available,
            });
        }
        // bytes <= limit - used proves this addition cannot overflow.
        self.ledger.used.set(used + bytes);
        Ok(Lease {
            ledger: Rc::clone(&self.ledger),
            bytes,
        })
    }
}

impl Lease {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Transfers credit without changing the shared ledger's charge.
    pub fn split(&mut self, bytes: usize) -> Result<Self, CapacityError> {
        if bytes > self.bytes {
            return Err(CapacityError::InvalidSplit {
                requested: bytes,
                held: self.bytes,
            });
        }
        self.bytes -= bytes;
        Ok(Self {
            ledger: Rc::clone(&self.ledger),
            bytes,
        })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.ledger.used.set(self.ledger.used.get() - self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_capacity_shared_owners_and_last_lease_release() {
        let budget = ContextBudget::new(NonZeroUsize::new(16).unwrap());
        let other = budget.clone();
        let first = budget.try_reserve(8).unwrap();
        let second = other.try_reserve(8).unwrap();
        assert_eq!((budget.limit_bytes(), other.used_bytes()), (16, 16));
        assert!(matches!(
            budget.try_reserve(1),
            Err(CapacityError::Exhausted {
                requested: 1,
                available: 0
            })
        ));
        drop(first);
        assert_eq!(budget.used_bytes(), 8);
        drop(second);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn splitting_transfers_credit_and_unused_reservation_refunds_once() {
        let budget = ContextBudget::new(NonZeroUsize::new(24).unwrap());
        let mut reservation = budget.try_reserve(24).unwrap();
        let page = reservation.split(8).unwrap();
        assert_eq!(
            (reservation.bytes(), page.bytes(), budget.used_bytes()),
            (16, 8, 24)
        );
        assert!(matches!(
            reservation.split(17),
            Err(CapacityError::InvalidSplit {
                requested: 17,
                held: 16
            })
        ));
        assert_eq!(budget.used_bytes(), 24);
        drop(reservation);
        assert_eq!(budget.used_bytes(), 8);
        drop(budget);
        // The lease owns its ledger even after the original budget owner drops.
        assert_eq!(page.bytes(), 8);
        drop(page);
    }

    #[test]
    fn maximum_budget_rejects_overflow_and_zero_credit_is_neutral() {
        let budget = ContextBudget::new(NonZeroUsize::new(usize::MAX).unwrap());
        let full = budget.try_reserve(usize::MAX).unwrap();
        let empty = budget.try_reserve(0).unwrap();
        assert!(budget.try_reserve(1).is_err());
        drop(empty);
        assert_eq!(budget.used_bytes(), usize::MAX);
        drop(full);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn distinct_ledgers_do_not_refund_each_other() {
        let first = ContextBudget::new(NonZeroUsize::new(8).unwrap());
        let second = ContextBudget::new(NonZeroUsize::new(8).unwrap());
        let a = first.try_reserve(8).unwrap();
        let b = second.try_reserve(8).unwrap();
        drop(a);
        assert_eq!((first.used_bytes(), second.used_bytes()), (0, 8));
        drop(b);
        assert_eq!(second.used_bytes(), 0);
    }
}
