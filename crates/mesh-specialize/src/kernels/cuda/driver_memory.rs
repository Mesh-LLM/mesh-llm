//! Allocation-event accounting for one thread-bound CUDA context.
//!
//! Counts requested device-buffer bytes, including parked allocations, but not
//! driver-internal graph/JIT reservations. Reset and snapshot require a quiescent
//! owner thread; relaxed counters do not publish any other memory.

use serde::Serialize;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[derive(Clone, Copy)]
pub(crate) enum Category {
    TargetKv,
    DraftKv,
    Arena,
    PoolParked,
    Other,
    Weights,
}

impl Category {
    const fn index(self) -> usize {
        match self {
            Self::TargetKv => 0,
            Self::DraftKv => 1,
            Self::Arena => 2,
            Self::PoolParked => 3,
            Self::Other => 4,
            Self::Weights => 5,
        }
    }
}

/// A buffer can contain both categorized payload and unrelated state/padding.
#[derive(Clone, Copy)]
pub(crate) struct Attribution {
    category: Category,
    pub(crate) categorized_bytes: usize,
    pub(crate) other_bytes: usize,
}

impl Attribution {
    pub(crate) const fn new(category: Category, bytes: usize) -> Self {
        Self {
            category,
            categorized_bytes: bytes,
            other_bytes: 0,
        }
    }

    fn bytes(self) -> usize {
        self.categorized_bytes + self.other_bytes
    }
}

#[derive(Default)]
struct Counter {
    live: AtomicUsize,
    high_water: AtomicUsize,
}

impl Counter {
    fn add(&self, bytes: usize) {
        let live = self.live.fetch_add(bytes, Relaxed) + bytes;
        self.high_water.fetch_max(live, Relaxed);
    }

    fn subtract(&self, bytes: usize) {
        self.live.fetch_sub(bytes, Relaxed);
    }

    fn reset(&self) {
        self.high_water.store(self.live.load(Relaxed), Relaxed);
    }

    fn snapshot(&self) -> Usage {
        Usage {
            live_bytes: self.live.load(Relaxed),
            high_water_bytes: self.high_water.load(Relaxed),
        }
    }
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Usage {
    pub(crate) live_bytes: usize,
    pub(crate) high_water_bytes: usize,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Snapshot {
    pub(crate) target_kv: Usage,
    pub(crate) draft_kv: Usage,
    pub(crate) arena: Usage,
    pub(crate) pool_parked: Usage,
    pub(crate) other: Usage,
    pub(crate) weights: Usage,
    pub(crate) total: Usage,
}

#[derive(Default)]
pub(crate) struct Accounting {
    categories: [Counter; 6],
    total: Counter,
}

impl Accounting {
    fn add_categories(&self, allocation: Attribution) {
        self.categories[allocation.category.index()].add(allocation.categorized_bytes);
        self.categories[Category::Other.index()].add(allocation.other_bytes);
    }

    fn subtract_categories(&self, allocation: Attribution) {
        self.categories[allocation.category.index()].subtract(allocation.categorized_bytes);
        self.categories[Category::Other.index()].subtract(allocation.other_bytes);
    }

    pub(crate) fn allocate(&self, allocation: Attribution) {
        self.total.add(allocation.bytes());
        self.add_categories(allocation);
    }

    pub(crate) fn free(&self, allocation: Attribution) {
        self.subtract_categories(allocation);
        self.total.subtract(allocation.bytes());
    }

    pub(crate) fn park(&self, allocation: Attribution) {
        self.subtract_categories(allocation);
        self.categories[Category::PoolParked.index()].add(allocation.bytes());
    }

    pub(crate) fn take(&self, allocation: Attribution) {
        self.categories[Category::PoolParked.index()].subtract(allocation.bytes());
        self.add_categories(allocation);
    }

    /// Begin a new high-water window, retaining all currently live bytes.
    pub(crate) fn reset(&self) -> Snapshot {
        for category in &self.categories {
            category.reset();
        }
        self.total.reset();
        self.snapshot()
    }

    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            target_kv: self.categories[Category::TargetKv.index()].snapshot(),
            draft_kv: self.categories[Category::DraftKv.index()].snapshot(),
            arena: self.categories[Category::Arena.index()].snapshot(),
            pool_parked: self.categories[Category::PoolParked.index()].snapshot(),
            other: self.categories[Category::Other.index()].snapshot(),
            weights: self.categories[Category::Weights.index()].snapshot(),
            total: self.total.snapshot(),
        }
    }
}

#[cfg(test)]
#[path = "driver_memory/tests.rs"]
mod tests;
