//! Retained host accounting for explicitly observed resource lifetimes.
//!
//! This module performs no driver calls and does not certify production teardown.
//! Callers must assign a unique identity to each lifetime within an observer,
//! including when a driver reuses a raw handle. Pool transfers are not releases.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// Resource classes whose driver lifetimes can be observed independently.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ResourceKind {
    Context,
    Buffer,
    Module,
    Event,
    Stream,
    Graph,
    GraphExecutable,
    PhysicalAllocation,
    Mapping,
    VirtualReservation,
}

impl ResourceKind {
    pub const ALL: [Self; 10] = [
        Self::Context,
        Self::Buffer,
        Self::Module,
        Self::Event,
        Self::Stream,
        Self::Graph,
        Self::GraphExecutable,
        Self::PhysicalAllocation,
        Self::Mapping,
        Self::VirtualReservation,
    ];

    /// Stable receipt key.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Context => "context",
            Self::Buffer => "buffer",
            Self::Module => "module",
            Self::Event => "event",
            Self::Stream => "stream",
            Self::Graph => "graph",
            Self::GraphExecutable => "graph_executable",
            Self::PhysicalAllocation => "physical_allocation",
            Self::Mapping => "mapping",
            Self::VirtualReservation => "virtual_reservation",
        }
    }
}

/// A lifetime identity, rather than a reusable driver handle.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Resource {
    pub kind: ResourceKind,
    pub identity: u64,
}

/// The result of an actual release attempt, supplied by its driver owner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReleaseOutcome {
    Succeeded,
    Failed,
}

/// Cumulative counts; failed attempts never reduce outstanding ownership.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    pub acquired: u64,
    pub released: u64,
    pub failed_releases: u64,
}

/// Accounting errors are retained as well as returned to the caller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AccountingError {
    DuplicateAcquisition,
    DuplicateRelease,
    UnknownRelease,
    Overflow,
    Poisoned,
}

/// Immutable, detached observation of one coherent ledger state.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Snapshot {
    counts: BTreeMap<ResourceKind, Counts>,
    duplicate_acquisitions: u64,
    duplicate_releases: u64,
    unknown_releases: u64,
    overflowed: bool,
    cleanup_errors: Vec<String>,
    context_destroy_results: Vec<i32>,
}

impl Snapshot {
    /// CUDA results of every observed context destroy, in order.
    pub fn context_destroy_results(&self) -> &[i32] {
        &self.context_destroy_results
    }

    /// Acquired minus successfully released, over every class.
    pub fn live_total(&self) -> u64 {
        self.counts
            .values()
            .map(|counts| counts.acquired.saturating_sub(counts.released))
            .sum()
    }

    /// Failed or skipped operations observed by the buffer/context owners.
    pub fn cleanup_errors(&self) -> &[String] {
        &self.cleanup_errors
    }

    pub fn counts(&self, kind: ResourceKind) -> Counts {
        self.counts.get(&kind).copied().unwrap_or_default()
    }

    pub fn duplicate_acquisitions(&self) -> u64 {
        self.duplicate_acquisitions
    }

    pub fn duplicate_releases(&self) -> u64 {
        self.duplicate_releases
    }

    pub fn unknown_releases(&self) -> u64 {
        self.unknown_releases
    }

    pub fn overflowed(&self) -> bool {
        self.overflowed
    }

    /// Checks only recorded releases, requiring exercise of every claimed class.
    /// This cannot establish that production acquisition/release hooks ran.
    pub fn releases_balanced(&self, exercised: &[ResourceKind]) -> bool {
        !exercised.is_empty()
            && self.cleanup_errors.is_empty()
            && !self.overflowed
            && self.duplicate_acquisitions == 0
            && self.duplicate_releases == 0
            && self.unknown_releases == 0
            && self
                .counts
                .values()
                .all(|counts| counts.acquired == counts.released && counts.failed_releases == 0)
            && exercised.iter().all(|kind| self.counts(*kind).acquired > 0)
    }
}

#[derive(Default)]
struct State {
    released: BTreeMap<Resource, bool>,
    snapshot: Snapshot,
    #[cfg(any(test, target_os = "linux"))]
    next_identity: u64,
}

/// Clones retain only host accounting, so observation can outlive every owner.
/// Dropping an observer never records a resource release or clears its counters.
#[derive(Clone, Default)]
pub struct Observer {
    state: Arc<Mutex<State>>,
}

impl Observer {
    /// Observe contexts created by `operation` on this thread, including their
    /// later cleanup. Owners retain only a clone of this host ledger. Each context
    /// records its own buffers, modules, events, streams, graphs, executables, VMM
    /// handles, and activation/restoration failures; nothing else is observed.
    pub fn scope<T>(&self, operation: impl FnOnce() -> T) -> T {
        struct Restore(Option<Observer>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE.with(|active| active.replace(self.0.take()));
            }
        }
        let _restore = Restore(ACTIVE.with(|active| active.replace(Some(self.clone()))));
        operation()
    }

    #[cfg(any(test, target_os = "linux"))]
    pub(crate) fn active() -> Option<Self> {
        ACTIVE.with(|active| active.borrow().clone())
    }

    #[cfg(any(test, target_os = "linux"))]
    fn acquire_next(&self, kind: ResourceKind) -> Result<Resource, AccountingError> {
        let mut state = self.lock()?;
        loop {
            let identity = state.next_identity;
            state.next_identity = checked(identity.checked_add(1), &mut state)?;
            let resource = Resource { kind, identity };
            if state.released.contains_key(&resource) {
                continue;
            }
            let mut counts = state.snapshot.counts(kind);
            counts.acquired = checked(counts.acquired.checked_add(1), &mut state)?;
            state.snapshot.counts.insert(kind, counts);
            state.released.insert(resource, false);
            return Ok(resource);
        }
    }

    #[cfg(any(test, target_os = "linux"))]
    pub(crate) fn error(&self, operation: &str, error: impl std::fmt::Display) {
        // Poisoning already makes every subsequent snapshot return an error.
        if let Ok(mut state) = self.lock() {
            state
                .snapshot
                .cleanup_errors
                .push(format!("{operation}: {error}"));
        }
    }

    #[cfg(any(test, target_os = "linux"))]
    fn context_destroyed(&self, result: i32) {
        if let Ok(mut state) = self.lock() {
            state.snapshot.context_destroy_results.push(result);
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, State>, AccountingError> {
        self.state.lock().map_err(|_| AccountingError::Poisoned)
    }

    /// Record acquisition only after the underlying resource was acquired.
    /// Errors leave a permanent anomaly or overflow marker in the snapshot.
    pub fn acquire(&self, resource: Resource) -> Result<(), AccountingError> {
        let mut state = self.lock()?;
        if state.released.contains_key(&resource) {
            let next = state.snapshot.duplicate_acquisitions.checked_add(1);
            state.snapshot.duplicate_acquisitions = checked(next, &mut state)?;
            return Err(AccountingError::DuplicateAcquisition);
        }
        let mut counts = state.snapshot.counts(resource.kind);
        counts.acquired = checked(counts.acquired.checked_add(1), &mut state)?;
        state.snapshot.counts.insert(resource.kind, counts);
        state.released.insert(resource, false);
        Ok(())
    }

    /// Record the driver result; failed releases retain live ownership forever
    /// unless a later successful release is explicitly observed for that lifetime.
    pub fn release(
        &self,
        resource: Resource,
        outcome: ReleaseOutcome,
    ) -> Result<(), AccountingError> {
        let mut state = self.lock()?;
        match state.released.get(&resource) {
            None => {
                let next = state.snapshot.unknown_releases.checked_add(1);
                state.snapshot.unknown_releases = checked(next, &mut state)?;
                return Err(AccountingError::UnknownRelease);
            }
            Some(true) => {
                let next = state.snapshot.duplicate_releases.checked_add(1);
                state.snapshot.duplicate_releases = checked(next, &mut state)?;
                return Err(AccountingError::DuplicateRelease);
            }
            Some(false) => {}
        }
        let mut counts = state.snapshot.counts(resource.kind);
        match outcome {
            ReleaseOutcome::Succeeded => {
                counts.released = checked(counts.released.checked_add(1), &mut state)?;
                state.released.insert(resource, true);
            }
            ReleaseOutcome::Failed => {
                counts.failed_releases =
                    checked(counts.failed_releases.checked_add(1), &mut state)?;
            }
        }
        state.snapshot.counts.insert(resource.kind, counts);
        Ok(())
    }

    /// A poisoned recorder returns an error rather than a potentially clean view.
    pub fn snapshot(&self) -> Result<Snapshot, AccountingError> {
        Ok(self.lock()?.snapshot.clone())
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Observer>> = const { RefCell::new(None) };
}

/// Context-local raw-pointer mapping. It owns no CUDA resources, and remains
/// intact across pool park/take transfers and failed physical frees.
#[cfg(any(test, target_os = "linux"))]
pub(crate) struct Ownership {
    observer: Observer,
    context: Option<Resource>,
    buffers: RefCell<BTreeMap<u64, Resource>>,
}

#[cfg(any(test, target_os = "linux"))]
impl Ownership {
    pub(crate) fn acquired_context(observer: Observer) -> Self {
        let context = match observer.acquire_next(ResourceKind::Context) {
            Ok(resource) => Some(resource),
            Err(error) => {
                observer.error("record context acquisition", format_args!("{error:?}"));
                None
            }
        };
        Self {
            observer,
            context,
            buffers: RefCell::new(BTreeMap::new()),
        }
    }

    pub(crate) fn acquired_buffer(&self, pointer: u64) {
        let mut buffers = self.buffers.borrow_mut();
        if buffers.contains_key(&pointer) {
            self.error("record buffer acquisition", "raw pointer is already live");
            return;
        }
        match self.observer.acquire_next(ResourceKind::Buffer) {
            Ok(resource) => {
                buffers.insert(pointer, resource);
            }
            Err(error) => self.error("record buffer acquisition", format_args!("{error:?}")),
        }
    }

    pub(crate) fn freed_buffer(&self, pointer: u64, result: i32) {
        let mut buffers = self.buffers.borrow_mut();
        match buffers.get(&pointer).copied() {
            Some(resource) => {
                self.released(resource, result);
                if result == 0 {
                    buffers.remove(&pointer);
                }
            }
            None => self.error("record buffer free", "unknown raw pointer"),
        }
    }

    pub(crate) fn destroyed_context(&self, result: i32) {
        self.observer.context_destroyed(result);
        if let Some(resource) = self.context {
            self.released(resource, result);
        }
    }

    /// Record one successful driver acquisition of a wrapper-owned handle.
    pub(crate) fn acquired(&self, kind: ResourceKind) -> Option<Resource> {
        match self.observer.acquire_next(kind) {
            Ok(resource) => Some(resource),
            Err(error) => {
                self.error("record acquisition", format_args!("{kind:?}: {error:?}"));
                None
            }
        }
    }

    /// A handle the driver returned alongside a failure, destroyed immediately.
    pub(crate) fn partial(&self, kind: ResourceKind, cleanup_result: i32) {
        if let Some(resource) = self.acquired(kind) {
            self.released(resource, cleanup_result);
        }
    }

    pub(crate) fn released(&self, resource: Resource, result: i32) {
        if result != 0 {
            self.error(
                "physical resource release failed",
                format_args!("{resource:?}, CUDA result {result}"),
            );
        }
        let outcome = if result == 0 {
            ReleaseOutcome::Succeeded
        } else {
            ReleaseOutcome::Failed
        };
        if let Err(error) = self.observer.release(resource, outcome) {
            self.error("record resource release", format_args!("{error:?}"));
        }
    }

    pub(crate) fn error(&self, operation: &str, error: impl std::fmt::Display) {
        self.observer.error(operation, error);
    }

    /// Current live total of the shared ledger, or None if it is poisoned.
    pub(crate) fn live_total(&self) -> Option<u64> {
        self.observer
            .snapshot()
            .ok()
            .map(|snapshot| snapshot.live_total())
    }
}

fn checked(value: Option<u64>, state: &mut State) -> Result<u64, AccountingError> {
    value.ok_or_else(|| {
        state.snapshot.overflowed = true;
        AccountingError::Overflow
    })
}

#[cfg(any(test, target_os = "linux"))]
#[path = "driver_lifecycle/receipt.rs"]
pub(crate) mod receipt;

#[cfg(test)]
#[path = "driver_lifecycle/tests.rs"]
mod tests;
