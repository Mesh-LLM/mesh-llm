//! Exact-size device allocation pool (default on) for one CUDA context.
//!
//! `cuMemFree_v2` implicitly synchronizes the device. The native MTP draft and
//! teacher modules allocate and drop short-lived buffers per operation, so each
//! drop stalls the host. Unless `MESH_SPECIALIZE_DEVICE_POOL=off`, a dropped buffer
//! is parked here and handed back to the next request of the same byte size.
//!
//! Reuse is stream-ordered only for work on the legacy default stream, which is
//! where every per-op module launches. Work on non-blocking streams (graphs,
//! explicit-stream leases) uses persistent arenas, not pooled per-op buffers.
//! Default since 2026-10-12: token-identical prefill/decode/chunked/MTP4 and
//! clean memcheck/synccheck/racecheck (KNOWLEDGE/evidence/device-pool-default-20261012).

use anyhow::{Result, anyhow};
use std::cell::RefCell;

pub(super) fn check_transfer_range(
    allocation_bytes: usize,
    offset: usize,
    transfer_bytes: usize,
    operation: &str,
) -> Result<usize> {
    let end = offset.checked_add(transfer_bytes).ok_or_else(|| {
        anyhow!("CUDA {operation} offset {offset} plus length {transfer_bytes} overflows usize")
    })?;
    if offset > allocation_bytes || end > allocation_bytes {
        return Err(anyhow!(
            "CUDA {operation} range offset {offset} length {transfer_bytes} exceeds allocation size {allocation_bytes}"
        ));
    }
    Ok(end)
}

pub(super) fn checked_device_pointer_offset(
    pointer: PooledPointer,
    offset: usize,
    operation: &str,
) -> Result<PooledPointer> {
    let offset = u64::try_from(offset)
        .map_err(|_| anyhow!("CUDA {operation} offset exceeds the device pointer range"))?;
    pointer
        .checked_add(offset)
        .ok_or_else(|| anyhow!("CUDA {operation} device pointer plus offset overflows u64"))
}

/// `MESH_SPECIALIZE_ALLOC_TRACE=<min_bytes>:<path>` appends every device allocation request of
/// at least that size, with a backtrace, to `path`, to attribute peak-memory growth.
fn trace_large_allocation(bytes: usize) {
    static TRACE: std::sync::OnceLock<Option<(usize, String)>> = std::sync::OnceLock::new();
    let trace = TRACE.get_or_init(|| {
        let value = std::env::var("MESH_SPECIALIZE_ALLOC_TRACE").ok()?;
        let (minimum, path) = value.split_once(':')?;
        Some((minimum.parse().ok()?, path.to_owned()))
    });
    let Some((minimum, path)) = trace else { return };
    if bytes < *minimum {
        return;
    }
    let backtrace = std::backtrace::Backtrace::force_capture();
    let record = format!("=== device allocation {bytes} bytes\n{backtrace}\n");
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| std::io::Write::write_all(&mut file, record.as_bytes()));
    if let Err(error) = written {
        tracing::warn!(%error, "failed to append device allocation trace");
    }
}

/// Device pointer type shared with `driver.rs`.
pub(super) type PooledPointer = u64;

/// Upper bound on bytes parked in the pool; larger frees go to the driver.
const DEFAULT_CAP_BYTES: usize = 1 << 30;

/// Largest single allocation the pool parks.
const MAX_PARKED_BYTES: usize = 64 << 20;

pub(super) struct DevicePool {
    enabled: bool,
    cap_bytes: usize,
    state: RefCell<PoolState>,
}

#[derive(Default)]
struct PoolState {
    parked_bytes: usize,
    free: Vec<(usize, PooledPointer)>,
    hits: u64,
    misses: u64,
}

impl DevicePool {
    pub(super) fn from_env() -> Self {
        let enabled = std::env::var("MESH_SPECIALIZE_DEVICE_POOL")
            .map(|value| value != "off")
            .unwrap_or(true);
        Self {
            enabled,
            cap_bytes: DEFAULT_CAP_BYTES,
            state: RefCell::new(PoolState::default()),
        }
    }

    /// Takes a parked allocation of exactly `bytes`, if one exists.
    pub(super) fn take(&self, bytes: usize) -> Option<PooledPointer> {
        trace_large_allocation(bytes);
        if !self.enabled {
            return None;
        }
        let mut state = self.state.borrow_mut();
        match state.free.iter().rposition(|(size, _)| *size == bytes) {
            Some(index) => {
                let (_, pointer) = state.free.swap_remove(index);
                state.parked_bytes -= bytes;
                state.hits += 1;
                Some(pointer)
            }
            None => {
                state.misses += 1;
                None
            }
        }
    }

    /// Parks an allocation. Returns `false` when the caller must free it.
    pub(super) fn park(&self, bytes: usize, pointer: PooledPointer) -> bool {
        // Large one-shot prefill buffers would fill the cap with sizes rounds never
        // reuse, forcing every later per-op drop back to a synchronizing free.
        if !self.enabled || bytes > MAX_PARKED_BYTES {
            return false;
        }
        let mut state = self.state.borrow_mut();
        if state.parked_bytes + bytes > self.cap_bytes {
            return false;
        }
        state.parked_bytes += bytes;
        state.free.push((bytes, pointer));
        true
    }

    /// Removes every parked allocation so the owner can free it.
    pub(super) fn drain(&self) -> Vec<(usize, PooledPointer)> {
        let mut state = self.state.borrow_mut();
        state.parked_bytes = 0;
        std::mem::take(&mut state.free)
    }

    /// Returns `(hits, misses)` since context creation.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn counters(&self) -> (u64, u64) {
        let state = self.state.borrow();
        (state.hits, state.misses)
    }
}

impl super::Context {
    /// Synchronizes only when dropped buffers would be returned to the driver.
    ///
    /// Per-op modules synchronized before dropping their scratch buffers so
    /// `cuMemFree_v2` never raced in-flight kernels. With the pool enabled a
    /// dropped buffer is parked and reused in legacy-stream order, so the
    /// host wait is unnecessary; downloads still synchronize on their own.
    pub(crate) fn synchronize_unless_pooled(&self) -> Result<()> {
        if self.pool.enabled {
            return Ok(());
        }
        self.synchronize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enabled_pool(cap_bytes: usize) -> DevicePool {
        DevicePool {
            enabled: true,
            cap_bytes,
            state: RefCell::new(PoolState::default()),
        }
    }

    #[test]
    fn park_take_and_drain_keep_one_physical_lifetime() {
        use crate::kernels::driver_lifecycle::{Observer, Ownership, ResourceKind};
        let observer = Observer::default();
        let owner = Ownership::acquired_context(observer.clone());
        let pool = enabled_pool(300);
        owner.acquired_buffer(16);
        assert!(pool.park(100, 16));
        assert_eq!(pool.take(100), Some(16));
        assert!(pool.park(100, 16));
        let parked = observer.snapshot().unwrap();
        assert_eq!(parked.counts(ResourceKind::Buffer).acquired, 1);
        assert_eq!(parked.counts(ResourceKind::Buffer).released, 0);
        for (_, pointer) in pool.drain() {
            owner.freed_buffer(pointer, 0);
        }
        owner.destroyed_context(0);
        assert!(
            observer
                .snapshot()
                .unwrap()
                .releases_balanced(&[ResourceKind::Buffer, ResourceKind::Context,])
        );
    }

    #[test]
    fn reuses_only_exact_sizes_and_respects_cap() {
        let pool = enabled_pool(300);
        assert!(pool.park(100, 0x1000));
        assert!(pool.park(200, 0x2000));
        assert!(!pool.park(1, 0x3000));
        assert_eq!(pool.take(150), None);
        assert_eq!(pool.take(200), Some(0x2000));
        assert_eq!(pool.take(200), None);
        assert_eq!(pool.counters(), (1, 2));
        assert_eq!(pool.drain(), vec![(100, 0x1000)]);
        assert!(pool.park(300, 0x4000));
    }

    #[test]
    fn never_parks_oversized_allocations() {
        let pool = enabled_pool(DEFAULT_CAP_BYTES);
        assert!(!pool.park(MAX_PARKED_BYTES + 1, 0x1000));
        assert!(pool.park(MAX_PARKED_BYTES, 0x2000));
    }

    #[test]
    fn disabled_pool_never_parks() {
        let pool = DevicePool {
            enabled: false,
            cap_bytes: DEFAULT_CAP_BYTES,
            state: RefCell::new(PoolState::default()),
        };
        assert!(!pool.park(64, 0x1000));
        assert_eq!(pool.take(64), None);
    }
}
