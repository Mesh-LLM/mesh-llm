//! Per-module cache of each function's block-thread limit, so per-launch
//! `max_threads_per_block` checks reach the driver once per function, not once
//! per launch with all four `cuFuncGetAttribute` queries of `resources`.

use super::{CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CuFunction, Function};
use anyhow::Result;
use std::{cell::RefCell, ffi::c_int};

/// Functions resolved from one module, by handle, with their block-thread limit.
/// The module owns this cache, so no entry outlives the code it describes, and
/// it holds at most one entry per distinct entry name (the module's function
/// cache returns one handle per name).
#[derive(Default)]
pub(super) struct MaxThreadsCache(RefCell<Vec<(CuFunction, c_int)>>);

impl MaxThreadsCache {
    fn get(&self, raw: CuFunction) -> Option<c_int> {
        self.0
            .borrow()
            .iter()
            .find_map(|(cached, limit)| (*cached == raw).then_some(*limit))
    }

    fn insert(&self, raw: CuFunction, limit: c_int) {
        self.0.borrow_mut().push((raw, limit));
    }
}

impl Function<'_, '_> {
    /// `max_threads_per_block` of [`Function::resources`], queried on the first
    /// call for this module function and served from its module afterwards.
    pub(in super::super) fn max_threads_per_block(&self) -> Result<c_int> {
        let cache = &self.module.max_threads;
        if let Some(limit) = cache.get(self.raw) {
            return Ok(limit);
        }
        let limit = self.attribute(
            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            "maximum threads per block",
        )?;
        cache.insert(self.raw, limit);
        Ok(limit)
    }
}

#[cfg(test)]
mod tests {
    use super::MaxThreadsCache;

    #[test]
    fn limits_are_keyed_by_function_handle() {
        let cache = MaxThreadsCache::default();
        let (a, b) = (
            std::ptr::without_provenance_mut(0x10),
            std::ptr::without_provenance_mut(0x20),
        );
        assert_eq!(cache.get(a), None);
        cache.insert(a, 256);
        cache.insert(b, 1024);
        assert_eq!((cache.get(a), cache.get(b)), (Some(256), Some(1024)));
    }
}
