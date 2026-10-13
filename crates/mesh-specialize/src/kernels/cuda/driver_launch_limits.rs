//! Per-module cache of each function's block-thread limit, so per-launch
//! `max_threads_per_block` checks reach the driver once per function, not once
//! per launch with all four `cuFuncGetAttribute` queries of `resources`.

use super::{CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, Function};
use anyhow::Result;
use std::{
    cell::RefCell,
    ffi::{CString, c_int},
};

/// Functions resolved from one module, by entry name, with their block-thread
/// limit. The module owns this cache, so no entry outlives the code it describes,
/// and it holds at most one entry per distinct entry name.
#[derive(Default)]
pub(super) struct MaxThreadsCache(RefCell<Vec<(CString, c_int)>>);

impl Function<'_, '_> {
    /// `max_threads_per_block` of [`Function::resources`], queried on the first
    /// call for this module function and served from its module afterwards.
    pub(in super::super) fn max_threads_per_block(&self) -> Result<c_int> {
        let cache = &self.module.max_threads.0;
        if let Some((_, limit)) = cache.borrow().iter().find(|(name, _)| *name == self.name) {
            return Ok(*limit);
        }
        let limit = self.attribute(
            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            "maximum threads per block",
        )?;
        cache.borrow_mut().push((self.name.clone(), limit));
        Ok(limit)
    }
}
