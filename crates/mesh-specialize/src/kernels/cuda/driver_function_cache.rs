//! Per-module memo of resolved kernel handles, so `Module::function` reaches
//! `cuModuleGetFunction` (and allocates the C name) once per entry name instead of
//! once per launch. A handle stays valid while its module is loaded; the module
//! owns this cache, so no entry outlives the code it names.

use super::CuFunction;
use anyhow::{Result, anyhow};
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, CString},
    rc::Rc,
};

/// A resolved handle and its owned C name.
type Resolved = (CuFunction, Rc<CStr>);

#[derive(Default)]
pub(super) struct FunctionCache(RefCell<HashMap<Box<str>, Resolved>>);

impl FunctionCache {
    /// The handle and C name for `name`, calling `resolve` only for a name not yet
    /// resolved. A hit neither allocates nor calls `resolve`; failures are not cached.
    pub(super) fn get_or_resolve(
        &self,
        name: &str,
        resolve: impl FnOnce(&CStr) -> Result<CuFunction>,
    ) -> Result<(CuFunction, Rc<CStr>)> {
        if let Some((raw, c_name)) = self.0.borrow().get(name) {
            return Ok((*raw, Rc::clone(c_name)));
        }
        let c_name = CString::new(name)
            .map_err(|error| anyhow!("CUDA function name contains an interior NUL: {error}"))?;
        let raw = resolve(&c_name)?;
        let c_name = Rc::<CStr>::from(c_name);
        self.0
            .borrow_mut()
            .insert(name.into(), (raw, Rc::clone(&c_name)));
        Ok((raw, c_name))
    }
}

#[cfg(test)]
mod tests {
    use super::FunctionCache;
    use std::cell::Cell;

    fn handle(id: usize) -> super::CuFunction {
        std::ptr::without_provenance_mut(id)
    }

    #[test]
    fn same_name_resolves_once_and_names_stay_distinct() {
        let cache = FunctionCache::default();
        let calls = Cell::new(0);
        let resolve = |id: usize| {
            let calls = &calls;
            move |name: &std::ffi::CStr| -> anyhow::Result<super::CuFunction> {
                calls.set(calls.get() + 1);
                assert!(!name.to_bytes().is_empty());
                Ok(handle(id))
            }
        };
        let (first, first_name) = cache.get_or_resolve("rms_norm", resolve(1)).unwrap();
        let (again, again_name) = cache.get_or_resolve("rms_norm", resolve(9)).unwrap();
        let (other, other_name) = cache.get_or_resolve("embed", resolve(2)).unwrap();
        assert_eq!((first, again, other), (handle(1), handle(1), handle(2)));
        assert_eq!(calls.get(), 2);
        assert!(std::rc::Rc::ptr_eq(&first_name, &again_name));
        assert_eq!(first_name.to_str().unwrap(), "rms_norm");
        assert_eq!(other_name.to_str().unwrap(), "embed");
    }

    #[test]
    fn failures_and_interior_nul_are_not_cached() {
        let cache = FunctionCache::default();
        assert!(
            cache
                .get_or_resolve("missing", |_| anyhow::bail!("no such function"))
                .is_err()
        );
        let (raw, _) = cache.get_or_resolve("missing", |_| Ok(handle(3))).unwrap();
        assert_eq!(raw, handle(3));
        assert!(
            cache
                .get_or_resolve("bad\0name", |_| Ok(handle(4)))
                .is_err()
        );
    }
}
