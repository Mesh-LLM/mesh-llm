//! Request-local eager launch evidence. Graph profiles are rejected by its caller.
use std::cell::RefCell;

thread_local! {
    static TRACE: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

pub(in crate::kernels::cuda) struct Capture;

impl Capture {
    pub(in crate::kernels::cuda) fn begin() -> anyhow::Result<Self> {
        TRACE.with(|trace| {
            let mut trace = trace.borrow_mut();
            anyhow::ensure!(trace.is_none(), "nested boundary launch capture");
            *trace = Some(Vec::new());
            Ok(Self)
        })
    }

    pub(in crate::kernels::cuda) fn take(&self) -> Vec<String> {
        TRACE.with(|trace| trace.borrow_mut().take().unwrap_or_default())
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        TRACE.with(|trace| {
            trace.borrow_mut().take();
        });
    }
}

pub(in crate::kernels::cuda) fn launched(name: &str) {
    TRACE.with(|trace| {
        if let Some(entries) = trace.borrow_mut().as_mut() {
            entries.push(name.to_owned());
        }
    });
}

pub(in crate::kernels::cuda) fn count() -> Option<usize> {
    TRACE.with(|trace| trace.borrow().as_ref().map(Vec::len))
}
