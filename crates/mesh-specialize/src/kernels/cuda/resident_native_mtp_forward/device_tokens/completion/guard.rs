use anyhow::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};

pub(crate) struct ChainCompletion<F: FnOnce() -> Result<()>> {
    drain: Option<F>,
}

impl<F: FnOnce() -> Result<()>> ChainCompletion<F> {
    pub(crate) fn new(drain: F) -> Self {
        Self { drain: Some(drain) }
    }

    pub(crate) fn complete(mut self) {
        self.drain = None;
    }
}

impl<F: FnOnce() -> Result<()>> Drop for ChainCompletion<F> {
    fn drop(&mut self) {
        if let Some(drain) = self.drain.take() {
            drain_or_exit(drain);
        }
    }
}

pub(super) fn drain_or_exit(drain: impl FnOnce() -> Result<()>) {
    match catch_unwind(AssertUnwindSafe(drain)) {
        Ok(Ok(())) => {}
        Ok(Err(_)) | Err(_) => std::process::exit(70),
    }
}

#[cfg(test)]
#[path = "guard/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "guard/fatal_tests.rs"]
mod fatal_tests;
