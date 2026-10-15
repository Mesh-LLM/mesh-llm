use anyhow::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Completion<D: Fn() -> Result<()>> {
    drain: D,
    armed: bool,
}

impl<D: Fn() -> Result<()>> Drop for Completion<D> {
    fn drop(&mut self) {
        if self.armed {
            match catch_unwind(AssertUnwindSafe(|| (self.drain)())) {
                Ok(Ok(())) => {}
                Ok(Err(_)) | Err(_) => std::process::exit(70),
            }
        }
    }
}

pub(super) struct PendingOutputs<T, D: Fn() -> Result<()>> {
    // Completion runs before output destructors on every unsuccessful submission.
    completion: Completion<D>,
    outputs: T,
}

impl<T, D: Fn() -> Result<()>> PendingOutputs<T, D> {
    pub(super) fn new(outputs: T, drain: D) -> Self {
        Self {
            completion: Completion { drain, armed: true },
            outputs,
        }
    }

    pub(super) fn commit(self) -> T {
        let Self {
            mut completion,
            outputs,
        } = self;
        completion.armed = false;
        outputs
    }
}

#[cfg(test)]
#[path = "completion/tests.rs"]
mod tests;
