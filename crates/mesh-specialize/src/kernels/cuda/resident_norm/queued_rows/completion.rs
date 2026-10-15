//! Completion-before-release ownership, independent of CUDA and tracing.

use anyhow::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Completion<Owner> {
    owner: Owner,
    drain: fn(&Owner) -> Result<()>,
}

impl<Owner> Drop for Completion<Owner> {
    fn drop(&mut self) {
        // A caught panic never resumes execution with possibly damaged owner state.
        // Match without dropping or formatting either failure payload before exit.
        match catch_unwind(AssertUnwindSafe(|| (self.drain)(&self.owner))) {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => std::process::exit(70),
        }
    }
}

#[must_use = "retain pending storage until its consumers have finished"]
pub(super) struct PendingRows<Owner, Storage> {
    // Fields drop in declaration order; completion must precede every device owner.
    completion: Completion<Owner>,
    storage: Storage,
}

impl<Owner, Storage> PendingRows<Owner, Storage> {
    pub(super) const fn new(
        owner: Owner,
        drain: fn(&Owner) -> Result<()>,
        storage: Storage,
    ) -> Self {
        Self {
            completion: Completion { owner, drain },
            storage,
        }
    }

    /// Run submission only with ownership armed, including partial-submit failures.
    pub(super) fn submit(self, submit: impl FnOnce(&Self) -> Result<()>) -> Result<Self> {
        submit(&self)?;
        Ok(self)
    }

    pub(super) const fn owner(&self) -> &Owner {
        &self.completion.owner
    }

    pub(super) const fn storage(&self) -> &Storage {
        &self.storage
    }

    pub(super) fn complete(self) -> Storage {
        let Self {
            completion,
            storage,
        } = self;
        drop(completion);
        storage
    }
}

#[cfg(test)]
#[path = "completion/tests.rs"]
mod tests;
