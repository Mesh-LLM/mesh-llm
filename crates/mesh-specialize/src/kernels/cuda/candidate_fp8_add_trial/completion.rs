use anyhow::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Completion<Drain: Fn() -> Result<()>> {
    drain: Drain,
    armed: bool,
}

impl<Drain: Fn() -> Result<()>> Drop for Completion<Drain> {
    fn drop(&mut self) {
        if self.armed {
            match catch_unwind(AssertUnwindSafe(&self.drain)) {
                Ok(Ok(())) => {}
                Ok(Err(_)) | Err(_) => std::process::exit(70),
            }
        }
    }
}

pub(super) struct Pending<Storage, Drain: Fn() -> Result<()>> {
    completion: Completion<Drain>,
    storage: Storage,
}

impl<Storage, Drain: Fn() -> Result<()>> Pending<Storage, Drain> {
    pub(super) fn new(storage: Storage, drain: Drain) -> Self {
        Self {
            completion: Completion { drain, armed: true },
            storage,
        }
    }

    pub(super) fn storage(&self) -> &Storage {
        &self.storage
    }

    pub(super) fn storage_mut(&mut self) -> &mut Storage {
        &mut self.storage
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
