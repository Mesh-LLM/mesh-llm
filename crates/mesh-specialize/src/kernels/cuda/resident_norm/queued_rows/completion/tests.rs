use super::PendingRows;
use anyhow::Result;
use std::cell::RefCell;

#[path = "tests/fatal.rs"]
mod fatal;
#[path = "tests/submission.rs"]
mod submission;

struct Storage<'events>(&'events RefCell<Vec<&'static str>>);

impl Drop for Storage<'_> {
    fn drop(&mut self) {
        self.0.borrow_mut().push("release");
    }
}

fn drain(events: &&RefCell<Vec<&'static str>>) -> Result<()> {
    events.borrow_mut().push("drain");
    Ok(())
}

#[test]
fn drains_before_storage_release_when_dropped() {
    let events = RefCell::new(Vec::new());
    let queued = PendingRows::new(&events, drain, Storage(&events));

    drop(queued);

    assert_eq!(*events.borrow(), ["drain", "release"]);
}

#[test]
fn drains_before_returning_storage_when_completed() {
    let events = RefCell::new(Vec::new());
    let queued = PendingRows::new(&events, drain, Storage(&events));

    let storage = queued.complete();

    assert_eq!(*events.borrow(), ["drain"]);
    drop(storage);
}

#[test]
fn drains_before_storage_release_when_launch_returns_error() {
    let events = RefCell::new(Vec::new());
    let launch = || -> Result<()> {
        let _queued = PendingRows::new(&events, drain, Storage(&events));
        anyhow::bail!("injected launch failure")
    };

    let result = launch();

    assert!(result.is_err());
    assert_eq!(*events.borrow(), ["drain", "release"]);
}

#[test]
fn drains_before_storage_release_when_unwinding() {
    let events = RefCell::new(Vec::new());

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _queued = PendingRows::new(&events, drain, Storage(&events));
        panic!("injected consumer unwind");
    }));

    assert!(result.is_err());
    assert_eq!(*events.borrow(), ["drain", "release"]);
}

#[test]
fn retains_owner_when_draining_before_storage_release() {
    struct Owner<'events>(&'events RefCell<Vec<&'static str>>);
    impl Drop for Owner<'_> {
        fn drop(&mut self) {
            self.0.borrow_mut().push("owner release");
        }
    }
    let events = RefCell::new(Vec::new());
    let queued = PendingRows::new(
        Owner(&events),
        |owner| {
            owner.0.borrow_mut().push("drain");
            Ok(())
        },
        Storage(&events),
    );

    drop(queued);

    assert_eq!(*events.borrow(), ["drain", "owner release", "release"]);
}
