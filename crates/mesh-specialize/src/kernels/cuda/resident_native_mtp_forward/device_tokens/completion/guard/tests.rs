use super::{ChainCompletion, drain_or_exit};
use anyhow::{Result, bail};
use std::{cell::RefCell, rc::Rc};

struct Storage(Rc<RefCell<Vec<&'static str>>>);

impl Drop for Storage {
    fn drop(&mut self) {
        self.0.borrow_mut().push("release");
    }
}

#[test]
fn scratch_is_retained_until_error_drain_or_successful_readback() {
    for success in [true, false] {
        let events = Rc::new(RefCell::new(Vec::new()));
        let storage = Storage(Rc::clone(&events));
        let completion = ChainCompletion::new(|| {
            events.borrow_mut().push("context drain");
            Ok(())
        });

        if success {
            events.borrow_mut().push("validated readback");
            completion.complete();
        } else {
            drop(completion);
        }
        drop(storage);

        let expected = if success {
            "validated readback"
        } else {
            "context drain"
        };
        assert_eq!(*events.borrow(), [expected, "release"]);
    }
}

#[test]
fn unwinding_drains_before_recursive_scratch_is_released() {
    let events = Rc::new(RefCell::new(Vec::new()));

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _scratch = Storage(Rc::clone(&events));
        let _completion = ChainCompletion::new(|| {
            events.borrow_mut().push("context drain");
            Ok(())
        });
        panic!("recursive failure");
    }));

    assert!(result.is_err());
    assert_eq!(*events.borrow(), ["context drain", "release"]);
}

#[test]
fn request_error_is_preserved_after_scratch_completion() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let request = || -> Result<()> {
        let _scratch = Storage(Rc::clone(&events));
        let _completion = ChainCompletion::new(|| {
            events.borrow_mut().push("context drain");
            Ok(())
        });
        bail!("request failed")
    };

    let result = request();

    assert_eq!(result.unwrap_err().to_string(), "request failed");
    assert_eq!(*events.borrow(), ["context drain", "release"]);
}

#[test]
fn absent_drain_allows_storage_release() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let storage = Storage(Rc::clone(&events));
    let completion = ChainCompletion::<fn() -> Result<()>> { drain: None };

    drop(completion);
    drop(storage);

    assert_eq!(*events.borrow(), ["release"]);
}

#[test]
fn completed_guard_skips_drain_and_releases_captures() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let captured = Storage(Rc::clone(&events));
    let completion = ChainCompletion::new(move || {
        drop(captured);
        panic!("completed guard must not drain");
    });

    completion.complete();

    assert_eq!(*events.borrow(), ["release"]);
}

#[test]
fn completion_boundary_returns_only_after_successful_callback() {
    let events = RefCell::new(Vec::new());

    drain_or_exit(|| {
        events.borrow_mut().push("context drain");
        Ok(())
    });
    events.borrow_mut().push("returned");

    assert_eq!(*events.borrow(), ["context drain", "returned"]);
}
