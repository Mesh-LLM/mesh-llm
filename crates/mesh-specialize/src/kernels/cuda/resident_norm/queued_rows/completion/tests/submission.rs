use super::{PendingRows, Storage, drain};
use anyhow::Result;
use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct HostIds<'events> {
    events: &'events RefCell<Vec<&'static str>>,
    bytes: Vec<u8>,
}

impl Drop for HostIds<'_> {
    fn drop(&mut self) {
        self.events.borrow_mut().push("host release");
    }
}

#[test]
fn retains_all_storage_when_submission_succeeds() {
    let events = RefCell::new(Vec::new());
    let storage = std::array::from_fn::<_, 4, _>(|_| Storage(&events));
    let pending = PendingRows::new(&events, drain, storage);

    let queued = pending
        .submit(|pending| {
            assert!(std::ptr::eq(*pending.owner(), &events));
            assert_eq!(pending.storage().len(), 4);
            events.borrow_mut().push("upload");
            Ok(())
        })
        .unwrap();

    assert_eq!(*events.borrow(), ["upload"]);
    drop(queued);
    assert_eq!(
        *events.borrow(),
        [
            "upload", "drain", "release", "release", "release", "release"
        ]
    );
}

#[test]
fn drains_before_device_and_host_release_when_upload_returns_error() {
    let events = RefCell::new(Vec::new());
    let enqueue = || -> Result<()> {
        let ids = HostIds {
            events: &events,
            bytes: vec![0, 0, 0, 0],
        };
        let storage = std::array::from_fn::<_, 4, _>(|_| Storage(&events));
        let _queued = PendingRows::new(&events, drain, storage).submit(|pending| {
            assert_eq!(pending.storage().len(), 4);
            assert_eq!(ids.bytes.len(), 4);
            events.borrow_mut().push("upload");
            anyhow::bail!("injected partial upload failure")
        })?;
        Ok(())
    };

    let result = enqueue();

    assert!(result.is_err());
    assert_eq!(
        *events.borrow(),
        [
            "upload",
            "drain",
            "release",
            "release",
            "release",
            "release",
            "host release",
        ]
    );
}

#[test]
fn drains_before_device_and_host_release_when_upload_panics() {
    let events = RefCell::new(Vec::new());

    let result = catch_unwind(AssertUnwindSafe(|| {
        let ids = HostIds {
            events: &events,
            bytes: vec![0, 0, 0, 0],
        };
        let storage = std::array::from_fn::<_, 4, _>(|_| Storage(&events));
        PendingRows::new(&events, drain, storage).submit(|pending| {
            assert_eq!(pending.storage().len(), 4);
            assert_eq!(ids.bytes.len(), 4);
            events.borrow_mut().push("upload");
            panic!("injected upload unwind");
        })
    }));

    assert!(result.is_err());
    assert_eq!(
        *events.borrow(),
        [
            "upload",
            "drain",
            "release",
            "release",
            "release",
            "release",
            "host release",
        ]
    );
}
