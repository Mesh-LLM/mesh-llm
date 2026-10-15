use super::super::guarded_outputs::guarded_outputs;
use super::Pending;
use anyhow::{Result, bail};
use std::{cell::RefCell, process, rc::Rc};

struct Storage(Rc<RefCell<Vec<&'static str>>>);

impl Drop for Storage {
    fn drop(&mut self) {
        self.0.borrow_mut().push("storage");
    }
}

fn successful_drain(events: &Rc<RefCell<Vec<&'static str>>>) -> Result<()> {
    events.borrow_mut().push("drain");
    Ok(())
}

#[test]
fn in_place_guarded_outputs_keep_live_residual_and_one_guard() {
    let residual = [0x1234_u16, 0xabcd];
    let live = residual
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let (residual_bytes, output_bytes) = guarded_outputs(&residual, 0xdead, true);

    assert_eq!(residual_bytes.len(), residual.len() * 2 + 64);
    assert_eq!(&residual_bytes[..live.len()], live);
    assert_eq!(&residual_bytes[live.len()..], &[0xa5; 64]);
    assert_eq!(output_bytes, residual_bytes);
}

#[test]
fn out_of_place_guarded_bytes_poison_live_words_and_one_guard() {
    let poison = 0xdead_u16;
    let (residual_bytes, guarded) = guarded_outputs(&[0x1234, 0xabcd], poison, false);

    assert_eq!(guarded.len(), 2 * 2 + 64);
    assert_eq!(&guarded[..4], &[0xad, 0xde, 0xad, 0xde]);
    assert_eq!(&guarded[4..], &[0xa5; 64]);
    assert_eq!(residual_bytes.len(), 2 * 2 + 64);
    assert_eq!(&residual_bytes[..4], &[0x34, 0x12, 0xcd, 0xab]);
    assert_eq!(&residual_bytes[4..], &[0xa5; 64]);
}

#[test]
fn pending_error_drains_before_storage_release() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let submit = || -> Result<()> {
        let drain = Rc::clone(&events);
        let _pending = Pending::new(Storage(Rc::clone(&events)), move || {
            successful_drain(&drain)
        });
        bail!("upload failed")
    };
    assert!(submit().is_err());
    assert_eq!(*events.borrow(), ["drain", "storage"]);
}

#[test]
fn pending_unwind_drains_before_storage_release() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let drain = Rc::clone(&events);
        let _pending = Pending::new(Storage(Rc::clone(&events)), move || {
            successful_drain(&drain)
        });
        panic!("submission panic");
    }));
    assert!(result.is_err());
    assert_eq!(*events.borrow(), ["drain", "storage"]);
}

#[test]
fn successful_completion_drains_before_storage_release() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let drain = Rc::clone(&events);
    let pending = Pending::new(Storage(Rc::clone(&events)), move || {
        successful_drain(&drain)
    });
    drop(pending.complete());
    assert_eq!(*events.borrow(), ["drain", "storage"]);
}

struct TrackedValue {
    value: u8,
    events: Rc<RefCell<Vec<&'static str>>>,
}

impl Drop for TrackedValue {
    fn drop(&mut self) {
        self.events.borrow_mut().push("storage");
    }
}

#[test]
fn pending_storage_mutation_is_visible_until_completion_drains() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let drain = Rc::clone(&events);
    let mut pending = Pending::new(
        TrackedValue {
            value: 1,
            events: Rc::clone(&events),
        },
        move || successful_drain(&drain),
    );

    pending.storage_mut().value = 2;
    assert_eq!(pending.storage().value, 2);
    assert!(events.borrow().is_empty());
    let storage = pending.complete();

    assert_eq!(storage.value, 2);
    assert_eq!(*events.borrow(), ["drain"]);
    drop(storage);
    assert_eq!(*events.borrow(), ["drain", "storage"]);
}

fn fatal_child(mode: &str, action: &str) -> std::process::ExitStatus {
    let module = module_path!()
        .split_once("::")
        .map_or(module_path!(), |(_, tail)| tail);
    process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!("{module}::fatal_child_entry"),
            "--nocapture",
        ])
        .env("MESH_SPECIALIZE_FP8_ADD_FATAL", mode)
        .env("MESH_SPECIALIZE_FP8_ADD_ACTION", action)
        .status()
        .expect("spawn child test")
}

struct ExitOnDrop;

impl Drop for ExitOnDrop {
    fn drop(&mut self) {
        process::exit(71);
    }
}

fn fatal_drain(mode: &str) -> Result<()> {
    match mode {
        "error" => bail!("drain error"),
        "panic" => panic!("drain panic"),
        _ => Ok(()),
    }
}

#[test]
fn drain_error_exits_before_storage_drop() {
    assert_eq!(fatal_child("error", "drop").code(), Some(70));
}

#[test]
fn drain_panic_exits_before_storage_drop() {
    assert_eq!(fatal_child("panic", "drop").code(), Some(70));
}

#[test]
fn complete_drain_error_exits_before_storage_drop() {
    assert_eq!(fatal_child("error", "complete").code(), Some(70));
}

#[test]
fn complete_drain_panic_exits_before_storage_drop() {
    assert_eq!(fatal_child("panic", "complete").code(), Some(70));
}

#[test]
fn fatal_child_entry() {
    let Ok(mode) = std::env::var("MESH_SPECIALIZE_FP8_ADD_FATAL") else {
        return;
    };
    let pending = Pending::new(ExitOnDrop, move || fatal_drain(&mode));
    if std::env::var("MESH_SPECIALIZE_FP8_ADD_ACTION").as_deref() == Ok("complete") {
        drop(pending.complete());
    } else {
        drop(pending);
    }
}
