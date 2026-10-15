use super::PendingOutputs;
use anyhow::{Result, bail};
use std::{cell::RefCell, rc::Rc};

struct Outputs(Rc<RefCell<Vec<&'static str>>>);

impl Drop for Outputs {
    fn drop(&mut self) {
        self.0.borrow_mut().push("outputs");
    }
}

#[test]
fn failed_submission_drains_before_output_release() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let submit = || -> Result<()> {
        let _pending = PendingOutputs::new(Outputs(Rc::clone(&events)), || {
            events.borrow_mut().push("drain");
            Ok(())
        });
        bail!("submission failed")
    };

    let result = submit();

    assert!(result.is_err());
    assert_eq!(*events.borrow(), ["drain", "outputs"]);
}

#[test]
fn submission_unwind_drains_before_output_release() {
    let events = Rc::new(RefCell::new(Vec::new()));

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _pending = PendingOutputs::new(Outputs(Rc::clone(&events)), || {
            events.borrow_mut().push("drain");
            Ok(())
        });
        panic!("submission panicked");
    }));

    assert!(result.is_err());
    assert_eq!(*events.borrow(), ["drain", "outputs"]);
}

#[test]
fn successful_submission_preserves_the_existing_completion_boundary() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let pending = PendingOutputs::new(Outputs(Rc::clone(&events)), || {
        events.borrow_mut().push("drain");
        Ok(())
    });

    let outputs = pending.commit();

    assert!(events.borrow().is_empty());
    drop(outputs);
    assert_eq!(*events.borrow(), ["outputs"]);
}

#[test]
fn drain_failure_terminates_without_releasing_outputs() {
    let status = fatal_child("error");

    assert_eq!(status.code(), Some(70));
}

#[test]
fn drain_panic_terminates_without_releasing_outputs() {
    let status = fatal_child("panic");

    assert_eq!(status.code(), Some(70));
}

fn fatal_child(mode: &str) -> std::process::ExitStatus {
    let (_, module) = module_path!().split_once("::").unwrap();
    std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("{module}::fatal_child_entry")])
        .env("MESH_SPECIALIZE_Q8_PAIR_FATAL_TEST", mode)
        .status()
        .unwrap()
}

struct FatalOutputs;

impl Drop for FatalOutputs {
    fn drop(&mut self) {
        std::process::exit(71);
    }
}

#[test]
fn fatal_child_entry() {
    let Ok(mode) = std::env::var("MESH_SPECIALIZE_Q8_PAIR_FATAL_TEST") else {
        return;
    };
    let _pending = PendingOutputs::new(FatalOutputs, || match mode.as_str() {
        "error" => bail!("drain failed"),
        "panic" => panic!("drain panicked"),
        _ => panic!("unknown fatal fixture"),
    });
}
