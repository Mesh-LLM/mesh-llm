use super::PendingRows;
use anyhow::Result;
use std::{fmt, process};

const CHILD: &str = "MESH_SPECIALIZE_TEST_NORM_DRAIN_CHILD";

#[derive(Clone, Copy)]
enum Failure {
    Error,
    Panic,
    CleanupPanic,
    HostileError,
    HostilePanic,
}

struct ExitOnRelease;

impl Drop for ExitOnRelease {
    fn drop(&mut self) {
        process::exit(71);
    }
}

#[derive(Debug)]
struct HostileError;

impl fmt::Display for HostileError {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        panic!("drain error formatting must not run");
    }
}

impl std::error::Error for HostileError {}

impl Drop for HostileError {
    fn drop(&mut self) {
        process::exit(71);
    }
}

struct PanicOnCleanup;

impl Drop for PanicOnCleanup {
    fn drop(&mut self) {
        panic!("injected context restoration diagnostic panic");
    }
}

fn drain(owner: &(Failure, &ExitOnRelease)) -> Result<()> {
    match owner.0 {
        Failure::Error => anyhow::bail!("injected drain failure"),
        Failure::Panic => panic!("injected drain panic"),
        Failure::CleanupPanic => {
            let _restore = PanicOnCleanup;
            Ok(())
        }
        Failure::HostileError => Err(anyhow::Error::new(HostileError)),
        Failure::HostilePanic => std::panic::panic_any(ExitOnRelease),
    }
}

fn child(failure: Failure, action: &str) {
    let _host_ids = ExitOnRelease;
    let source = ExitOnRelease;
    let storage = std::array::from_fn::<_, 4, _>(|_| ExitOnRelease);
    let queued = PendingRows::new((failure, &source), drain, storage);
    match action {
        "drop" => drop(queued),
        "complete" => drop(queued.complete()),
        "consumer-unwind" => {
            let _queued = queued;
            panic!("injected consumer unwind");
        }
        "submission-error" => {
            let result = queued.submit(|_| anyhow::bail!("injected upload failure"));
            drop(result);
        }
        "submission-unwind" => {
            let result = queued.submit(|_| panic!("injected upload unwind"));
            drop(result);
        }
        _ => panic!("unknown child action"),
    }
    panic!("failed drain unexpectedly returned");
}

fn assert_fatal_exit(test_name: &str, failure: Failure) {
    if let Ok(action) = std::env::var(CHILD) {
        child(failure, &action);
    }
    let executable = std::env::current_exe().unwrap();
    let module = module_path!().split_once("::").unwrap().1;
    let test = format!("{module}::{test_name}");

    for action in [
        "drop",
        "complete",
        "consumer-unwind",
        "submission-error",
        "submission-unwind",
    ] {
        let output = process::Command::new(&executable)
            .args(["--exact", &test, "--nocapture", "--test-threads=1"])
            .env(CHILD, action)
            .output()
            .unwrap();

        assert_eq!(
            output.status.code(),
            Some(70),
            "action={action}; stdout={}; stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

#[test]
fn exits_before_releasing_storage_when_drain_fails() {
    assert_fatal_exit(
        "exits_before_releasing_storage_when_drain_fails",
        Failure::Error,
    );
}

#[test]
fn exits_before_releasing_storage_when_drain_panics() {
    assert_fatal_exit(
        "exits_before_releasing_storage_when_drain_panics",
        Failure::Panic,
    );
}

#[test]
fn exits_before_releasing_storage_when_context_cleanup_panics() {
    assert_fatal_exit(
        "exits_before_releasing_storage_when_context_cleanup_panics",
        Failure::CleanupPanic,
    );
}

#[test]
fn exits_without_formatting_or_dropping_error_when_drain_fails() {
    assert_fatal_exit(
        "exits_without_formatting_or_dropping_error_when_drain_fails",
        Failure::HostileError,
    );
}

#[test]
fn exits_without_dropping_payload_when_drain_panics() {
    assert_fatal_exit(
        "exits_without_dropping_payload_when_drain_panics",
        Failure::HostilePanic,
    );
}
