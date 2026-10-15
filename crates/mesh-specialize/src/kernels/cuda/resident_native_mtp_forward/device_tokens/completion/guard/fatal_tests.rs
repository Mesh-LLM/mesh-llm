use super::{ChainCompletion, drain_or_exit};
use anyhow::{Result, bail};
use std::{fmt, panic, process::Command};

const CASE_ENV: &str = "MESH_SPECIALIZE_CHAIN_COMPLETION_CASE";
const FAULT_ENV: &str = "MESH_SPECIALIZE_CHAIN_COMPLETION_FAULT";
const MARKER_ENV: &str = "MESH_SPECIALIZE_CHAIN_COMPLETION_MARKER";

#[test]
fn guard_failure_terminates_before_storage_release() {
    for fault in ["error", "panic", "error-payload", "panic-payload"] {
        let output = fatal_child("guard", fault);

        assert_eq!(output.status.code(), Some(70), "{fault}: {output:?}");
    }
}

#[test]
fn guard_failure_during_unwind_terminates_before_storage_release() {
    for fault in ["error", "panic", "error-payload", "panic-payload"] {
        let output = fatal_child("unwind", fault);

        assert_eq!(output.status.code(), Some(70), "{fault}: {output:?}");
    }
}

#[test]
fn context_failure_terminates_before_return_or_storage_release() {
    for fault in ["error", "panic", "error-payload", "panic-payload"] {
        let output = fatal_child("context", fault);

        assert_eq!(output.status.code(), Some(70), "{fault}: {output:?}");
    }
}

#[test]
fn context_failure_during_unwind_terminates_before_storage_release() {
    for fault in ["error", "panic", "error-payload", "panic-payload"] {
        let output = fatal_child("context-unwind", fault);

        assert_eq!(output.status.code(), Some(70), "{fault}: {output:?}");
    }
}

#[test]
#[cfg(unix)]
fn fatal_panic_hooks_cannot_resume_storage_cleanup() {
    for case in ["guard", "context"] {
        for fault in ["panicking-hook", "aborting-hook"] {
            let output = fatal_child(case, fault);

            assert!(!output.status.success(), "{case}/{fault}: {output:?}");
            assert_eq!(output.status.code(), None, "{case}/{fault}: {output:?}");
        }
    }
}

fn fatal_child(case: &str, fault: &str) -> std::process::Output {
    let directory = tempfile::tempdir().unwrap();
    let marker = directory.path().join("drain-entered");
    let (_, module) = module_path!().split_once("::").unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            &format!("{module}::fatal_child_entry"),
            "--ignored",
            "--test-threads=1",
        ])
        .env(CASE_ENV, case)
        .env(FAULT_ENV, fault)
        .env(MARKER_ENV, &marker)
        .current_dir(directory.path())
        .output()
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(marker).unwrap(),
        format!("{case}/{fault}"),
        "child did not execute the selected drain: {output:?}"
    );
    output
}

struct FatalStorage;

impl Drop for FatalStorage {
    fn drop(&mut self) {
        std::process::exit(71);
    }
}

struct ContextDrainOnDrop<'a>(&'a dyn Fn() -> Result<()>);

impl Drop for ContextDrainOnDrop<'_> {
    fn drop(&mut self) {
        drain_or_exit(self.0);
    }
}

struct FatalDiagnostic;

impl fmt::Debug for FatalDiagnostic {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        std::process::exit(72);
    }
}

impl fmt::Display for FatalDiagnostic {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        std::process::exit(72);
    }
}

impl std::error::Error for FatalDiagnostic {}

impl Drop for FatalDiagnostic {
    fn drop(&mut self) {
        std::process::exit(73);
    }
}

#[test]
#[ignore = "subprocess fixture selected by the completion failure tests"]
fn fatal_child_entry() {
    let case = std::env::var(CASE_ENV).unwrap();
    let fault = std::env::var(FAULT_ENV).unwrap();
    let marker = std::env::var_os(MARKER_ENV).unwrap();
    match fault.as_str() {
        "panicking-hook" => panic::set_hook(Box::new(|_| panic!("panic hook failed"))),
        "aborting-hook" => panic::set_hook(Box::new(|_| std::process::abort())),
        "error" | "panic" | "error-payload" | "panic-payload" => {}
        _ => panic!("unknown fault fixture"),
    }
    let _storage = FatalStorage;
    let drain = || -> Result<()> {
        std::fs::write(&marker, format!("{case}/{fault}")).unwrap();
        match fault.as_str() {
            "error" => bail!("context completion failed"),
            "error-payload" => Err(anyhow::Error::new(FatalDiagnostic)),
            "panic-payload" => panic::panic_any(FatalStorage),
            "panic" | "panicking-hook" | "aborting-hook" => panic!("drain panicked"),
            _ => panic!("unknown fault fixture"),
        }
    };
    match case.as_str() {
        "guard" => drop(ChainCompletion::new(drain)),
        "unwind" => {
            let _completion = ChainCompletion::new(drain);
            panic!("request panicked");
        }
        "context" => drain_or_exit(drain),
        "context-unwind" => {
            let _completion = ContextDrainOnDrop(&drain);
            panic!("request panicked");
        }
        _ => panic!("unknown completion fixture"),
    }
}
