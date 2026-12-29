//! Shared backend-adjacent helpers that are still needed outside model serving.

use anyhow::Result;
use clap::ValueEnum;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum BinaryFlavor {
    Cpu,
    Cuda,
    Rocm,
    Vulkan,
    Metal,
}

impl BinaryFlavor {
    pub const ALL: [BinaryFlavor; 5] = [
        BinaryFlavor::Cpu,
        BinaryFlavor::Cuda,
        BinaryFlavor::Rocm,
        BinaryFlavor::Vulkan,
        BinaryFlavor::Metal,
    ];

    pub fn suffix(self) -> &'static str {
        match self {
            BinaryFlavor::Cpu => "cpu",
            BinaryFlavor::Cuda => "cuda",
            BinaryFlavor::Rocm => "rocm",
            BinaryFlavor::Vulkan => "vulkan",
            BinaryFlavor::Metal => "metal",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BinaryBackendDeviceProbe {
    pub path: PathBuf,
    pub flavor: Option<BinaryFlavor>,
    pub available_devices: Vec<String>,
}

static RUNTIME_SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

pub fn mark_runtime_shutting_down() {
    RUNTIME_SHUTTING_DOWN.store(true, Ordering::SeqCst);
}

pub fn runtime_shutting_down() -> bool {
    RUNTIME_SHUTTING_DOWN.load(Ordering::SeqCst)
}

pub fn clear_runtime_shutting_down() {
    RUNTIME_SHUTTING_DOWN.store(false, Ordering::SeqCst);
}

pub fn platform_bin_name(name: &str) -> String {
    #[cfg(windows)]
    {
        if Path::new(name)
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
        {
            name.to_string()
        } else {
            format!("{name}.exe")
        }
    }

    #[cfg(not(windows))]
    {
        name.to_string()
    }
}

pub fn backend_device_for_flavor(index: usize, binary_flavor: BinaryFlavor) -> Option<String> {
    match binary_flavor {
        BinaryFlavor::Cpu => None,
        BinaryFlavor::Cuda => Some(format!("CUDA{index}")),
        BinaryFlavor::Rocm => Some(format!("ROCm{index}")),
        BinaryFlavor::Vulkan => Some(format!("Vulkan{index}")),
        BinaryFlavor::Metal => Some(format!("MTL{index}")),
    }
}

pub fn resolve_requested_device_from_available(
    available: &[String],
    binary: &Path,
    requested: &str,
) -> Result<String> {
    if !available.is_empty() {
        if let Some(candidate) = available
            .iter()
            .find(|candidate| backend_device_names_match(candidate, requested))
        {
            return Ok(candidate.clone());
        }

        anyhow::bail!(
            "requested device {requested} is not supported by {}. Available devices: {}",
            binary.display(),
            available.join(", ")
        );
    }

    Ok(requested.to_string())
}

/// Matches backend device identifiers while treating ROCm and HIP prefixes as
/// aliases for the same numbered AMD device.
pub fn backend_device_names_match(left: &str, right: &str) -> bool {
    left.eq_ignore_ascii_case(right)
        || amd_backend_ordinal(left)
            .zip(amd_backend_ordinal(right))
            .is_some_and(|(left_ordinal, right_ordinal)| left_ordinal == right_ordinal)
}

fn amd_backend_ordinal(device: &str) -> Option<&str> {
    let ordinal = if device
        .get(..4)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("rocm"))
    {
        device.get(4..)?
    } else if device
        .get(..3)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("hip"))
    {
        device.get(3..)?
    } else {
        return None;
    };

    (!ordinal.is_empty() && ordinal.chars().all(|ch| ch.is_ascii_digit())).then_some(ordinal)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProcessSignal {
    Terminate,
    Kill,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SignalOutcome {
    Sent,
    // Only the non-Windows pid/name verification path constructs these.
    #[cfg_attr(windows, allow(dead_code))]
    AlreadyDead,
    #[cfg_attr(windows, allow(dead_code))]
    Skipped,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminationOutcome {
    NotRunning,
    /// The id now names another process, which was left alone.
    NotOurs,
    Graceful,
    Killed,
    Failed,
}

pub fn is_safe_kill_target(pid: u32) -> bool {
    pid > 1 && pid <= i32::MAX as u32
}

#[cfg(target_os = "linux")]
fn is_linux_zombie(pid: u32) -> bool {
    let Ok(content) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    let Some(rparen) = content.rfind(')') else {
        return false;
    };
    content[rparen + 1..]
        .trim_start()
        .starts_with(['Z', 'X', 'x'])
}

fn process_has_exited(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    if is_linux_zombie(pid) {
        return true;
    }
    crate::process::process_liveness(pid) == crate::process::Liveness::Dead
}

fn wait_for_process_exit(pid: u32) -> bool {
    if process_has_exited(pid) {
        return true;
    }
    for _ in 0..100 {
        std::thread::sleep(Duration::from_millis(50));
        if process_has_exited(pid) {
            return true;
        }
    }
    false
}

pub fn terminate_process_blocking(
    pid: u32,
    expected_comm: &str,
    expected_start_time: Option<i64>,
) -> TerminationOutcome {
    match send_signal_if_matches(
        pid,
        expected_comm,
        expected_start_time,
        ProcessSignal::Terminate,
    ) {
        SignalOutcome::Sent => {
            if wait_for_process_exit(pid) {
                return TerminationOutcome::Graceful;
            }
        }
        SignalOutcome::AlreadyDead => return TerminationOutcome::NotRunning,
        SignalOutcome::Skipped => return TerminationOutcome::NotOurs,
        // `taskkill` without `/F` asks a process to close its windows. A node
        // has one for that, but a console process usually has none, and Windows
        // refuses it ("can only be terminated forcefully"). Force it straight
        // away there rather than give up on a process that is still running.
        SignalOutcome::Failed if cfg!(windows) => {}
        SignalOutcome::Failed => return TerminationOutcome::Failed,
    }

    match send_signal_if_matches(pid, expected_comm, expected_start_time, ProcessSignal::Kill) {
        SignalOutcome::Sent => {
            if wait_for_process_exit(pid) {
                TerminationOutcome::Killed
            } else {
                tracing::warn!(pid, "process still alive 5s after forced kill");
                TerminationOutcome::Failed
            }
        }
        SignalOutcome::AlreadyDead => TerminationOutcome::Graceful,
        SignalOutcome::Skipped => TerminationOutcome::NotOurs,
        SignalOutcome::Failed => TerminationOutcome::Failed,
    }
}

fn send_signal_if_matches(
    pid: u32,
    expected_comm: &str,
    expected_start_time: Option<i64>,
    signal: ProcessSignal,
) -> SignalOutcome {
    if !is_safe_kill_target(pid) {
        tracing::error!("BUG: attempted to signal unsafe pid {pid} - refusing");
        return SignalOutcome::Failed;
    }

    // Only a process that is readable and different is someone else's; one
    // whose identity could not be read is a failure to stop, not a stale
    // record.
    match crate::process::pid_identity(pid, expected_comm, expected_start_time) {
        crate::process::PidIdentity::Recorded => {}
        crate::process::PidIdentity::Gone => return SignalOutcome::AlreadyDead,
        crate::process::PidIdentity::Other => {
            tracing::warn!("pid {pid} no longer matches {expected_comm}, skipping signal");
            return SignalOutcome::Skipped;
        }
        crate::process::PidIdentity::Unknown => {
            tracing::warn!("could not read what pid {pid} is, not signalling it");
            return SignalOutcome::Failed;
        }
    }

    #[cfg(unix)]
    unsafe {
        let ret = libc::kill(
            pid as libc::pid_t,
            match signal {
                ProcessSignal::Terminate => libc::SIGTERM,
                ProcessSignal::Kill => libc::SIGKILL,
            },
        );
        if ret == 0 {
            return SignalOutcome::Sent;
        }

        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            return SignalOutcome::AlreadyDead;
        }

        tracing::warn!(pid, error = %err, ?signal, "failed to signal process");
        SignalOutcome::Failed
    }

    #[cfg(windows)]
    {
        let pid_str = pid.to_string();
        let mut command = std::process::Command::new("taskkill");
        command.args(["/PID", &pid_str]);
        if signal == ProcessSignal::Kill {
            // Only here: a process asked to stop ends its children itself, and
            // `/T` would refuse it for one child without a window.
            command.args(["/T", "/F"]);
        }
        match command
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
        {
            Ok(status) if status.success() => SignalOutcome::Sent,
            Ok(status) => {
                tracing::warn!(pid, exit_code = status.code(), ?signal, "taskkill failed");
                SignalOutcome::Failed
            }
            Err(err) => {
                tracing::warn!(pid, error = %err, ?signal, "failed to run taskkill");
                SignalOutcome::Failed
            }
        }
    }
}

#[cfg(all(test, windows))]
mod termination_tests {
    use super::*;
    use std::process::{Child, Command, Stdio};

    // A windowless console process, as a node is.
    fn console_process() -> (Child, i64) {
        let child = Command::new("ping")
            .args(["-n", "30", "127.0.0.1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn ping");
        let started_at_unix = crate::process::process_started_at_unix(child.id())
            .expect("start time")
            .expect("ping is running");
        (child, started_at_unix)
    }

    #[test]
    fn a_console_process_that_refuses_taskkill_is_forced() {
        let (mut child, started_at_unix) = console_process();

        let outcome = terminate_process_blocking(child.id(), "PING", Some(started_at_unix));

        assert_eq!(outcome, TerminationOutcome::Killed);
        assert_eq!(
            crate::process::process_liveness(child.id()),
            crate::process::Liveness::Dead
        );
        assert!(!child.wait().expect("wait for ping").success());
    }

    #[test]
    fn a_live_process_with_another_start_time_is_left_alone() {
        let (mut child, started_at_unix) = console_process();

        let outcome = terminate_process_blocking(child.id(), "PING", Some(started_at_unix - 3600));

        assert_eq!(outcome, TerminationOutcome::NotOurs);
        assert!(child.try_wait().expect("try_wait").is_none());
        child.kill().expect("kill ping");
        let _ = child.wait();
    }
}

#[cfg(all(test, target_os = "linux"))]
mod linux_termination_tests {
    use super::*;
    use std::process::{Command, Stdio};

    #[test]
    fn unreaped_zombie_counts_as_exited_after_kill() {
        let mut child = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let pid = child.id();

        child.kill().expect("kill sleep");
        assert!(
            wait_for_process_exit(pid),
            "unreaped Linux zombie should count as exited"
        );
        let _ = child.wait();
    }

    #[test]
    fn terminate_process_blocking_completes_on_unreaped_child() {
        let mut child = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let pid = child.id();
        let started_at_unix = crate::process::process_started_at_unix(pid)
            .expect("start time")
            .expect("sleep is running");

        let outcome = terminate_process_blocking(pid, "sleep", Some(started_at_unix));

        assert_eq!(outcome, TerminationOutcome::Graceful);
        let _ = child.wait();
    }
}

#[cfg(test)]
mod backend_device_tests {
    use super::*;

    #[test]
    fn rocm_and_hip_device_names_are_numbered_aliases() {
        assert!(backend_device_names_match("ROCm0", "HIP0"));
        assert!(backend_device_names_match("hip12", "rocm12"));
        assert!(!backend_device_names_match("ROCm0", "HIP1"));
        assert!(!backend_device_names_match("HIPster", "ROCm0"));
    }

    #[test]
    fn requested_amd_alias_resolves_to_runtime_emitted_name() {
        let binary = Path::new("mesh-llm");

        assert_eq!(
            resolve_requested_device_from_available(&["ROCm0".into()], binary, "HIP0").unwrap(),
            "ROCm0"
        );
        assert_eq!(
            resolve_requested_device_from_available(&["HIP1".into()], binary, "ROCm1").unwrap(),
            "HIP1"
        );
    }
}
