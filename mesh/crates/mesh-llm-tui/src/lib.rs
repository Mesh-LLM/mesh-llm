#![forbid(unsafe_code)]

use std::{panic::PanicHookInfo, sync::Once, time::Duration};

pub mod output;
pub mod terminal_progress;

pub use output::*;

static PANIC_HOOK: Once = Once::new();

/// How Tokio reports that the system refused to poll its I/O driver.
const IO_DRIVER_POLL_FAILED: &str = "unexpected error when polling the I/O driver";

/// How long the reports of a failed I/O driver may take before the process ends
/// without them.
const ABORT_REPORT_LIMIT: Duration = Duration::from_secs(5);

pub fn install_terminal_panic_hook() {
    PANIC_HOOK.call_once(|| {
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let message = panic_message(info);
            let io_driver_failed = info
                .location()
                .is_some_and(|location| is_io_driver_failure(&message, location.file()));
            if io_driver_failed {
                abort_after(ABORT_REPORT_LIMIT);
            }
            output::force_restore_tui_after_panic();
            let _ = output::emit_fatal_panic(message.clone(), panic_context(info));
            previous_hook(info);
            if io_driver_failed {
                abort_without_io_driver(&message);
            }
        }));
    });
}

/// Whether a panic says that Tokio could not poll its I/O driver, whatever path
/// the build recorded in front of the crate directory.
///
/// The message matters too: a failed wake-up panics from the same file, in the
/// task that asked for it, and the driver goes on.
fn is_io_driver_failure(message: &str, file: &str) -> bool {
    message.starts_with(IO_DRIVER_POLL_FAILED) && is_tokio_io_driver(file)
}

fn is_tokio_io_driver(file: &str) -> bool {
    file.replace('\\', "/")
        .strip_suffix("/src/runtime/io/driver.rs")
        .and_then(|crate_dir| crate_dir.rsplit('/').next())
        .is_some_and(|name| name == "tokio" || name.starts_with("tokio-"))
}

/// Once polling its I/O driver has panicked, Tokio stops running tasks while the
/// process stays alive with its ports open, so nothing would restart the node.
/// Tokio aborts here itself, but only when built with debug assertions.
///
/// Not `exit`: it runs the exit handlers of the native libraries, which can
/// block while their other threads are busy.
fn abort_without_io_driver(error: &str) -> ! {
    let _ = output::emit_abort_reason(format!(
        "mesh-llm is stopping, the node cannot run without Tokio's I/O driver: {error}"
    ));
    std::process::abort()
}

/// Ends the process after `limit`, whatever the panicking thread is doing. Its
/// reports block for as long as nobody reads them, for example while text is
/// selected in a Windows console. When the thread that bounds them cannot start,
/// the process ends at once, without them.
fn abort_after(limit: Duration) {
    let watchdog = std::thread::Builder::new()
        .name("mesh-abort".to_string())
        .spawn(move || {
            std::thread::sleep(limit);
            std::process::abort()
        });
    if watchdog.is_err() {
        std::process::abort();
    }
}

fn panic_message(info: &PanicHookInfo<'_>) -> String {
    if let Some(message) = info.payload().downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = info.payload().downcast_ref::<String>() {
        message.clone()
    } else {
        "panic occurred".to_string()
    }
}

fn panic_context(info: &PanicHookInfo<'_>) -> Option<String> {
    info.location()
        .map(|location| format!("panic at {}:{}", location.file(), location.line()))
}

#[cfg(all(test, not(target_os = "linux")))]
#[path = "../tests/fixtures/tokio/src/runtime/io/driver.rs"]
mod failing_io_driver;

#[cfg(test)]
mod tests {
    use super::{install_terminal_panic_hook, is_io_driver_failure};
    use std::{
        panic::{self, AssertUnwindSafe},
        sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };

    #[test]
    fn install_terminal_panic_hook_chains_previous_hook() {
        let previous_hook = panic::take_hook();
        let previous_hook_calls = Arc::new(AtomicUsize::new(0));
        let previous_payload = Arc::new(Mutex::new(None));
        let previous_location = Arc::new(Mutex::new(None));

        let hook_calls = Arc::clone(&previous_hook_calls);
        let hook_payload = Arc::clone(&previous_payload);
        let hook_location = Arc::clone(&previous_location);
        panic::set_hook(Box::new(move |info| {
            hook_calls.fetch_add(1, Ordering::SeqCst);
            let payload = info
                .payload()
                .downcast_ref::<&str>()
                .map(|message| (*message).to_string())
                .or_else(|| info.payload().downcast_ref::<String>().cloned());
            *hook_payload.lock().expect("payload lock") = payload;
            *hook_location.lock().expect("location lock") =
                info.location().map(|location| location.file().to_string());
        }));

        install_terminal_panic_hook();

        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            panic!("panic hook smoke test");
        }));

        panic::set_hook(previous_hook);

        assert!(result.is_err());
        assert_eq!(previous_hook_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            previous_payload.lock().expect("payload lock").as_deref(),
            Some("panic hook smoke test")
        );
        assert_eq!(
            previous_location.lock().expect("location lock").as_deref(),
            Some(file!())
        );
    }

    #[test]
    fn io_driver_failure_is_recognized_whatever_the_recorded_path() {
        let message = "unexpected error when polling the I/O driver: Os { code: 1450 }";
        for file in [
            r"C:\Users\runneradmin\.cargo\registry\src\index.crates.io-1949cf8c6b5b557f\tokio-1.53.1\src\runtime\io\driver.rs",
            "/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/tokio-1.53.1/src/runtime/io/driver.rs",
            "tokio-1.53.1/src/runtime/io/driver.rs",
            "vendor/tokio/src/runtime/io/driver.rs",
        ] {
            assert!(is_io_driver_failure(message, file), "{file}");
        }
        for file in [
            "/registry/tokio-1.53.1/src/runtime/blocking/pool.rs",
            "/registry/other-1.0.0/src/runtime/io/driver.rs",
            file!(),
        ] {
            assert!(!is_io_driver_failure(message, file), "{file}");
        }
        let wake_up = "failed to wake I/O driver: Os { code: 1450 }";
        assert!(!is_io_driver_failure(
            wake_up,
            "/registry/tokio-1.53.1/src/runtime/io/driver.rs"
        ));
    }

    /// Set in the child process of the two tests below.
    const CHILD_ENV: &str = "MESH_LLM_TUI_IO_DRIVER_PANIC_CHILD";

    /// Makes the driver panic under the real hook, then waits long enough to
    /// tell a process that ends from one that stays.
    fn fail_the_tokio_io_driver() -> ! {
        install_terminal_panic_hook();
        // `epoll_wait` refuses a batch this large, so Tokio's own driver fails.
        // The buffer is never touched, so it takes no memory.
        #[cfg(target_os = "linux")]
        let _runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_io()
            .max_io_events_per_tick(i32::MAX as usize / 12 + 1)
            .build()
            .expect("build runtime");
        // Elsewhere, no setting makes it fail.
        #[cfg(not(target_os = "linux"))]
        std::thread::spawn(|| super::failing_io_driver::fail_to_poll());
        std::thread::sleep(super::ABORT_REPORT_LIMIT * 2);
        std::process::exit(0);
    }

    fn run_in_child(test: &str) -> std::process::Output {
        std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", test, "--nocapture"])
            .env(CHILD_ENV, "1")
            .output()
            .expect("run child process")
    }

    #[test]
    fn process_ends_when_the_tokio_io_driver_panics() {
        if std::env::var_os(CHILD_ENV).is_some() {
            fail_the_tokio_io_driver();
        }

        let output = run_in_child("tests::process_ends_when_the_tokio_io_driver_panics");
        let stderr = String::from_utf8_lossy(&output.stderr);

        assert!(!output.status.success(), "still alive: {stderr}");
        // Tokio's debug assertions abort too; this line is the hook's own.
        let reason = stderr
            .lines()
            .find(|line| line.contains("mesh-llm is stopping"))
            .unwrap_or_else(|| panic!("no reason given: {stderr}"));
        assert!(reason.contains(super::IO_DRIVER_POLL_FAILED), "{reason}");
    }

    #[test]
    fn process_ends_when_the_reports_of_the_panic_block() {
        if std::env::var_os(CHILD_ENV).is_some() {
            // The hook reports from Tokio's worker, which now waits for this.
            let _held = std::io::stderr().lock();
            fail_the_tokio_io_driver();
        }

        let output = run_in_child("tests::process_ends_when_the_reports_of_the_panic_block");

        assert!(
            !output.status.success(),
            "still alive with a blocked stderr"
        );
    }
}
