#![forbid(unsafe_code)]

use std::{panic::PanicHookInfo, sync::Once};

pub mod output;
pub mod terminal_progress;

pub use output::*;

static PANIC_HOOK: Once = Once::new();

pub fn install_terminal_panic_hook() {
    PANIC_HOOK.call_once(|| {
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            output::force_restore_tui_after_panic();
            let _ = output::emit_fatal_panic(panic_message(info), panic_context(info));
            previous_hook(info);
            if info
                .location()
                .is_some_and(|location| is_tokio_io_driver(location.file()))
            {
                abort_without_io_driver();
            }
        }));
    });
}

/// Whether a panic location is Tokio's I/O driver, whatever path the build
/// recorded in front of the crate directory.
fn is_tokio_io_driver(file: &str) -> bool {
    file.replace('\\', "/")
        .strip_suffix("/src/runtime/io/driver.rs")
        .and_then(|crate_dir| crate_dir.rsplit('/').next())
        .is_some_and(|name| name == "tokio" || name.starts_with("tokio-"))
}

/// Once its I/O driver has panicked, Tokio stops running tasks while the
/// process stays alive with its ports open, so nothing would restart the node.
/// Tokio aborts here itself, but only when built with debug assertions.
///
/// Not `exit`: it runs the exit handlers of the native libraries, which can
/// block while their other threads are busy.
fn abort_without_io_driver() -> ! {
    let _ = output::emit_fatal_panic(
        "mesh-llm is stopping: Tokio's I/O driver failed, and the node cannot run without it",
        None,
    );
    std::process::abort()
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

#[cfg(test)]
mod tests {
    use super::{install_terminal_panic_hook, is_tokio_io_driver};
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
    fn tokio_io_driver_is_recognized_whatever_the_recorded_path() {
        for file in [
            r"C:\Users\runneradmin\.cargo\registry\src\index.crates.io-1949cf8c6b5b557f\tokio-1.53.1\src\runtime\io\driver.rs",
            "/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/tokio-1.53.1/src/runtime/io/driver.rs",
            "tokio-1.53.1/src/runtime/io/driver.rs",
            "vendor/tokio/src/runtime/io/driver.rs",
        ] {
            assert!(is_tokio_io_driver(file), "{file}");
        }
        for file in [
            "/registry/tokio-1.53.1/src/runtime/blocking/pool.rs",
            "/registry/other-1.0.0/src/runtime/io/driver.rs",
            file!(),
        ] {
            assert!(!is_tokio_io_driver(file), "{file}");
        }
    }

    // macOS accepts a poll for zero events, so the driver does not fail there.
    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn process_ends_when_the_tokio_io_driver_panics() {
        const CHILD_ENV: &str = "MESH_LLM_TUI_IO_DRIVER_PANIC_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            install_terminal_panic_hook();
            let _runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_io()
                .max_io_events_per_tick(0)
                .build()
                .expect("build runtime");
            std::thread::sleep(std::time::Duration::from_secs(10));
            std::process::exit(0);
        }

        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "tests::process_ends_when_the_tokio_io_driver_panics",
            ])
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .output()
            .expect("run child process");
        let stderr = String::from_utf8_lossy(&output.stderr);

        assert!(stderr.contains("polling the I/O driver"), "{stderr}");
        assert!(!output.status.success(), "still alive after 10 s: {stderr}");
        // Tokio's debug assertions abort too; this line is the hook's own.
        assert!(stderr.contains("mesh-llm is stopping"), "{stderr}");
    }
}
