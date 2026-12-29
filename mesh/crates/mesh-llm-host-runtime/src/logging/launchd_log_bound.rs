//! Size bound for the log files of mesh-llm's own launchd service.
//!
//! launchd appends a service's stdout and stderr to the files its plist names
//! and never rotates them. This keeps the two files `mesh-llm setup` names
//! (`mesh-llm-commands`, `setup/service_paths.rs`) near a cap. It acts only for
//! a process launchd started as that service, on a descriptor that is that very
//! file, so a redirect an operator set up is never touched. The cap is polled,
//! so a file can pass it by what one interval writes.

use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::fd::RawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Mutex, TryLockError};

/// The service label `mesh-llm setup` registers; launchd passes it to the
/// processes it starts in `XPC_SERVICE_NAME`.
const SERVICE_LABEL: &str = "com.mesh-llm.mesh-llm";
/// Same size at which the Windows service host rotates its log.
#[cfg(target_os = "macos")]
const MAX_LOG_BYTES: u64 = 10 * 1024 * 1024;

/// Rotate this process's launchd log files if they passed the cap.
#[cfg(target_os = "macos")]
pub(crate) fn bound_service_logs() {
    let Some(home) = dirs::home_dir() else {
        return;
    };
    bound_logs(
        std::env::var_os("XPC_SERVICE_NAME").as_deref(),
        &home.join("Library/Logs/mesh-llm"),
        &[
            (libc::STDOUT_FILENO, "stdout.log"),
            (libc::STDERR_FILENO, "stderr.log"),
        ],
        MAX_LOG_BYTES,
    );
}

/// One rotation at a time: a second would reuse the staging file of a first
/// that is still stuck in disk I/O.
static ROTATING: Mutex<()> = Mutex::new(());

fn bound_logs(service: Option<&OsStr>, log_dir: &Path, targets: &[(RawFd, &str)], max_bytes: u64) {
    if service != Some(OsStr::new(SERVICE_LABEL)) {
        return;
    }
    let _rotating = match ROTATING.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => return,
    };
    for (fd, name) in targets {
        if let Err(error) = bound_log(*fd, &log_dir.join(name), max_bytes) {
            tracing::debug!("could not rotate service log {name}: {error}");
        }
    }
}

/// Keep the newest `max_bytes` of an oversized log in `<name>.1` and empty it.
fn bound_log(fd: RawFd, path: &Path, max_bytes: u64) -> io::Result<()> {
    // Never block or follow a link: something else may sit at the log path.
    let Ok(mut source) = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
        .open(path)
    else {
        return Ok(());
    };
    let metadata = source.metadata()?;
    if !metadata.is_file() || metadata.len() <= max_bytes || !is_same_file(fd, &metadata)? {
        return Ok(());
    }
    // Without O_APPEND the next write would land at the old offset and leave
    // the truncated file reporting its former size.
    append_on_write(fd)?;

    let mut backup = path.as_os_str().to_owned();
    backup.push(".1");
    let mut staging = backup.clone();
    staging.push(".tmp");
    let staging = Path::new(&staging);
    source.seek(SeekFrom::Start(metadata.len() - max_bytes))?;
    // A fresh file renamed into place: a link at the backup path is replaced,
    // never written through.
    // A fixed staging name, so one a killed process left behind is reclaimed.
    let _ = std::fs::remove_file(staging);
    let mut copy = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(staging)?;
    // `take` bounds the copy when the log grows while it is read.
    let saved = io::copy(&mut source.take(max_bytes), &mut copy)
        .and_then(|_| std::fs::rename(staging, &backup));
    if let Err(error) = saved {
        let _ = std::fs::remove_file(staging);
        return Err(error);
    }
    // SAFETY: `fd` is an open descriptor of this process; ftruncate only
    // changes the file it refers to.
    if unsafe { libc::ftruncate(fd, 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn is_same_file(fd: RawFd, metadata: &std::fs::Metadata) -> io::Result<bool> {
    // SAFETY: `stat` is plain data that fstat fills for an open descriptor.
    let mut status: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: the pointer is valid for the call and `status` outlives it.
    if unsafe { libc::fstat(fd, &mut status) } != 0 {
        return Err(io::Error::last_os_error());
    }
    #[allow(clippy::unnecessary_cast)] // st_dev is signed on macOS.
    let device = status.st_dev as u64;
    Ok(device == metadata.dev() && status.st_ino == metadata.ino())
}

fn append_on_write(fd: RawFd) -> io::Result<()> {
    // SAFETY: F_GETFL and F_SETFL only read and write the descriptor's flags.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: as above.
    if flags & libc::O_APPEND == 0
        && unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_APPEND) } < 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
