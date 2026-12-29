use std::fs::File;
use std::io::Write;
use std::os::fd::AsRawFd;

use super::*;

const CAP: u64 = 1_024;

fn service() -> Option<&'static OsStr> {
    Some(OsStr::new(SERVICE_LABEL))
}

/// A log of `bytes` bytes ending in `tail`, open as a plain (not appending)
/// redirect would be.
fn oversized_log(dir: &Path, bytes: usize, tail: &str) -> File {
    let mut file = File::create(dir.join("stdout.log")).expect("create log");
    file.write_all(&vec![b'a'; bytes - tail.len()])
        .expect("fill log");
    file.write_all(tail.as_bytes()).expect("write tail");
    file
}

fn len(dir: &Path, name: &str) -> u64 {
    std::fs::metadata(dir.join(name)).expect("metadata").len()
}

#[test]
#[serial_test::serial(launchd_log_bound)]
fn rotates_the_service_log_and_keeps_the_newest_bytes() {
    let dir = tempfile::tempdir().expect("log dir");
    let mut log = oversized_log(dir.path(), 5_000, "newest");

    bound_logs(
        service(),
        dir.path(),
        &[(log.as_raw_fd(), "stdout.log")],
        CAP,
    );

    assert_eq!(len(dir.path(), "stdout.log"), 0);
    let backup = std::fs::read(dir.path().join("stdout.log.1")).expect("backup");
    assert_eq!(backup.len() as u64, CAP);
    assert!(backup.ends_with(b"newest"));

    // Later writes through the same descriptor start at the beginning, and a
    // burst past the cap rotates at the next check.
    log.write_all(b"after").expect("write after rotation");
    assert_eq!(len(dir.path(), "stdout.log"), 5);
    log.write_all(&[b'b'; 3_000]).expect("burst");
    bound_logs(
        service(),
        dir.path(),
        &[(log.as_raw_fd(), "stdout.log")],
        CAP,
    );
    assert_eq!(len(dir.path(), "stdout.log"), 0);
}

#[test]
#[serial_test::serial(launchd_log_bound)]
fn leaves_files_of_other_runs_and_small_logs_alone() {
    let dir = tempfile::tempdir().expect("log dir");
    let log = oversized_log(dir.path(), 5_000, "x");
    let other = tempfile::tempfile().expect("another redirect");
    let fd = log.as_raw_fd();

    bound_logs(None, dir.path(), &[(fd, "stdout.log")], CAP);
    bound_logs(
        Some(OsStr::new("0")),
        dir.path(),
        &[(fd, "stdout.log")],
        CAP,
    );
    bound_logs(
        service(),
        dir.path(),
        &[(other.as_raw_fd(), "stdout.log")],
        CAP,
    );
    bound_logs(service(), dir.path(), &[(fd, "stdout.log")], 10_000);

    assert_eq!(len(dir.path(), "stdout.log"), 5_000);
    assert!(!dir.path().join("stdout.log.1").exists());
}

#[test]
#[serial_test::serial(launchd_log_bound)]
fn replaces_a_linked_backup_without_writing_through_it() {
    let dir = tempfile::tempdir().expect("log dir");
    let log = oversized_log(dir.path(), 5_000, "x");
    let victim = dir.path().join("victim");
    std::fs::write(&victim, b"keep").expect("victim");
    std::os::unix::fs::symlink(&victim, dir.path().join("stdout.log.1")).expect("link");

    bound_logs(
        service(),
        dir.path(),
        &[(log.as_raw_fd(), "stdout.log")],
        CAP,
    );

    assert_eq!(std::fs::read(&victim).expect("victim"), b"keep");
    assert_eq!(len(dir.path(), "stdout.log.1"), CAP);
}

#[test]
#[serial_test::serial(launchd_log_bound)]
fn keeps_the_log_when_the_backup_cannot_be_written() {
    let dir = tempfile::tempdir().expect("log dir");
    let log = oversized_log(dir.path(), 5_000, "x");
    // A directory at the backup path makes the rename fail.
    std::fs::create_dir(dir.path().join("stdout.log.1")).expect("blocker");

    bound_logs(
        service(),
        dir.path(),
        &[(log.as_raw_fd(), "stdout.log")],
        CAP,
    );

    assert_eq!(len(dir.path(), "stdout.log"), 5_000);
    assert_eq!(
        std::fs::read_dir(dir.path()).expect("entries").count(),
        2,
        "no staging file is left behind"
    );
}

#[test]
#[serial_test::serial(launchd_log_bound)]
fn does_not_block_on_a_pipe_at_the_log_path() {
    let dir = tempfile::tempdir().expect("log dir");
    let log = oversized_log(dir.path(), 5_000, "x");
    let path = dir.path().join("stdout.log");
    std::fs::remove_file(&path).expect("replace log");
    let name = std::ffi::CString::new(path.into_os_string().into_encoded_bytes()).expect("path");
    // SAFETY: `name` is a valid NUL-terminated path.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);

    bound_logs(
        service(),
        dir.path(),
        &[(log.as_raw_fd(), "stdout.log")],
        CAP,
    );

    assert!(!dir.path().join("stdout.log.1").exists());
}

#[test]
#[serial_test::serial(launchd_log_bound)]
fn skips_while_another_rotation_runs() {
    let dir = tempfile::tempdir().expect("log dir");
    let log = oversized_log(dir.path(), 5_000, "x");

    let running = ROTATING.lock().expect("rotation guard");
    bound_logs(
        service(),
        dir.path(),
        &[(log.as_raw_fd(), "stdout.log")],
        CAP,
    );
    drop(running);

    assert_eq!(len(dir.path(), "stdout.log"), 5_000);
}
