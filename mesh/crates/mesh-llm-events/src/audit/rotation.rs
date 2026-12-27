//! Rotation of the audit log: the full log becomes the archive `.1`, and
//! each older archive moves up one number.
//!
//! The full log is staged first, renamed to `.0`. Windows refuses that
//! while another program holds the file open without sharing its deletion,
//! and then no archive was touched. The archives move after it, each to a
//! name that is free. So a rotation that stops half way, on a refused
//! rename or with the process, overwrites nothing, and the next call goes
//! on from what is there.

use std::io;
use std::path::{Path, PathBuf};

#[cfg(windows)]
use uuid::Uuid;

#[cfg(windows)]
use super::is_link_or_reparse_point;

pub(super) fn rotated_path(path: &Path, index: usize) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(format!(".{index}"));
    PathBuf::from(value)
}

/// Where the full log waits for the first archive name. The suffix is as
/// short as an archive's, so any log name that leaves room for its archives
/// can be staged too.
pub(super) fn staged_path(path: &Path) -> PathBuf {
    rotated_path(path, 0)
}

/// Moves the full log at `path` into the archives, of which at most
/// `max_files - 1` are kept. After an error the log is still at `path`, or
/// it is staged and [`archive_staged`] finishes the move.
pub(super) fn rotate(path: &Path, max_files: usize) -> io::Result<()> {
    archive_staged(path, max_files)?;
    std::fs::rename(path, staged_path(path))?;
    archive_staged(path, max_files)
}

/// Gives the staged log, when there is one, the first archive name. The
/// oldest archive goes only when every name is taken: an earlier call may
/// have made room already.
pub(super) fn archive_staged(path: &Path, max_files: usize) -> io::Result<()> {
    let staged = staged_path(path);
    if !staged.try_exists()? {
        return Ok(());
    }
    let last = max_files.saturating_sub(1);
    if last == 0 {
        return discard_rotated_file(&staged);
    }
    let mut free = 1;
    while free <= last && rotated_path(path, free).try_exists()? {
        free += 1;
    }
    if free > last {
        discard_rotated_file(&rotated_path(path, last))?;
        free = last;
    }
    // the last one to move is the staged log, from `.0` to `.1`
    for index in (0..free).rev() {
        std::fs::rename(rotated_path(path, index), rotated_path(path, index + 1))?;
    }
    Ok(())
}

#[cfg(windows)]
pub(super) fn discard_rotated_file(path: &Path) -> io::Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.is_file() || is_link_or_reparse_point(&metadata) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a regular audit file for rotation",
        ));
    }
    // Other sinks can still hold this generation's identity handle. Give it a
    // unique name before requesting removal so classic Windows deletion
    // leaves the active and numbered names immediately reusable.
    let retired = path.with_file_name(format!(".mesh-audit-{}.tmp", Uuid::new_v4()));
    std::fs::rename(path, &retired)?;
    std::fs::remove_file(&retired).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to remove retired audit file {}: {error}",
                retired.display()
            ),
        )
    })
}

#[cfg(not(windows))]
pub(super) fn discard_rotated_file(path: &Path) -> io::Result<()> {
    std::fs::remove_file(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `archives` as `.1` onwards, `None` for a name that is free,
    /// and what an interrupted rotation left staged.
    fn log_with(staged: &str, archives: &[Option<&str>]) -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("audit.log");
        std::fs::write(staged_path(&path), staged).unwrap();
        for (index, archive) in archives.iter().enumerate() {
            if let Some(text) = archive {
                std::fs::write(rotated_path(&path, index + 1), text).unwrap();
            }
        }
        (directory, path)
    }

    fn archives(path: &Path, last: usize) -> Vec<String> {
        (1..=last)
            .map(|index| std::fs::read_to_string(rotated_path(path, index)).unwrap())
            .collect()
    }

    /// A process can end between any two renames. What it left is one of
    /// these, and none of the lines in it may be lost.
    #[test]
    fn an_interrupted_rotation_is_finished_without_losing_an_archive() {
        for (left, finished) in [
            // the oldest archive still had to go
            (
                [Some("one"), Some("two"), Some("three")],
                ["full", "one", "two"],
            ),
            // it was gone, and no other archive had moved
            ([Some("one"), Some("two"), None], ["full", "one", "two"]),
            // some archives had moved
            ([Some("one"), None, Some("two")], ["full", "one", "two"]),
            // only the staged log was left to move
            ([None, Some("one"), Some("two")], ["full", "one", "two"]),
        ] {
            let (_directory, path) = log_with("full", &left);
            archive_staged(&path, 4).unwrap();
            assert_eq!(archives(&path, 3), finished, "{left:?}");
            assert!(!staged_path(&path).exists(), "{left:?}");
        }
    }

    #[test]
    fn a_rotation_finishes_the_interrupted_one_before_its_own() {
        let (_directory, path) = log_with("older", &[Some("one"), None, None]);
        std::fs::write(&path, "full").unwrap();
        rotate(&path, 4).unwrap();
        assert_eq!(archives(&path, 3), ["full", "older", "one"]);
        assert!(!staged_path(&path).exists());
        assert!(!path.exists());
    }

    /// 255 bytes is the longest file name of the usual file systems.
    #[test]
    fn a_log_name_that_leaves_room_for_one_archive_rotates() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("a".repeat(253));
        std::fs::write(&path, "full").unwrap();
        rotate(&path, 2).unwrap();
        assert_eq!(archives(&path, 1), ["full"]);
    }

    #[test]
    fn a_log_that_keeps_no_archive_drops_the_full_file() {
        let (directory, path) = log_with("older", &[]);
        std::fs::write(&path, "full").unwrap();
        rotate(&path, 1).unwrap();
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
    }
}
