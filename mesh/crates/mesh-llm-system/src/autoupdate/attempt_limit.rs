//! Limits the update checks of starts that failed. A service manager restarts
//! such a node every few seconds, and each check asks GitHub and may download
//! a whole release.

use super::release_fetch::ReleaseInfo;
use anyhow::{Context, Result, bail};
use mesh_llm_events::{OutputEvent, emit_event};
use std::fs::{self, File, TryLockError};
use std::io;
use std::path::Path;
use std::time::{Duration, SystemTime};

const INTERVAL: Duration = Duration::from_secs(60 * 60);
/// The wait after a check that got no answer.
const RETRY_INTERVAL: Duration = Duration::from_secs(5 * 60);
/// Its modification time says when the last check was; it stays empty.
const STAMP_FILE: &str = "failed-start-update-check";

/// The `latest` release for a start that failed, or `None` after saying why
/// there is none to update to.
pub(super) async fn release_for_failed_start(
    cache_dir: &Path,
    latest: impl Future<Output = Option<ReleaseInfo>>,
) -> Option<ReleaseInfo> {
    let reason = match take(cache_dir, SystemTime::now) {
        Ok(stamp) => {
            let release = latest.await;
            if release.is_some() {
                return release;
            }
            // No answer, as before the network is up: do not wait an hour.
            let _ = stamp.set_modified(SystemTime::now() - (INTERVAL - RETRY_INTERVAL));
            "could not get the latest release from GitHub".to_string()
        }
        Err(reason) => format!("{reason:#}"),
    };
    let _ = emit_event(OutputEvent::AutoUpdate {
        message: format!("⚠️  Auto-update skipped: {reason}. Run 'mesh-llm update' to check now."),
        version: None,
    });
    None
}

/// Uses up this hour's check of a failed start, or says why it may not check
/// now. The stamp is renewed before the check, so one that crashes counts too.
fn take(cache_dir: &Path, clock: impl FnOnce() -> SystemTime) -> Result<File> {
    let stamp = cache_dir.join(STAMP_FILE);
    // Without a stamp there is no limit. Native runtimes install into the same
    // cache, so an update could hardly repair a node that can't write there.
    let not_recorded = || {
        format!(
            "cannot write {}, which limits the checks of failed starts",
            stamp.display()
        )
    };
    fs::create_dir_all(cache_dir).with_context(not_recorded)?;
    match File::create_new(&stamp) {
        // Only one start can create it, and the others then find it new.
        Ok(file) => {
            file.set_modified(clock()).with_context(not_recorded)?;
            return Ok(file);
        }
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error).with_context(not_recorded),
    }
    let file = open_existing(&stamp).with_context(not_recorded)?;
    // Two starts must not both find an old stamp before one renews it.
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            bail!("another failed start is checking for a newer release")
        }
        Err(TryLockError::Error(error)) => return Err(error).with_context(not_recorded),
    }
    // Read under the lock: a time from before it can be older than the stamp
    // another start renewed since, which then looks like one from the future.
    let wait = renew_if_old(&file, clock());
    // Closing the file is not enough: a program this process starts at the
    // same moment holds a copy of it for an instant, and with it the lock.
    let _ = file.unlock();
    if let Some(wait) = wait.with_context(not_recorded)? {
        bail!(
            "a failed start may check for a newer release again in {} min",
            wait.as_millis().div_ceil(60_000)
        );
    }
    Ok(file)
}

/// Sets the time of `stamp` to `now`, or returns how long it has to wait.
fn renew_if_old(stamp: &File, now: SystemTime) -> io::Result<Option<Duration>> {
    // A stamp from the future has no age: a clock set back must not block.
    let age = now.duration_since(stamp.metadata()?.modified()?).ok();
    if let Some(age) = age.filter(|age| *age < INTERVAL) {
        return Ok(Some(INTERVAL - age));
    }
    stamp.set_modified(now)?;
    Ok(None)
}

/// Opens the stamp without following a link or waiting on a pipe: others may
/// be able to write to the cache folder.
fn open_existing(stamp: &Path) -> io::Result<File> {
    let mut options = File::options();
    options.write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(stamp)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_start_checks_once_an_hour() {
        let temp = tempfile::tempdir().unwrap();
        let cache_dir = temp.path().join("cache");
        let now = SystemTime::now();
        assert!(take(&cache_dir, || now).is_ok());
        assert!(take(&cache_dir, || now).is_err());

        let next = now + INTERVAL;
        assert!(take(&cache_dir, || next).is_ok());
        assert!(take(&cache_dir, || next).is_err());
    }

    #[test]
    fn a_clock_set_back_does_not_block_the_check() {
        let temp = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        assert!(take(temp.path(), || now).is_ok());
        assert!(take(temp.path(), || now - 24 * INTERVAL).is_ok());
        assert!(take(temp.path(), || now - 24 * INTERVAL).is_err());
    }

    #[test]
    #[serial_test::serial] // Emits to the output sink other tests record.
    fn a_check_without_an_answer_allows_another_after_five_minutes() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let release = runtime.block_on(release_for_failed_start(temp.path(), async { None }));
        assert!(release.is_none());

        let refused = take(temp.path(), SystemTime::now).unwrap_err();
        assert!(refused.to_string().ends_with("in 5 min"), "{refused:#}");
        let later = SystemTime::now() + RETRY_INTERVAL;
        assert!(take(temp.path(), || later).is_ok());
        let refused = take(temp.path(), || later).unwrap_err();
        assert!(refused.to_string().ends_with("in 60 min"), "{refused:#}");
    }

    #[test]
    fn overlapping_starts_get_one_check() {
        let temp = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        assert!(take(temp.path(), || now).is_ok());

        let next = now + INTERVAL;
        let stamp = temp.path().join(STAMP_FILE);
        let other_start = File::options().write(true).open(stamp).unwrap();
        other_start.lock().unwrap();
        assert!(take(temp.path(), || next).is_err());
        other_start.unlock().unwrap();
        assert!(take(temp.path(), || next).is_ok());
    }

    #[test]
    fn a_start_that_reads_the_clock_first_does_not_get_a_second_check() {
        let temp = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        assert!(take(temp.path(), || now).is_ok());

        let next = now + INTERVAL;
        let mut other_start = None;
        let this_start = take(temp.path(), || {
            // Another start runs right after this one has read the clock.
            let later = next + Duration::from_secs(1);
            other_start = Some(take(temp.path(), || later));
            next
        });
        let checks = [this_start.is_ok(), other_start.unwrap().is_ok()];
        assert_eq!(checks, [true, false]);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_in_place_of_the_stamp_is_not_followed() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target");
        fs::write(&target, "kept").unwrap();
        std::os::unix::fs::symlink(&target, temp.path().join(STAMP_FILE)).unwrap();
        let skipped = take(temp.path(), || SystemTime::now() + 2 * INTERVAL);
        assert_eq!(fs::read_to_string(&target).unwrap(), "kept");
        assert!(skipped.is_err());
    }

    #[test]
    fn a_check_that_cannot_be_recorded_is_skipped() {
        // Not even root can write below a file or over a directory.
        let file = tempfile::NamedTempFile::new().unwrap();
        let temp = tempfile::tempdir().unwrap();
        fs::create_dir(temp.path().join(STAMP_FILE)).unwrap();
        let over_an_hour_later = SystemTime::now() + 2 * INTERVAL;
        for cache_dir in [file.path(), temp.path()] {
            let skipped = take(cache_dir, || over_an_hour_later).unwrap_err();
            assert!(skipped.to_string().contains("cannot write"), "{skipped:#}");
        }
    }
}
