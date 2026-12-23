//! Limits the update checks of starts that failed. A service manager restarts
//! such a node every few seconds, and each check asks GitHub and may download
//! a whole release.

use anyhow::{Context, Result, bail};
use std::fs::{self, File};
use std::path::Path;
use std::time::{Duration, SystemTime};

const INTERVAL: Duration = Duration::from_secs(60 * 60);
const STAMP_FILE: &str = "failed-start-update-check";

/// Uses up this hour's check of a failed start, or says why it may not check
/// now. The stamp is written before the check, so one that crashes counts too.
pub(super) fn take(cache_dir: &Path, now: SystemTime) -> Result<()> {
    let stamp = cache_dir.join(STAMP_FILE);
    // A stamp from the future has no age: a clock set back must not block.
    let age = fs::metadata(&stamp)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|checked| now.duration_since(checked).ok());
    if age.is_some_and(|age| age < INTERVAL) {
        bail!("a failed start already checked for a newer release within the last hour");
    }
    // Without a stamp there is no limit. Native runtimes install into the same
    // cache, so an update could hardly repair a node that can't write there.
    fs::create_dir_all(cache_dir)
        .and_then(|()| File::create(&stamp))
        .and_then(|file| file.set_modified(now))
        .with_context(|| {
            format!(
                "cannot write {}, which limits failed starts to one check an hour",
                stamp.display()
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_start_checks_once_an_hour() {
        let temp = tempfile::tempdir().unwrap();
        let cache_dir = temp.path().join("cache");
        let now = SystemTime::now();
        assert!(take(&cache_dir, now).is_ok());
        assert!(take(&cache_dir, now).is_err());

        let next = now + INTERVAL;
        assert!(take(&cache_dir, next).is_ok());
        assert!(take(&cache_dir, next).is_err());
    }

    #[test]
    fn a_clock_set_back_does_not_block_the_check() {
        let temp = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        assert!(take(temp.path(), now).is_ok());
        assert!(take(temp.path(), now - 24 * INTERVAL).is_ok());
        assert!(take(temp.path(), now - 24 * INTERVAL).is_err());
    }

    #[test]
    fn a_check_that_cannot_be_recorded_is_skipped() {
        // Not even root can write below a file or over a directory.
        let file = tempfile::NamedTempFile::new().unwrap();
        let temp = tempfile::tempdir().unwrap();
        fs::create_dir(temp.path().join(STAMP_FILE)).unwrap();
        let over_an_hour_later = SystemTime::now() + 2 * INTERVAL;
        for cache_dir in [file.path(), temp.path()] {
            let skipped = take(cache_dir, over_an_hour_later).unwrap_err();
            assert!(skipped.to_string().contains("cannot write"), "{skipped:#}");
        }
    }
}
