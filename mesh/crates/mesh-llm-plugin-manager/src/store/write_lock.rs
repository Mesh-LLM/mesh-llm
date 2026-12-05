//! One writer at a time in a plugin store.
//!
//! Every write to installed packages, their metadata or the set offer record
//! takes this lock, so a check made under it (is this plugin installed? what
//! does the offer record say?) still holds when the write lands. Writers hold
//! it only for the write itself, never across a download.
//!
//! The wait is bounded: a writer that is suspended while holding the lock
//! must not hang a caller that runs under a deadline (setup), so a wait that
//! outlasts the bound fails and names the store.
use std::{
    fs,
    fs::OpenOptions,
    path::Path,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};

const LOCK_FILE: &str = ".write.lock";
/// Holders keep the lock for one small write, so a wait this long means the
/// holder is stuck, not busy.
const LOCK_WAIT: Duration = Duration::from_secs(10);
const LOCK_POLL: Duration = Duration::from_millis(25);

/// Held until dropped. Advisory: it orders plugin store writers, which all
/// take it; readers do not.
#[derive(Debug)]
pub struct StoreWriteLock {
    file: fs::File,
}

impl StoreWriteLock {
    /// Wait for the store's write lock. A lock is per open file, so a holder
    /// must not take it again: the second wait would fail after the bound.
    pub(crate) fn acquire(store_root: &Path) -> Result<Self> {
        Self::acquire_within(store_root, LOCK_WAIT)
    }

    pub(crate) fn acquire_within(store_root: &Path, wait: Duration) -> Result<Self> {
        fs::create_dir_all(store_root)
            .with_context(|| format!("create plugin store {}", store_root.display()))?;
        let path = store_root.join(LOCK_FILE);
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)
            .with_context(|| format!("open plugin store lock {}", path.display()))?;
        let started = Instant::now();
        loop {
            match fs2::FileExt::try_lock_exclusive(&file) {
                Ok(()) => return Ok(Self { file }),
                Err(error) if error.kind() == fs2::lock_contended_error().kind() => {
                    if started.elapsed() >= wait {
                        anyhow::bail!(
                            "plugin store {} is busy: another mesh-llm process has held its write lock for {}s",
                            store_root.display(),
                            wait.as_secs()
                        );
                    }
                    std::thread::sleep(LOCK_POLL);
                }
                Err(error) => {
                    return Err(error)
                        .with_context(|| format!("lock plugin store {}", path.display()));
                }
            }
        }
    }
}

impl Drop for StoreWriteLock {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.file);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread, time::Duration};

    #[test]
    fn a_second_writer_waits_for_the_first() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let first = StoreWriteLock::acquire(dir.path())?;
        let root = dir.path().to_path_buf();
        let (sent, received) = mpsc::channel();
        let waiter = thread::spawn(move || {
            let lock = StoreWriteLock::acquire(&root);
            sent.send(()).ok();
            lock.map(drop)
        });
        // The waiter cannot get the lock while `first` holds it.
        assert!(received.recv_timeout(Duration::from_millis(200)).is_err());
        drop(first);
        received.recv_timeout(Duration::from_secs(60))?;
        waiter.join().expect("waiter thread")?;
        Ok(())
    }

    #[test]
    fn a_wait_for_a_stuck_holder_ends_with_an_error_naming_the_store() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let _holder = StoreWriteLock::acquire(dir.path())?;
        let started = Instant::now();
        let error = StoreWriteLock::acquire_within(dir.path(), Duration::from_millis(100))
            .unwrap_err()
            .to_string();
        assert!(error.contains("is busy"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(30));
        Ok(())
    }
}
