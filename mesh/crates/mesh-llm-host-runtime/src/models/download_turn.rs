//! Waiting for another download of the same Hugging Face file.

use std::fs::{File, TryLockError};
use std::future::Future;
use std::path::Path;
use std::time::Duration;

use hf_hub::{HFError, HFResult};

/// Repeats `download` for as long as another task or process downloads the same
/// file: the Hub client's lock on it gives up after ten seconds.
// shortcut: waits without a limit, as a download itself may take; bound both
// when the Hub client can tell a stalled download from a slow one.
pub(super) async fn outlast_other_downloads<T, F>(
    mut download: impl FnMut() -> F,
    waiting: impl Fn(),
) -> HFResult<T>
where
    F: Future<Output = HFResult<T>>,
{
    loop {
        match download().await {
            Err(HFError::CacheLockTimeout { path }) => {
                waiting();
                // A client that waits for the lock blocks a thread until it gets it.
                while is_locked(&path) {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            }
            result => return result,
        }
    }
}

fn is_locked(path: &Path) -> bool {
    File::open(path).is_ok_and(|file| matches!(file.try_lock(), Err(TryLockError::WouldBlock)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[tokio::test(start_paused = true)]
    async fn a_download_waits_until_another_one_lets_go_of_the_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("blob.lock");
        let other = File::create(&path).unwrap();
        other.lock().unwrap();
        let (tries, notices) = (Cell::new(0), Cell::new(0));
        let download = || {
            tries.set(tries.get() + 1);
            let (locked, path) = (is_locked(&path), path.clone());
            async move {
                if locked {
                    return Err(HFError::CacheLockTimeout { path });
                }
                Ok("cached")
            }
        };

        let (result, ()) = tokio::join!(
            outlast_other_downloads(download, || notices.set(notices.get() + 1)),
            async {
                tokio::time::sleep(Duration::from_secs(60)).await;
                drop(other);
            }
        );

        assert_eq!(result.unwrap(), "cached");
        assert_eq!((tries.get(), notices.get()), (2, 1));
    }
}
