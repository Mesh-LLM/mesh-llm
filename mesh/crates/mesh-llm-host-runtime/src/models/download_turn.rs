//! Downloads that take turns on a Hugging Face file, and end when the node does.

use std::fs::{File, TryLockError};
use std::future::Future;
use std::path::Path;
use std::time::Duration;

use hf_hub::{HFError, HFResult};

/// Repeats `download` for as long as another task or process downloads the same
/// file: the Hub client's lock on it gives up after ten seconds. Its error stands
/// when nothing tells how the lock is. When the node is `stopping`, the download
/// ends where it is, and the next one goes on from there.
// shortcut: waits without a limit, as a download itself may take; bound both
// when the Hub client can tell a stalled download from a slow one.
pub(super) async fn outlast_other_downloads<T, F>(
    mut download: impl FnMut() -> F,
    waiting: impl Fn(),
    stopping: impl Future<Output = ()>,
) -> HFResult<T>
where
    F: Future<Output = HFResult<T>>,
{
    let downloaded = async {
        loop {
            match download().await {
                Err(HFError::CacheLockTimeout { path }) => {
                    waiting();
                    if !until_unlocked(&path).await {
                        return Err(HFError::CacheLockTimeout { path });
                    }
                }
                result => return result,
            }
        }
    };
    tokio::select! {
        biased;
        () = stopping => Err(HFError::Other("the node is stopping".to_string())),
        result = downloaded => result,
    }
}

/// Whether the lock at `path` got free. `false` when that can't be told: another
/// try would only block one more thread.
async fn until_unlocked(path: &Path) -> bool {
    loop {
        // Over NFS, only a file open for writing can be locked.
        let file = File::options().write(true).open(path);
        match file.map(|file| file.try_lock()) {
            Ok(Ok(())) => return true,
            Ok(Err(TryLockError::WouldBlock)) => {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            _ => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::skippy::test_hub::Hub;
    use crate::models::catalog::download_hf_repo_file;
    use crate::runtime::shutdown_signal;
    use std::cell::Cell;
    use std::future::pending;

    const TURNS_CHILD: &str = "MESH_LLM_TEST_DOWNLOAD_TURNS_CHILD";

    fn lock(path: &Path) -> File {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let file = File::create(path).unwrap();
        file.lock().unwrap();
        file
    }

    /// Downloads as the Hub client does: it gives up on the lock at `path` while
    /// `is_locked`. Also returns the number of tries and of notices.
    async fn wait_for(
        path: &Path,
        is_locked: &Cell<bool>,
        stopping: impl Future<Output = ()>,
    ) -> (HFResult<&'static str>, u32, u32) {
        let (tries, notices) = (Cell::new(0), Cell::new(0));
        let download = || {
            tries.set(tries.get() + 1);
            let path = path.to_path_buf();
            async move {
                tokio::time::sleep(Duration::from_secs(10)).await;
                if is_locked.get() {
                    return Err(HFError::CacheLockTimeout { path });
                }
                Ok("cached")
            }
        };
        let waiting = || notices.set(notices.get() + 1);
        let result = outlast_other_downloads(download, waiting, stopping);
        // Virtual time: the bound only ends a failed test.
        let result = tokio::time::timeout(Duration::from_secs(3600), result).await;
        let result = result.unwrap_or_else(|_| panic!("still waits after {} tries", tries.get()));
        (result, tries.get(), notices.get())
    }

    /// Another download holds the lock at `path` for a minute, as `other`.
    async fn wait_for_a_minute(path: &Path, other: File) {
        let is_locked = Cell::new(true);
        let (waited, ()) = tokio::join!(wait_for(path, &is_locked, pending()), async {
            tokio::time::sleep(Duration::from_secs(60)).await;
            is_locked.set(false);
            drop(other);
        });
        assert!(matches!(waited, (Ok("cached"), 2, 1)), "{waited:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_download_waits_until_another_one_lets_go_of_the_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("blob.lock");
        let other = lock(&path);
        wait_for_a_minute(&path, other).await;
    }

    /// Over NFS, only a file open for writing can be locked. A local file system
    /// shows how it is opened when it can't be read.
    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn the_lock_is_checked_with_a_file_open_for_writing() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("blob.lock");
        let other = lock(&path);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o200)).unwrap();
        wait_for_a_minute(&path, other).await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_wait_for_another_download_ends_when_the_node_stops() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("blob.lock");
        let _other = lock(&path);

        let stopping = tokio::time::sleep(Duration::from_secs(60));
        let waited = wait_for(&path, &Cell::new(true), stopping).await;

        assert!(
            matches!(waited, (Err(HFError::Other(_)), 1, 1)),
            "{waited:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_lock_that_cannot_be_checked_is_not_tried_again() {
        let directory = tempfile::tempdir().unwrap();

        let waited = wait_for(directory.path(), &Cell::new(true), pending()).await;

        assert!(
            matches!(waited, (Err(HFError::CacheLockTimeout { .. }), 1, 1)),
            "{waited:?}"
        );
    }

    // In a process of its own, because a node that stops can't be started again.
    #[test]
    fn model_downloads_take_turns_until_the_node_stops() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "models::download_turn::tests::model_downloads_take_turns_child",
                "--nocapture",
            ])
            .env(TURNS_CHILD, "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && said.contains("1 passed"),
            "{said}{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// Takes ten seconds: that is when the Hub client gives up.
    #[tokio::test]
    #[serial_test::serial]
    async fn model_downloads_take_turns_child() {
        if std::env::var_os(TURNS_CHILD).is_none() {
            return;
        }
        shutdown_signal::install_shutdown_signals().unwrap();
        let hub = Hub::start(None).await;
        let (first, second) = ("first-Q8_0.gguf", "second-Q8_0.gguf");
        let stalled_file = "stalled-Q8_0.gguf";
        let others = [first, second].map(|file| lock(&hub.companion_lock(file)));
        let [other_first, _other_second] = others;
        let download = |file| download_hf_repo_file("owner/companion-GGUF", None, file);

        let shutdown = tokio::sync::watch::Sender::new(false);
        let downloads = shutdown_signal::waited_for_by_node(shutdown, async {
            tokio::join!(
                async {
                    let first = download(first).await;
                    hub.stall(true);
                    let (stalled, ()) = tokio::join!(download(stalled_file), async {
                        hub.half_arrived(stalled_file).await;
                        shutdown_signal::request_shutdown("test");
                    });
                    (first, stalled)
                },
                download(second),
                async {
                    for file in [first, second] {
                        hub.said(&format!("Waiting for another download of {file}"))
                            .await;
                    }
                    drop(other_first);
                }
            )
        });
        // The bound only ends a failed test.
        let downloads = tokio::time::timeout(Duration::from_secs(120), downloads).await;
        let ((first, stalled), second, ()) =
            downloads.expect("the node stopped, and a download goes on");

        assert!(first.unwrap().is_file());
        for error in [stalled, second].map(Result::unwrap_err) {
            assert!(
                matches!(error.downcast_ref(), Some(HFError::Other(_))),
                "{error:#}"
            );
        }
        // An application that embeds the node may go on.
        hub.stall(false);
        assert!(download(stalled_file).await.unwrap().is_file());
    }
}
