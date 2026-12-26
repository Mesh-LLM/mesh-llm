//! Waiting for another download of the same Hugging Face file.

use std::fs::{File, TryLockError};
use std::future::Future;
use std::path::Path;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use hf_hub::{HFError, HFResult};

/// Set once the Hub client gave up on a lock. That leaves a thread blocked on it
/// until the other download ends.
static LOCK_TIMED_OUT: AtomicBool = AtomicBool::new(false);

/// Repeats `download` for as long as another task or process downloads the same
/// file: the Hub client's lock on it gives up after ten seconds. Its error stands
/// when the node is `stopping`, or when nothing tells how the lock is.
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
    let mut stopping = pin!(stopping);
    loop {
        match download().await {
            Err(HFError::CacheLockTimeout { path }) => {
                LOCK_TIMED_OUT.store(true, Ordering::Relaxed);
                waiting();
                let is_free = tokio::select! {
                    biased;
                    () = &mut stopping => false,
                    is_free = until_unlocked(&path) => is_free,
                };
                if !is_free {
                    return Err(HFError::CacheLockTimeout { path });
                }
            }
            result => return result,
        }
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

/// Drops `runtime`, which waits for its blocking threads: a native load must end
/// before the process does. One that waits for another process's download may
/// never end, so after a lock timed out they get five seconds.
pub fn shut_down_runtime(runtime: tokio::runtime::Runtime) {
    if LOCK_TIMED_OUT.load(Ordering::Relaxed) {
        runtime.shutdown_timeout(Duration::from_secs(5));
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
            matches!(waited, (Err(HFError::CacheLockTimeout { .. }), 1, 1)),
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

    #[test]
    fn a_runtime_ends_while_a_thread_waits_for_another_download() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("blob.lock");
        let other = lock(&path);
        let (ended, has_ended) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                // What the Hub client does.
                let (started, blocks) = tokio::sync::oneshot::channel();
                let blocked = path.clone();
                tokio::task::spawn_blocking(move || {
                    started.send(()).unwrap();
                    File::create(blocked).unwrap().lock().unwrap();
                });
                blocks.await.unwrap();
                let gave_up =
                    || async { Err::<(), _>(HFError::CacheLockTimeout { path: path.clone() }) };
                let gave_up = outlast_other_downloads(gave_up, || {}, async {}).await;
                assert!(gave_up.is_err());
            });
            shut_down_runtime(runtime);
            ended.send(()).unwrap();
        });

        // The bound only ends a failed test.
        assert!(has_ended.recv_timeout(Duration::from_secs(60)).is_ok());
        drop(other);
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
        let others = [first, second].map(|file| lock(&hub.companion_lock(file)));
        let [other_first, _other_second] = others;
        let download = |file| download_hf_repo_file("owner/companion-GGUF", None, file);

        let downloads = async {
            tokio::join!(
                async {
                    let first = download(first).await;
                    shutdown_signal::request_shutdown("test");
                    first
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
        };
        // The bound only ends a failed test.
        let downloads = tokio::time::timeout(Duration::from_secs(120), downloads).await;
        let (first, second, ()) = downloads.expect("the node stopped, and a download still waits");

        assert!(first.unwrap().is_file());
        let error = second.unwrap_err();
        assert!(
            matches!(error.downcast_ref(), Some(HFError::CacheLockTimeout { .. })),
            "{error:#}"
        );
    }
}
