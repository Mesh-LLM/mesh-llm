//! One download at a time for each Hugging Face file.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

type Turns = HashMap<String, Arc<tokio::sync::Mutex<()>>>;

/// Waits while another task of this process downloads `file` of `repo`, and
/// keeps others waiting until the guard drops; the next one finds the file
/// cached. The Hub client's own lock is no help: its second caller gives up
/// after ten seconds.
pub(super) async fn download_turn(repo: &str, file: &str) -> tokio::sync::OwnedMutexGuard<()> {
    static TURNS: LazyLock<Mutex<Turns>> = LazyLock::new(Default::default);
    let turn = {
        let mut turns = TURNS.lock().unwrap_or_else(PoisonError::into_inner);
        turns.retain(|_, turn| Arc::strong_count(turn) > 1);
        turns.entry(format!("{repo}/{file}")).or_default().clone()
    };
    turn.lock_owned().await
}

#[cfg(test)]
mod tests {
    use crate::models::catalog::{
        download_hf_repo_file_with_progress_label, set_download_hf_assets_label_override,
    };
    use serial_test::serial;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    /// Whether downloads of `files` run at the same time. Each waits up to
    /// `bound` for the other.
    async fn overlap(files: [&'static str; 2], bound: Duration) -> bool {
        let directory = tempfile::tempdir().unwrap();
        let met = Arc::new((Mutex::new((0, false)), Condvar::new()));
        // The guards go last: a dropped one would send its download to the Hub.
        let mut downloads = files.map(|file| {
            let label = format!("download-turn-{}-{file}", directory.path().display());
            let path = directory.path().join(file);
            std::fs::write(&path, b"gguf").unwrap();
            let met = met.clone();
            let guard = set_download_hf_assets_label_override(
                label.clone(),
                Arc::new(move |_| {
                    let (state, changed) = &*met;
                    let mut state = state.lock().unwrap();
                    state.0 += 1;
                    state.1 |= state.0 == 2;
                    changed.notify_all();
                    let (mut state, _) = changed
                        .wait_timeout_while(state, bound, |(_, both)| !*both)
                        .unwrap();
                    state.0 -= 1;
                    Ok(vec![path.clone()])
                }),
            );
            let download = tokio::spawn(async move {
                download_hf_repo_file_with_progress_label("org/turn", None, file, &label, false)
                    .await
            });
            (guard, download)
        });
        for (_guard, download) in &mut downloads {
            download.await.unwrap().unwrap();
        }
        met.0.lock().unwrap().1
    }

    // Serial, because other tests swap the process-wide download policy.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn only_downloads_of_the_same_file_wait_for_each_other() {
        assert!(!overlap(["one.gguf"; 2], Duration::from_millis(500)).await);
        assert!(overlap(["one.gguf", "two.gguf"], Duration::from_secs(60)).await);
    }
}
