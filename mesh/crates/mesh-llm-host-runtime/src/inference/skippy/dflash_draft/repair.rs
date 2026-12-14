//! Replace damaged split drafts without modifying the cache based on a peer's claim.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use super::{DFlashDraft, draft_fetch_key, fetch_in_background, verify_split_dflash_draft};

pub(super) fn schedule(draft: DFlashDraft, layers: Vec<u32>, snapshot: PathBuf) {
    let key = draft_fetch_key(&draft);
    fetch_in_background(&key, async move {
        let parent = snapshot
            .parent()
            .context("split draft snapshot has no parent")?;
        // Keep the download on the same filesystem so the verified file can
        // replace the snapshot atomically. The shared cache is untouched until then.
        let staging = tempfile::Builder::new()
            .prefix(".dflash-repair-")
            .tempdir_in(parent)?;
        let fresh = fetch_fresh(&draft, staging.path()).await?;
        tokio::task::spawn_blocking(move || {
            let _staging = staging;
            install_replacement(&draft, &layers, fresh, snapshot)
        })
        .await
        .context("join split draft repair")?
    });
}

async fn fetch_fresh(draft: &DFlashDraft, cache_dir: &Path) -> Result<PathBuf> {
    let api = crate::models::build_hf_tokio_api_in(cache_dir.to_path_buf())?;
    let (owner, name) = draft
        .repo
        .split_once('/')
        .context("invalid draft repository")?;
    let repo = api.model(owner, name);
    let metadata = repo
        .get_file_metadata()
        .filepath(&draft.file)
        .revision(&draft.revision)
        .send()
        .await?;
    ensure!(
        metadata.commit_hash.eq_ignore_ascii_case(&draft.revision),
        "Hugging Face returned a different split draft revision"
    );
    ensure!(
        metadata.file_size == 0 || metadata.file_size == draft.bytes,
        "split draft size disagrees with Hugging Face"
    );
    // Hugging Face uses the content SHA-256 as the ETag for LFS files.
    // Other ETags (such as Git blob IDs) are not content digests.
    if metadata.etag.len() == 64 && metadata.etag.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        ensure!(
            metadata.etag.eq_ignore_ascii_case(&draft.sha256),
            "split draft digest disagrees with Hugging Face"
        );
    }
    Ok(repo
        .download_file()
        .filename(&draft.file)
        .revision(&draft.revision)
        .send()
        .await?)
}

fn install_replacement(
    draft: &DFlashDraft,
    layers: &[u32],
    fresh: PathBuf,
    snapshot: PathBuf,
) -> Result<PathBuf> {
    let fresh = verify_split_dflash_draft(draft, layers, fresh)?;
    // The downloader may return a symlink into the temporary cache. Move the
    // data itself and replace only this snapshot entry, leaving any shared blob alone.
    std::fs::rename(fresh.canonicalize()?, &snapshot)
        .with_context(|| format!("replace split DFlash draft {}", snapshot.display()))?;
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_repair_installs_only_a_verified_replacement() {
        let cache = tempfile::tempdir().unwrap();
        let fresh = cache.path().join("download.gguf");
        let good_bytes = super::super::write_split_test_draft(&fresh);
        let snapshot = cache.path().join("draft.gguf");
        std::fs::write(&snapshot, &good_bytes).unwrap();
        let draft = DFlashDraft {
            repo: "meshllm/draft".into(),
            revision: "a".repeat(40),
            file: "draft.gguf".into(),
            sha256: crate::models::artifact_transfer::file_sha256_hex(&fresh).unwrap(),
            bytes: good_bytes.len() as u64,
        };

        let mut wrong = draft.clone();
        wrong.sha256 = "0".repeat(64);
        assert!(install_replacement(&wrong, &[2], fresh.clone(), snapshot.clone()).is_err());
        assert_eq!(std::fs::read(&snapshot).unwrap(), good_bytes);

        std::fs::write(&snapshot, b"truncated").unwrap();
        assert!(install_replacement(&draft, &[3], fresh.clone(), snapshot.clone()).is_err());
        assert_eq!(std::fs::read(&snapshot).unwrap(), b"truncated");

        assert_eq!(
            install_replacement(&draft, &[2], fresh, snapshot.clone()).unwrap(),
            snapshot
        );
        assert_eq!(std::fs::read(&snapshot).unwrap(), good_bytes);
    }
}
