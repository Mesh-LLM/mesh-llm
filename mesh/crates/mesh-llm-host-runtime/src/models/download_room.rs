//! Refuses a model download that the disk can't hold.

use super::plugin_cache::is_valid_commit_sha;
use anyhow::{Context, Result, ensure};
use hf_hub::{HFClient, repository::RepoTreeEntry};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

/// How long the Hub gets to say how big the files are.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

/// One file to download: its repository, revision, and path.
pub(super) type WantedFile<'a> = (&'a str, &'a str, &'a str);

/// Refuses a download before it writes anything, when what is left to fetch doesn't fit on the
/// cache's disk. When the Hub doesn't describe the files, the download goes ahead.
pub(super) async fn ensure_room<'a>(
    api: &HFClient,
    label: &str,
    files: impl Iterator<Item = WantedFile<'a>>,
) -> Result<()> {
    let mut missing: BTreeMap<_, Vec<String>> = BTreeMap::new();
    for (repo, revision, file) in files {
        // A branch may have moved since its files were cached, so only the Hub can tell for one.
        let cached = is_valid_commit_sha(revision) && is_cached(api, repo, revision, file).await;
        if !cached {
            missing
                .entry((repo, revision))
                .or_default()
                .push(file.to_string());
        }
    }
    let lookup = tokio::time::timeout(LOOKUP_TIMEOUT, bytes_to_fetch(api, missing)).await;
    let Ok(Ok(needed)) = lookup else {
        return Ok(());
    };
    // The first download creates the cache folder.
    let cache = api.cache_dir();
    let Some(folder) = cache.ancestors().find(|folder| folder.exists()) else {
        return Ok(());
    };
    match skippy_cache::fsinfo::available_bytes(folder) {
        Ok(free) => ensure_fits(label, needed, free, cache),
        Err(_) => Ok(()),
    }
}

/// Reads only the disk.
async fn is_cached(api: &HFClient, repo: &str, revision: &str, file: &str) -> bool {
    let (owner, name) = repo.split_once('/').unwrap_or(("", repo));
    api.model(owner, name)
        .download_file()
        .filename(file)
        .revision(revision)
        .local_files_only(true)
        .send()
        .await
        .is_ok()
}

async fn bytes_to_fetch(
    api: &HFClient,
    missing: BTreeMap<(&str, &str), Vec<String>>,
) -> Result<u64> {
    let mut needed = 0u64;
    for ((repo, revision), files) in missing {
        let (owner, name) = repo.split_once('/').unwrap_or(("", repo));
        let model = api.model(owner, name);
        // The cache is laid out by commit, and a revision is often a branch.
        let info = model.info().revision(revision).send().await?;
        let commit = info.sha.context("the Hub gave no commit")?;
        let entries = model
            .get_paths_info()
            .paths(files)
            .revision(commit.clone())
            .send()
            .await?;
        for entry in entries {
            if let RepoTreeEntry::File {
                path,
                size,
                oid,
                lfs,
                ..
            } = entry
            {
                let blob = lfs.and_then(|lfs| lfs.sha256).unwrap_or(oid);
                needed += model.cached_bytes_to_fetch(&commit, &path, &blob, size)?;
            }
        }
    }
    Ok(needed)
}

fn ensure_fits(label: &str, needed: u64, free: u64, cache: &Path) -> Result<()> {
    let gigabytes = |bytes: u64| format!("{:.1} GB", bytes as f64 / 1e9);
    ensure!(
        needed <= free,
        "not enough disk space to download {label}: it needs {} and the disk holding {} has {} free",
        gigabytes(needed),
        cache.display(),
        gigabytes(free)
    );
    Ok(())
}

#[cfg(test)]
pub(super) mod tests;
