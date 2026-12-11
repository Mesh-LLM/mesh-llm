use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::reference::{
    normalize_torrent_path, parse_infohash_v1, safe_relative_path, validate_commit_sha,
    validate_sha256,
};
use crate::types::{DownloadedTorrentFile, TorrentDownloadResult};

/// Verified file committed into either the Hugging Face Hub cache or the BitTorrent cache.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommittedCacheFile {
    pub relative_path: PathBuf,
    pub path: PathBuf,
    pub sha256: String,
    pub size_bytes: u64,
}

/// Sidecar metadata written alongside BitTorrent-native (non-HF) cached models.
#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
pub struct BitTorrentCacheMetadata {
    pub infohash_v1: String,
    pub infohash_v2: Option<String>,
    /// Primary relative file chosen by a bare (no `--file`) download of this torrent,
    /// so bare magnet retries only hit cache when the true default selection is cached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_primary_path: Option<String>,
    pub files: Vec<BitTorrentCachedFileEntry>,
}

/// Result of looking up an infohash in MeshLLM's BitTorrent-native cache.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BitTorrentCacheLookup {
    pub files: Vec<CommittedCacheFile>,
    pub default_primary_path: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
pub struct BitTorrentCachedFileEntry {
    pub path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

struct VerifiedStagedFile<'a> {
    file: &'a DownloadedTorrentFile,
    relative_path: PathBuf,
    sha256: String,
}

/// Stream-compute the lowercase hex SHA-256 digest of a file on disk.
pub fn file_sha256_hex(path: &Path) -> Result<String> {
    let mut file =
        fs::File::open(path).with_context(|| format!("open {} for SHA-256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buf)
            .with_context(|| format!("read {} for SHA-256", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verify a staged file's SHA-256 against `expected_sha256`.
/// When `require_expected` is true, fails closed if `expected_sha256` is absent.
pub fn verify_staged_file(file: &DownloadedTorrentFile, require_expected: bool) -> Result<String> {
    let expected = match file.expected_sha256.as_deref() {
        Some(expected) => Some(validate_sha256(expected)?),
        None if require_expected => {
            bail!(
                "refusing to commit {} without an expected SHA-256 digest",
                file.relative_path.display()
            );
        }
        None => None,
    };
    let actual = file_sha256_hex(&file.staged_path)?;
    if let Some(expected) = expected {
        anyhow::ensure!(
            actual == expected,
            "SHA-256 mismatch for {}: expected {expected}, got {actual}",
            file.relative_path.display()
        );
    }
    Ok(actual)
}

/// Format the canonical Hugging Face Hub cache repo directory name (`models--owner--repo`).
pub fn hf_repo_folder_name(repo: &str) -> Result<String> {
    let mut parts = repo.split('/');
    let Some(owner) = parts.next() else {
        bail!("invalid HF repo '{repo}': missing owner");
    };
    let Some(name) = parts.next() else {
        bail!("invalid HF repo '{repo}': expected owner/repo");
    };
    anyhow::ensure!(
        parts.next().is_none() && is_safe_repo_component(owner) && is_safe_repo_component(name),
        "invalid HF repo '{repo}': components must be safe path segments"
    );
    Ok(format!("models--{owner}--{name}"))
}

/// Look up already-cached files and metadata for a verified v1 `infohash_v1` in `bt_cache_dir`.
/// Returns valid entries present on disk with matching byte lengths (returns `None` if no valid
/// cached files exist for this infohash).
pub fn lookup_cached_bt(bt_cache_dir: &Path, infohash_v1: &str) -> Option<BitTorrentCacheLookup> {
    let infohash = parse_infohash_v1(infohash_v1).ok()?;
    let torrent_root = bt_cache_dir.join(&infohash);
    let meta_bytes = fs::read(torrent_root.join("torrent-meta.json")).ok()?;
    let meta: BitTorrentCacheMetadata = serde_json::from_slice(&meta_bytes).ok()?;
    if !meta.infohash_v1.eq_ignore_ascii_case(&infohash) || meta.files.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(meta.files.len());
    for entry in meta.files {
        let Ok(rel) = safe_relative_path(&entry.path) else {
            continue;
        };
        let Ok(sha256) = validate_sha256(&entry.sha256) else {
            continue;
        };
        let path = torrent_root.join(&rel);
        let Ok(md) = fs::metadata(&path) else {
            continue;
        };
        if !md.is_file() || md.len() != entry.size_bytes {
            continue;
        }
        out.push(CommittedCacheFile {
            relative_path: rel,
            path,
            sha256,
            size_bytes: entry.size_bytes,
        });
    }
    if out.is_empty() {
        return None;
    }
    let default_primary_path = meta.default_primary_path.filter(|primary| {
        let primary_norm = normalize_torrent_path(primary);
        out.iter()
            .any(|f| normalize_torrent_path(&f.relative_path.to_string_lossy()) == primary_norm)
    });
    Some(BitTorrentCacheLookup {
        files: out,
        default_primary_path,
    })
}

/// Convenience wrapper returning only the cached files for a verified v1 `infohash_v1`.
pub fn lookup_cached_bt_files(
    bt_cache_dir: &Path,
    infohash_v1: &str,
) -> Option<Vec<CommittedCacheFile>> {
    lookup_cached_bt(bt_cache_dir, infohash_v1).map(|lookup| lookup.files)
}

/// Verify ALL staged files first (fail-closed on missing or mismatched SHA-256),
/// then atomically install them into the canonical Hugging Face Hub cache layout:
/// `<hf_cache_dir>/models--<owner>--<repo>/blobs/<sha256>` +
/// `<hf_cache_dir>/models--<owner>--<repo>/snapshots/<commit>/<relative_path>`.
pub fn commit_to_hf_cache(
    hf_cache_dir: &Path,
    repo: &str,
    revision: &str,
    download: &TorrentDownloadResult,
    update_main_ref_if_absent: bool,
) -> Result<Vec<CommittedCacheFile>> {
    anyhow::ensure!(
        !download.files.is_empty(),
        "cannot commit empty BitTorrent download to HF cache"
    );
    let repo_folder = hf_repo_folder_name(repo)?;
    let commit_sha = validate_commit_sha(revision)
        .with_context(|| format!("HF cache commit requires a 40-char commit SHA for {repo}"))?;

    // Phase 1: Verify every file before touching the cache (atomic across shards).
    let verified = verify_all_staged_files(&download.files, true)?;

    // Phase 2: Install verified blobs and snapshot links.
    let repo_root = hf_cache_dir.join(repo_folder);
    let blobs_dir = repo_root.join("blobs");
    let snapshot_root = repo_root.join("snapshots").join(&commit_sha);
    fs::create_dir_all(&blobs_dir)
        .with_context(|| format!("create HF blobs dir {}", blobs_dir.display()))?;
    fs::create_dir_all(&snapshot_root)
        .with_context(|| format!("create HF snapshot dir {}", snapshot_root.display()))?;

    let mut committed = Vec::with_capacity(verified.len());
    for item in verified {
        let blob_path = blobs_dir.join(&item.sha256);
        install_file_atomically(&item.file.staged_path, &blob_path)?;

        let snapshot_path = snapshot_root.join(&item.relative_path);
        if let Some(parent) = snapshot_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create snapshot parent {}", parent.display()))?;
        }
        link_snapshot_to_blob(&snapshot_path, &blob_path, &item.relative_path)?;
        let size_bytes = fs::metadata(&blob_path)
            .map(|m| m.len())
            .unwrap_or(item.file.size_bytes);
        committed.push(CommittedCacheFile {
            relative_path: item.relative_path,
            path: snapshot_path,
            sha256: item.sha256,
            size_bytes,
        });
    }

    if update_main_ref_if_absent {
        let refs_dir = repo_root.join("refs");
        let main_ref = refs_dir.join("main");
        if !main_ref.exists() {
            fs::create_dir_all(&refs_dir)
                .with_context(|| format!("create HF refs dir {}", refs_dir.display()))?;
            if let Err(error) = fs::write(&main_ref, &commit_sha) {
                tracing::warn!(
                    path = %main_ref.display(),
                    "failed to write HF refs/main pointer: {error}"
                );
            }
        }
    }

    Ok(committed)
}

/// Verify ALL staged files first, then commit into MeshLLM's BitTorrent-native cache
/// keyed strictly by the verified v1 `infohash_v1`:
/// `<bt_cache_dir>/<infohash_v1>/<relative_path>` + merged `torrent-meta.json`.
///
/// Pass `default_primary_path` when this download was a bare (no `--file`) selection so
/// subsequent bare magnet runs can safely hit cache without confusing an earlier partial
/// `--file` download for the torrent's default primary file.
pub fn commit_to_bt_cache(
    bt_cache_dir: &Path,
    download: &TorrentDownloadResult,
    default_primary_path: Option<&str>,
) -> Result<Vec<CommittedCacheFile>> {
    anyhow::ensure!(
        !download.files.is_empty(),
        "cannot commit empty BitTorrent download to BT cache"
    );
    let infohash_v1 = parse_infohash_v1(&download.infohash_v1)?;

    // Phase 1: Verify every file before installing anything.
    let verified = verify_all_staged_files(&download.files, false)?;

    // Phase 2: Install verified files and merge into torrent-meta.json atomically.
    let torrent_root = bt_cache_dir.join(&infohash_v1);
    fs::create_dir_all(&torrent_root)
        .with_context(|| format!("create BitTorrent cache dir {}", torrent_root.display()))?;

    let mut committed = Vec::with_capacity(verified.len());
    let mut new_entries = Vec::with_capacity(verified.len());
    for item in verified {
        let dest = torrent_root.join(&item.relative_path);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create destination parent {}", parent.display()))?;
        }
        install_file_atomically(&item.file.staged_path, &dest)?;
        let size_bytes = fs::metadata(&dest)
            .map(|m| m.len())
            .unwrap_or(item.file.size_bytes);
        new_entries.push(BitTorrentCachedFileEntry {
            path: normalize_torrent_path(&item.relative_path.to_string_lossy()),
            size_bytes,
            sha256: item.sha256.clone(),
        });
        committed.push(CommittedCacheFile {
            relative_path: item.relative_path,
            path: dest,
            sha256: item.sha256,
            size_bytes,
        });
    }

    let meta_path = torrent_root.join("torrent-meta.json");
    let existing = load_existing_bt_metadata(&torrent_root, &meta_path, &infohash_v1);
    let merged_files = merge_bt_meta_files(
        existing.as_ref().map(|m| m.files.as_slice()).unwrap_or(&[]),
        new_entries,
    );
    let merged_default_primary = default_primary_path
        .map(normalize_torrent_path)
        .or_else(|| {
            existing
                .as_ref()
                .and_then(|m| m.default_primary_path.clone())
        });
    let merged_v2 = download
        .infohash_v2
        .clone()
        .or_else(|| existing.and_then(|m| m.infohash_v2));

    let meta = BitTorrentCacheMetadata {
        infohash_v1,
        infohash_v2: merged_v2,
        default_primary_path: merged_default_primary,
        files: merged_files,
    };
    let meta_bytes =
        serde_json::to_vec_pretty(&meta).context("serialize torrent cache metadata")?;
    let tmp_meta = torrent_root.join(format!("torrent-meta.json.{}.tmp", unique_tmp_suffix()));
    fs::write(&tmp_meta, meta_bytes).with_context(|| format!("write {}", tmp_meta.display()))?;
    fs::rename(&tmp_meta, &meta_path).with_context(|| format!("commit {}", meta_path.display()))?;

    Ok(committed)
}

fn load_existing_bt_metadata(
    torrent_root: &Path,
    meta_path: &Path,
    infohash_v1: &str,
) -> Option<BitTorrentCacheMetadata> {
    let bytes = fs::read(meta_path).ok()?;
    let mut meta: BitTorrentCacheMetadata = serde_json::from_slice(&bytes).ok()?;
    if !meta.infohash_v1.eq_ignore_ascii_case(infohash_v1) {
        return None;
    }
    meta.files.retain(|entry| {
        let Ok(rel) = safe_relative_path(&entry.path) else {
            return false;
        };
        let path = torrent_root.join(rel);
        fs::metadata(&path).is_ok_and(|md| md.is_file() && md.len() == entry.size_bytes)
    });
    Some(meta)
}

fn merge_bt_meta_files(
    existing: &[BitTorrentCachedFileEntry],
    updates: Vec<BitTorrentCachedFileEntry>,
) -> Vec<BitTorrentCachedFileEntry> {
    let mut merged = existing.to_vec();
    for entry in updates {
        let norm = normalize_torrent_path(&entry.path);
        if let Some(slot) = merged
            .iter_mut()
            .find(|prev| normalize_torrent_path(&prev.path) == norm)
        {
            *slot = entry;
        } else {
            merged.push(entry);
        }
    }
    merged.sort_by(|a, b| a.path.cmp(&b.path));
    merged
}

fn unique_tmp_suffix() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}-{nanos}", std::process::id())
}

const MAX_PARALLEL_VERIFY_THREADS: usize = 4;

fn verify_all_staged_files<'a>(
    files: &'a [DownloadedTorrentFile],
    require_expected_sha256: bool,
) -> Result<Vec<VerifiedStagedFile<'a>>> {
    if files.len() <= 1 {
        let mut verified = Vec::with_capacity(files.len());
        for file in files {
            let relative_path = safe_relative_path(&file.relative_path.to_string_lossy())?;
            let sha256 = verify_staged_file(file, require_expected_sha256)?;
            verified.push(VerifiedStagedFile {
                file,
                relative_path,
                sha256,
            });
        }
        return Ok(verified);
    }

    // Verify multi-shard downloads in bounded parallel batches to saturate NVMe read
    // bandwidth without spawning unbounded OS threads.
    let mut verified = Vec::with_capacity(files.len());
    for batch in files.chunks(MAX_PARALLEL_VERIFY_THREADS) {
        let batch_results: Vec<Result<VerifiedStagedFile<'a>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = batch
                .iter()
                .map(|file| {
                    scope.spawn(move || {
                        let relative_path =
                            safe_relative_path(&file.relative_path.to_string_lossy())?;
                        let sha256 = verify_staged_file(file, require_expected_sha256)?;
                        Ok(VerifiedStagedFile {
                            file,
                            relative_path,
                            sha256,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("SHA-256 worker thread panicked")))
                })
                .collect()
        });
        for item in batch_results {
            verified.push(item?);
        }
    }
    Ok(verified)
}

fn is_safe_repo_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && component
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn install_file_atomically(src: &Path, dest: &Path) -> Result<()> {
    if dest.exists() {
        return Ok(());
    }
    if fs::rename(src, dest).is_ok() {
        return Ok(());
    }
    let tmp_dest = dest.with_extension("bt-tmp");
    fs::copy(src, &tmp_dest)
        .with_context(|| format!("copy {} to {}", src.display(), tmp_dest.display()))?;
    fs::rename(&tmp_dest, dest)
        .with_context(|| format!("rename {} to {}", tmp_dest.display(), dest.display()))?;
    let _ = fs::remove_file(src);
    Ok(())
}

fn link_snapshot_to_blob(snapshot_path: &Path, blob_path: &Path, rel: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        let depth = rel.components().count();
        let mut target = PathBuf::new();
        for _ in 0..=depth {
            target.push("..");
        }
        target.push("blobs");
        if let Some(blob_name) = blob_path.file_name() {
            target.push(blob_name);
        }
        let parent = snapshot_path
            .parent()
            .context("snapshot path has no parent directory")?;
        let base = snapshot_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("snapshot");
        let tmp_link = parent.join(format!(".{base}.{}.tmp-link", unique_tmp_suffix()));
        std::os::unix::fs::symlink(&target, &tmp_link)
            .with_context(|| format!("symlink {} -> {}", tmp_link.display(), target.display()))?;
        if let Err(err) = fs::rename(&tmp_link, snapshot_path) {
            let _ = fs::remove_file(&tmp_link);
            return Err(err).with_context(|| {
                format!(
                    "replace snapshot symlink {} -> {}",
                    snapshot_path.display(),
                    target.display()
                )
            });
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = rel;
        if snapshot_path.symlink_metadata().is_ok() {
            let _ = fs::remove_file(snapshot_path);
        }
        if fs::hard_link(blob_path, snapshot_path).is_err() {
            fs::copy(blob_path, snapshot_path).with_context(|| {
                format!(
                    "copy blob {} to snapshot {}",
                    blob_path.display(),
                    snapshot_path.display()
                )
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const VALID_COMMIT: &str = "a6adef130ffb23ddaf1a62fec9dced968c9bc482";
    const VALID_INFOHASH_V1: &str = "018f47fc28a3b1adec4295351b4f15415b9ebdb5";

    #[test]
    fn commits_verified_file_into_hf_cache_layout() {
        let dir = tempfile::tempdir().unwrap();
        let staging = dir.path().join("staging");
        fs::create_dir_all(&staging).unwrap();
        let payload = b"gguf-mock-weights-payload";
        let staged_file = staging.join("model-Q4_K_M.gguf");
        fs::write(&staged_file, payload).unwrap();
        let expected_sha = file_sha256_hex(&staged_file).unwrap();

        let download = TorrentDownloadResult {
            infohash_v1: VALID_INFOHASH_V1.to_string(),
            infohash_v2: None,
            staging_dir: staging,
            files: vec![DownloadedTorrentFile {
                relative_path: PathBuf::from("model-Q4_K_M.gguf"),
                staged_path: staged_file,
                size_bytes: payload.len() as u64,
                expected_sha256: Some(expected_sha.clone()),
            }],
            total_bytes: payload.len() as u64,
            elapsed: Duration::from_secs(1),
        };

        let hf_cache = dir.path().join("hf-cache");
        let committed =
            commit_to_hf_cache(&hf_cache, "org/demo-GGUF", VALID_COMMIT, &download, true).unwrap();

        assert_eq!(committed.len(), 1);
        let blob = hf_cache
            .join("models--org--demo-GGUF")
            .join("blobs")
            .join(&expected_sha);
        assert!(blob.is_file());
        assert_eq!(fs::read(&committed[0].path).unwrap(), payload);
        assert_eq!(
            fs::read_to_string(hf_cache.join("models--org--demo-GGUF/refs/main")).unwrap(),
            VALID_COMMIT
        );
    }

    #[test]
    fn rejects_missing_sha256_for_hf_cache_commit() {
        let dir = tempfile::tempdir().unwrap();
        let staged_file = dir.path().join("model.gguf");
        fs::write(&staged_file, b"unverified").unwrap();

        let download = TorrentDownloadResult {
            infohash_v1: VALID_INFOHASH_V1.to_string(),
            infohash_v2: None,
            staging_dir: dir.path().to_path_buf(),
            files: vec![DownloadedTorrentFile {
                relative_path: PathBuf::from("model.gguf"),
                staged_path: staged_file,
                size_bytes: 10,
                expected_sha256: None,
            }],
            total_bytes: 10,
            elapsed: Duration::from_secs(1),
        };

        let hf_cache = dir.path().join("hf");
        let err =
            commit_to_hf_cache(&hf_cache, "org/demo", VALID_COMMIT, &download, false).unwrap_err();
        assert!(format!("{err:#}").contains("without an expected SHA-256"));
        assert!(!hf_cache.exists());
    }

    #[test]
    fn partial_shard_sha256_mismatch_leaves_nothing_installed() {
        let dir = tempfile::tempdir().unwrap();
        let shard1 = dir.path().join("m-00001-of-00002.gguf");
        let shard2 = dir.path().join("m-00002-of-00002.gguf");
        fs::write(&shard1, b"good-shard-1").unwrap();
        fs::write(&shard2, b"corrupted-shard-2").unwrap();
        let good_sha = file_sha256_hex(&shard1).unwrap();

        let download = TorrentDownloadResult {
            infohash_v1: VALID_INFOHASH_V1.to_string(),
            infohash_v2: None,
            staging_dir: dir.path().to_path_buf(),
            files: vec![
                DownloadedTorrentFile {
                    relative_path: PathBuf::from("m-00001-of-00002.gguf"),
                    staged_path: shard1,
                    size_bytes: 12,
                    expected_sha256: Some(good_sha),
                },
                DownloadedTorrentFile {
                    relative_path: PathBuf::from("m-00002-of-00002.gguf"),
                    staged_path: shard2,
                    size_bytes: 17,
                    expected_sha256: Some("0".repeat(64)),
                },
            ],
            total_bytes: 29,
            elapsed: Duration::from_secs(1),
        };

        let hf_cache = dir.path().join("hf-atomic");
        let err =
            commit_to_hf_cache(&hf_cache, "org/demo", VALID_COMMIT, &download, true).unwrap_err();
        assert!(format!("{err:#}").contains("SHA-256 mismatch"));
        assert!(
            !hf_cache.exists(),
            "failed multi-shard commit must leave nothing installed"
        );
    }

    #[test]
    fn rejects_non_commit_revision_for_hf_cache() {
        let dir = tempfile::tempdir().unwrap();
        let staged = dir.path().join("m.gguf");
        fs::write(&staged, b"x").unwrap();
        let sha = file_sha256_hex(&staged).unwrap();
        let download = TorrentDownloadResult {
            infohash_v1: VALID_INFOHASH_V1.to_string(),
            infohash_v2: None,
            staging_dir: dir.path().to_path_buf(),
            files: vec![DownloadedTorrentFile {
                relative_path: PathBuf::from("m.gguf"),
                staged_path: staged,
                size_bytes: 1,
                expected_sha256: Some(sha),
            }],
            total_bytes: 1,
            elapsed: Duration::from_secs(1),
        };
        assert!(
            commit_to_hf_cache(&dir.path().join("hf"), "org/demo", "main", &download, false)
                .is_err()
        );
        assert!(
            commit_to_hf_cache(&dir.path().join("hf"), "org/demo", "a/b", &download, false)
                .is_err()
        );
    }

    #[test]
    fn bt_cache_keys_by_verified_v1_infohash_and_supports_lookup() {
        let dir = tempfile::tempdir().unwrap();
        let staged = dir.path().join("model.gguf");
        fs::write(&staged, b"weights").unwrap();
        let sha = file_sha256_hex(&staged).unwrap();

        let download = TorrentDownloadResult {
            infohash_v1: VALID_INFOHASH_V1.to_string(),
            infohash_v2: Some("b".repeat(64)),
            staging_dir: dir.path().to_path_buf(),
            files: vec![DownloadedTorrentFile {
                relative_path: PathBuf::from("model.gguf"),
                staged_path: staged,
                size_bytes: 7,
                expected_sha256: None,
            }],
            total_bytes: 7,
            elapsed: Duration::from_secs(1),
        };

        let bt_cache = dir.path().join("bt");
        let committed = commit_to_bt_cache(&bt_cache, &download, Some("model.gguf")).unwrap();
        assert_eq!(committed.len(), 1);
        assert!(
            bt_cache
                .join(VALID_INFOHASH_V1)
                .join("model.gguf")
                .is_file()
        );
        assert!(
            !bt_cache.join("b".repeat(64)).exists(),
            "unverified v2 infohash must not be used as cache key"
        );

        let hit = lookup_cached_bt(&bt_cache, VALID_INFOHASH_V1).expect("cache hit");
        assert_eq!(hit.files.len(), 1);
        assert_eq!(hit.files[0].sha256, sha);
        assert_eq!(hit.default_primary_path.as_deref(), Some("model.gguf"));

        // Committing a second file from the same infohash must merge torrent-meta.json
        // instead of overwriting the first file's entry.
        let staged_b = dir.path().join("model-q8.gguf");
        fs::write(&staged_b, b"weights-q8").unwrap();
        let sha_b = file_sha256_hex(&staged_b).unwrap();
        let download_b = TorrentDownloadResult {
            infohash_v1: VALID_INFOHASH_V1.to_string(),
            infohash_v2: None,
            staging_dir: dir.path().to_path_buf(),
            files: vec![DownloadedTorrentFile {
                relative_path: PathBuf::from("model-q8.gguf"),
                staged_path: staged_b,
                size_bytes: 10,
                expected_sha256: None,
            }],
            total_bytes: 10,
            elapsed: Duration::from_secs(1),
        };
        commit_to_bt_cache(&bt_cache, &download_b, None).unwrap();
        let merged = lookup_cached_bt(&bt_cache, VALID_INFOHASH_V1).expect("merged cache hit");
        assert_eq!(merged.files.len(), 2);
        assert_eq!(merged.default_primary_path.as_deref(), Some("model.gguf"));
        assert!(merged.files.iter().any(|f| f.sha256 == sha));
        assert!(merged.files.iter().any(|f| f.sha256 == sha_b));
    }
}
