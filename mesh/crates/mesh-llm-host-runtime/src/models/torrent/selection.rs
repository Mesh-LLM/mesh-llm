//! File, quant, shard, and sidecar selection for BitTorrent model downloads.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use mesh_llm_torrent::cache::CommittedCacheFile;
use mesh_llm_torrent::reference::normalize_torrent_path;
use mesh_llm_torrent::{FileSelectionCallback, TorrentCandidate, TorrentFileEntry};
use skippy_model_artifact::{ModelArtifactFile, select_primary_artifact_file};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SelectedTorrentFiles {
    pub(super) primary_file: String,
    pub(super) all_files: Vec<String>,
}

pub(super) fn build_direct_selection(
    candidate: &TorrentCandidate,
    requested_file: Option<&str>,
) -> Result<(Vec<String>, Option<FileSelectionCallback>)> {
    if !candidate.files.is_empty() && candidate.torrent_bytes.is_some() {
        let requested = requested_file.unwrap_or("");
        if let Ok(selected) = select_candidate_files(&candidate.files, requested) {
            return Ok((selected.all_files, None));
        }
        if let Some(file) = requested_file {
            return Ok((vec![normalize_torrent_path(file)], None));
        }
        if candidate.files.len() == 1 {
            return Ok((vec![candidate.files[0].path.clone()], None));
        }
        bail!("multi-file torrent has no recognizable model file; specify --file <path>");
    }

    // Magnet / bt:// without pre-parsed metainfo: resolve files after `list_only` probe.
    let requested_owned = requested_file.map(str::to_string);
    let selector: FileSelectionCallback = Arc::new(move |discovered| {
        let query = requested_owned.as_deref().unwrap_or("");
        if let Ok(selected) = select_candidate_files(discovered, query) {
            return Ok(selected.all_files);
        }
        if let Some(wanted) = requested_owned.as_deref() {
            let norm = normalize_torrent_path(wanted);
            if discovered
                .iter()
                .any(|f| f.path.eq_ignore_ascii_case(&norm))
            {
                return Ok(vec![norm]);
            }
            bail!("file or quant '{wanted}' not found in torrent");
        }
        if discovered.len() == 1 {
            return Ok(vec![discovered[0].path.clone()]);
        }
        bail!("multi-file torrent requires --file <path|quant> to select which model to download")
    });
    Ok((Vec::new(), Some(selector)))
}

/// Match a direct BitTorrent request against already-cached files for an infohash,
/// returning `(primary_path, selected_paths)` so cache hits return only the matching
/// selection (shards + sidecars) rather than unrelated cached files from the same torrent.
pub(super) fn select_matching_cached_files(
    cached: &[CommittedCacheFile],
    requested: Option<&str>,
    default_primary_path: Option<&str>,
) -> Option<(PathBuf, Vec<PathBuf>)> {
    let entries: Vec<TorrentFileEntry> = cached
        .iter()
        .map(|f| TorrentFileEntry {
            path: normalize_torrent_path(&f.relative_path.to_string_lossy()),
            size_bytes: Some(f.size_bytes),
            sha256: Some(f.sha256.clone()),
            merkle_root: None,
        })
        .collect();

    let find_cached_path = |rel: &str| {
        let norm = normalize_torrent_path(rel);
        cached
            .iter()
            .find(|f| {
                normalize_torrent_path(&f.relative_path.to_string_lossy())
                    .eq_ignore_ascii_case(&norm)
            })
            .map(|f| f.path.clone())
    };

    let query = match requested {
        Some(wanted) => wanted,
        None => default_primary_path?,
    };

    if let Ok(selected) = select_candidate_files(&entries, query)
        && let Some(primary) = find_cached_path(&selected.primary_file)
    {
        let mut paths = Vec::with_capacity(selected.all_files.len());
        for rel in &selected.all_files {
            paths.push(find_cached_path(rel)?);
        }
        return Some((primary, paths));
    }

    let exact = find_cached_path(query)?;
    Some((exact.clone(), vec![exact]))
}

pub(super) fn select_primary_committed_file<'a>(
    committed: &'a [CommittedCacheFile],
    explicit_file: Option<&str>,
    target_files: &[String],
) -> Option<&'a CommittedCacheFile> {
    if let Some(wanted) = explicit_file.or_else(|| target_files.first().map(String::as_str)) {
        let norm = normalize_torrent_path(wanted);
        if let Some(found) = committed.iter().find(|f| {
            normalize_torrent_path(&f.relative_path.to_string_lossy()).eq_ignore_ascii_case(&norm)
        }) {
            return Some(found);
        }
    }
    committed
        .iter()
        .find(|f| {
            let name = f.relative_path.to_string_lossy().to_ascii_lowercase();
            name.ends_with(".gguf") && !name.contains("mmproj") && !name.contains("imatrix")
        })
        .or_else(|| {
            committed.iter().find(|f| {
                f.relative_path
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .ends_with(".safetensors")
            })
        })
        .or_else(|| committed.first())
}

pub(super) fn select_candidate_files(
    files: &[TorrentFileEntry],
    requested: &str,
) -> Result<SelectedTorrentFiles> {
    anyhow::ensure!(!files.is_empty(), "torrent lists no files");
    let requested = requested.trim();
    let find_in = |needle: &str| {
        let norm = normalize_torrent_path(needle);
        files
            .iter()
            .find(|e| normalize_torrent_path(&e.path).eq_ignore_ascii_case(&norm))
    };

    let primary_file = if !requested.is_empty()
        && let Some(exact) = find_in(requested)
    {
        exact.path.clone()
    } else {
        let artifacts: Vec<ModelArtifactFile> = files
            .iter()
            .map(|entry| ModelArtifactFile {
                path: entry.path.clone(),
                size_bytes: entry.size_bytes,
                sha256: entry.sha256.clone(),
            })
            .collect();
        let selector = (!requested.is_empty()).then_some(requested);
        select_primary_artifact_file(selector, &artifacts)
            .with_context(|| format!("select '{requested}' from torrent files"))?
            .path
    };

    let mut all_files = expand_primary_shards(&primary_file, files);
    for required in &all_files {
        anyhow::ensure!(
            find_in(required).is_some(),
            "torrent is missing required shard '{required}'"
        );
    }

    append_sidecar_files(&primary_file, files, &mut all_files);

    Ok(SelectedTorrentFiles {
        primary_file,
        all_files,
    })
}

fn expand_primary_shards(primary: &str, files: &[TorrentFileEntry]) -> Vec<String> {
    if let Some(shard) = skippy_model_ref::split_gguf_shard_info(primary)
        && let Ok(total) = shard.total.parse::<u32>()
        && shard.part == "00001"
        && total > 0
    {
        return (1..=total)
            .map(|idx| primary.replace("-00001-of-", &format!("-{idx:05}-of-")))
            .collect();
    }
    if primary.ends_with(".safetensors") || primary == "model.safetensors.index.json" {
        let mut shards: Vec<String> = files
            .iter()
            .filter(|f| f.path.ends_with(".safetensors"))
            .map(|f| f.path.clone())
            .collect();
        if !shards.iter().any(|s| s.eq_ignore_ascii_case(primary)) {
            shards.insert(0, primary.to_string());
        }
        shards.sort();
        shards.dedup();
        return shards;
    }
    vec![primary.to_string()]
}

fn append_sidecar_files(primary: &str, files: &[TorrentFileEntry], all_files: &mut Vec<String>) {
    for optional in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "chat_template.json",
    ] {
        if let Some(entry) = files.iter().find(|e| e.path.eq_ignore_ascii_case(optional))
            && !all_files
                .iter()
                .any(|p| p.eq_ignore_ascii_case(&entry.path))
        {
            all_files.push(entry.path.clone());
        }
    }
    // Include an unambiguous single mmproj sidecar for GGUF models when present.
    if primary.to_ascii_lowercase().ends_with(".gguf") {
        let mmprojs: Vec<&TorrentFileEntry> = files
            .iter()
            .filter(|e| {
                let lower = Path::new(&e.path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                lower.starts_with("mmproj") && lower.ends_with(".gguf")
            })
            .collect();
        if mmprojs.len() == 1
            && !all_files
                .iter()
                .any(|p| p.eq_ignore_ascii_case(&mmprojs[0].path))
        {
            all_files.push(mmprojs[0].path.clone());
        }
    }
}
