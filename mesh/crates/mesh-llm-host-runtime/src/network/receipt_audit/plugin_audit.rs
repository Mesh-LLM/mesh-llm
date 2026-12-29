//! Receipt-audit integration with configured `model_source.v1` plugins.
//!
//! Keeps ordinary cold receipt audits on sparse byte-range reads
//! (`SparseCopy` + `read_range`), pins plugin-only audits to the
//! branch-attesting provider with strict commit and per-shard digest checks on
//! both cache hits and fresh downloads, and gates full multi-shard audit
//! downloads behind `[downloads].allow_full_audit_downloads = true`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use skippy_receipt_audit::claimed_file::{self, HfFile, NotOnBranch};
use skippy_receipts::shards::shard_files;
use skippy_receipts::sparse_copy::eviction::evict;
use skippy_receipts::sparse_copy::{RangeFetch, RemoteIdentity, SparseCopy};
use skippy_receipts::weights::limits::AUDIT_FETCH_BUDGET;
use skippy_receipts::weights::{ByteSource, WeightFile};

use crate::models::download_policy;
use crate::models::plugin_cache::{
    CommittedRepoFiles, is_valid_commit_sha, is_valid_sha256_hex, validate_relative_path,
};
use crate::models::resolve::source_chain::{
    PluginRepoFetchOptions, fetch_hf_expected_sha256_map, fetch_repo_files_via_plugin,
    find_verified_cached_repo_files, read_repo_range_bytes_via_plugin,
};
use crate::plugin::ModelSourceRangeRead;
use crate::plugin::model_source::{
    MODEL_SOURCE_AUDIT_FETCH_TIMEOUT, MODEL_SOURCE_METADATA_TIMEOUT,
};

/// Provider attestation captured from `model_source.v1` `describe` during
/// plugin-only receipt audits.
#[derive(Clone, Debug)]
pub(super) struct PluginBranchAttestation {
    pub(super) plugin_name: String,
    pub(super) repo: String,
    pub(super) revision: String,
    pub(super) file_digests: BTreeMap<String, String>,
    pub(super) file_sizes: BTreeMap<String, u64>,
}

impl PluginBranchAttestation {
    pub(super) fn matches_file(&self, file: &HfFile) -> bool {
        self.repo.eq_ignore_ascii_case(&file.repo)
            && self.revision.eq_ignore_ascii_case(&file.revision)
    }

    fn has_digests_for_all(&self, required_rel: &[String]) -> bool {
        required_rel
            .iter()
            .all(|rel| self.file_digests.contains_key(rel))
    }
}

thread_local! {
    /// Captures the branch-attesting provider returned by
    /// `check_on_branch_via_sources` when called through the `OnBranch` hook.
    static LAST_BRANCH_ATTESTATION: RefCell<Option<PluginBranchAttestation>> =
        const { RefCell::new(None) };
    /// Carries the active branch-attesting provider into `open_from_hub` so a
    /// plugin-only audit never switches providers or skips digest verification.
    static ACTIVE_BRANCH_ATTESTATION: RefCell<Option<PluginBranchAttestation>> =
        const { RefCell::new(None) };
}

pub(super) fn clear_captured_branch_attestation() {
    LAST_BRANCH_ATTESTATION.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub(super) fn take_captured_branch_attestation() -> Option<PluginBranchAttestation> {
    LAST_BRANCH_ATTESTATION.with(|slot| slot.borrow_mut().take())
}

fn record_captured_branch_attestation(attestation: PluginBranchAttestation) {
    LAST_BRANCH_ATTESTATION.with(|slot| {
        *slot.borrow_mut() = Some(attestation);
    });
}

pub(super) struct ActiveBranchAttestationGuard {
    previous: Option<PluginBranchAttestation>,
}

impl ActiveBranchAttestationGuard {
    pub(super) fn install(attestation: Option<PluginBranchAttestation>) -> Self {
        let previous =
            ACTIVE_BRANCH_ATTESTATION.with(|slot| slot.borrow_mut().replace_with(attestation));
        Self { previous }
    }
}

impl Drop for ActiveBranchAttestationGuard {
    fn drop(&mut self) {
        let prev = self.previous.take();
        ACTIVE_BRANCH_ATTESTATION.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

trait OptionReplaceExt<T> {
    fn replace_with(&mut self, value: Option<T>) -> Option<T>;
}

impl<T> OptionReplaceExt<T> for Option<T> {
    fn replace_with(&mut self, value: Option<T>) -> Option<T> {
        std::mem::replace(self, value)
    }
}

fn active_branch_attestation_for(file: &HfFile) -> Option<PluginBranchAttestation> {
    ACTIVE_BRANCH_ATTESTATION.with(|slot| {
        slot.borrow()
            .as_ref()
            .filter(|att| att.matches_file(file))
            .cloned()
    })
}

/// Open `file` for receipt auditing following `[downloads].sources`, using
/// Hugging Face sparse reads when configured and keeping plugin audits on
/// verified cache hits or sparse `read_range` copies unless full audit
/// downloads are explicitly opted in.
pub(crate) fn open_claimed_file_via_sources(
    file: &HfFile,
    cache_root: &Path,
) -> Result<claimed_file::ClaimedFile> {
    let sources = download_policy::effective_sources_for_target(None, Some(&file.repo));
    let hf_configured = sources
        .iter()
        .any(|source| download_policy::is_huggingface_source(source));

    if !hf_configured {
        return open_plugin_only_claimed_file(&sources, file, cache_root);
    }

    let mut last_error: Option<anyhow::Error> = None;
    for source in &sources {
        let opened = if download_policy::is_huggingface_source(source) {
            match claimed_file::open_remote(file, cache_root) {
                Ok(claimed) => Ok(claimed),
                Err(err) => {
                    if !super::claimed_models::should_fallback_audit_hf_error(&err) {
                        return Err(err);
                    }
                    Err(err)
                }
            }
        } else {
            open_hf_fallback_from_plugin(source, &sources, file, cache_root)
        };
        match opened {
            Ok(claimed) => return Ok(claimed),
            Err(err) => last_error = Some(err),
        }
    }

    Err(last_error
        .unwrap_or_else(|| anyhow::anyhow!("No configured download source could open {file}")))
}

fn open_plugin_only_claimed_file(
    sources: &[String],
    file: &HfFile,
    cache_root: &Path,
) -> Result<claimed_file::ClaimedFile> {
    if let Some(attestation) = active_branch_attestation_for(file) {
        if !sources
            .iter()
            .any(|source| source.eq_ignore_ascii_case(&attestation.plugin_name))
        {
            bail!(
                "Branch-attesting model source plugin '{}' is no longer configured for {}",
                attestation.plugin_name,
                file.repo
            );
        }
        return open_from_plugin_only_provider(
            &attestation.plugin_name,
            sources,
            file,
            cache_root,
            Some(&attestation),
        );
    }

    let mut last_error: Option<anyhow::Error> = None;
    for source in sources {
        match open_from_plugin_only_provider(source, sources, file, cache_root, None) {
            Ok(claimed) => return Ok(claimed),
            Err(err) => last_error = Some(err),
        }
    }

    Err(last_error
        .unwrap_or_else(|| anyhow::anyhow!("No configured download source could open {file}")))
}

/// Checks commit membership on `branch` following `[downloads].sources`.
///
/// Option A trust model:
/// - Whenever `"huggingface"` is in `[downloads].sources`, branch membership is
///   verified exclusively against Hugging Face (never falling back to a
///   plugin's `branch_contains_commit` claim).
/// - In explicit plugin-only mode (`"huggingface"` omitted, e.g. an air-gapped
///   private corporate registry or local NAS), configured `model_source.v1`
///   plugins that declare `supports_describe` are consulted, verifying that
///   `description.revision` matches the claimed commit and failing closed on
///   `Some(false)` (`NotOnBranch`) or `None`.
pub(crate) fn check_on_branch_via_sources(file: &HfFile, branch: &str) -> Result<()> {
    clear_captured_branch_attestation();
    let sources = download_policy::effective_sources_for_target(None, Some(&file.repo));
    let hf_configured = sources
        .iter()
        .any(|source| download_policy::is_huggingface_source(source));
    if hf_configured {
        return claimed_file::check_on_branch(file, branch);
    }

    let mut last_error: Option<anyhow::Error> = None;
    for source in &sources {
        match describe_plugin_commit_for_audit(source, file, Some(branch)) {
            Ok(attestation) => {
                record_captured_branch_attestation(attestation);
                return Ok(());
            }
            Err(err) => {
                if NotOnBranch::caused(&err) {
                    return Err(err);
                }
                last_error = Some(err);
            }
        }
    }

    Err(last_error.unwrap_or_else(|| {
        anyhow::anyhow!("No configured download source could verify {file} on branch {branch}")
    }))
}

fn describe_plugin_commit_for_audit(
    plugin_name: &str,
    file: &HfFile,
    branch: Option<&str>,
) -> Result<PluginBranchAttestation> {
    if download_policy::is_offline_mode() {
        bail!("Cannot describe audit model {file} via plugin in offline mode (HF_HUB_OFFLINE=1)");
    }
    validate_pinned_audit_file(file)?;
    let (manager, handle) = download_policy::active_plugin_manager_and_handle().with_context(
        || {
            format!(
                "Model source plugin '{plugin_name}' is configured for receipt audit but no plugin runtime is active"
            )
        },
    )?;
    let plugin = handle
        .block_on(manager.ensure_model_source_plugin(plugin_name))?
        .with_context(|| {
            format!(
                "Configured model source '{plugin_name}' is not an installed model_source.v1 plugin"
            )
        })?;
    if !plugin.available || !plugin.supports_describe {
        bail!(
            "Model source plugin '{}' is unavailable or does not support describe for receipt audit",
            plugin.plugin_name
        );
    }
    let description = handle.block_on(manager.model_source_describe(
        &plugin.plugin_name,
        &file.repo,
        Some(&file.revision),
        branch,
        MODEL_SOURCE_METADATA_TIMEOUT,
    ))?;

    if let Some(branch) = branch {
        match description.branch_contains_commit {
            Some(true) => {}
            Some(false) => {
                return Err(NotOnBranch::new(format!(
                    "model source plugin '{}' reported commit {} of {} is not on branch {branch}",
                    plugin.plugin_name, file.revision, file.repo
                ))
                .into());
            }
            None => bail!(
                "Model source plugin '{}' could not verify whether {} is in history of branch {branch}",
                plugin.plugin_name,
                file.revision
            ),
        }
    }

    let described_revision = description
        .revision
        .as_deref()
        .map(str::trim)
        .filter(|rev| is_valid_commit_sha(rev))
        .with_context(|| {
            format!(
                "Model source plugin '{}' describe response for {} omitted a valid 40-hex commit revision",
                plugin.plugin_name, file.repo
            )
        })?;
    if !described_revision.eq_ignore_ascii_case(&file.revision) {
        bail!(
            "Model source plugin '{}' described commit {} instead of claimed commit {} for {}",
            plugin.plugin_name,
            described_revision,
            file.revision,
            file.repo
        );
    }

    let mut file_digests = BTreeMap::new();
    let mut file_sizes = BTreeMap::new();
    for entry in description.files {
        if let Ok(rel) = validate_relative_path(&entry.path) {
            if let Some(sha) = entry.sha256.as_deref()
                && is_valid_sha256_hex(sha)
            {
                file_digests.insert(rel.clone(), sha.to_ascii_lowercase());
            }
            if let Some(size) = entry.size_bytes
                && size > 0
            {
                file_sizes.insert(rel, size);
            }
        }
    }

    Ok(PluginBranchAttestation {
        plugin_name: plugin.plugin_name,
        repo: file.repo.clone(),
        revision: file.revision.to_ascii_lowercase(),
        file_digests,
        file_sizes,
    })
}

fn open_hf_fallback_from_plugin(
    plugin_name: &str,
    effective_sources: &[String],
    file: &HfFile,
    cache_root: &Path,
) -> Result<claimed_file::ClaimedFile> {
    if download_policy::is_offline_mode() {
        bail!("Cannot fetch audit model {file} via plugin in offline mode (HF_HUB_OFFLINE=1)");
    }
    validate_pinned_audit_file(file)?;
    let shard_names = split_shards_for_audit(&file.file)?;
    let required_files = shard_names.unwrap_or_else(|| vec![file.file.clone()]);
    let (_, handle) = download_policy::active_plugin_manager_and_handle().with_context(|| {
        format!(
            "Model source plugin '{plugin_name}' is configured for receipt audit but no plugin runtime is active"
        )
    })?;

    // Option A trust model: when Hugging Face is in `[downloads].sources`,
    // require authoritative LFS SHA-256 digests from Hugging Face so a plugin
    // (such as a public torrent index) cannot forge weights for an HF repo.
    let host_expected_sha256 = handle
        .block_on(fetch_hf_expected_sha256_map(
            &file.repo,
            &file.revision,
            &required_files,
        ))
        .with_context(|| {
            format!(
                "Cannot audit {file} via plugin '{plugin_name}': failed to obtain authoritative SHA-256 digests from Hugging Face"
            )
        })?;

    if let Some(committed) = handle.block_on(find_verified_cached_repo_files(
        &file.repo,
        &file.revision,
        &required_files,
        &host_expected_sha256,
    ))? {
        return open_local_verified_claimed_file(file, plugin_name, &committed, cache_root);
    }

    if !download_policy::allow_full_audit_downloads() {
        bail!(
            "Cold receipt audit fallback for {file} via plugin '{plugin_name}' requires downloading full model shards to verify Hugging Face LFS SHA-256 digests, which is disabled by default; set [downloads].allow_full_audit_downloads = true to allow full audit downloads"
        );
    }

    let (committed, _) = handle.block_on(fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name,
        effective_sources,
        repo: &file.repo,
        revision: Some(&file.revision),
        requested_files: &required_files,
        host_expected_sha256: &host_expected_sha256,
        require_host_digests: true,
        timeout: MODEL_SOURCE_AUDIT_FETCH_TIMEOUT,
    }))?;
    open_local_verified_claimed_file(file, plugin_name, &committed, cache_root)
}

fn open_from_plugin_only_provider(
    plugin_name: &str,
    effective_sources: &[String],
    file: &HfFile,
    cache_root: &Path,
    branch_attestation: Option<&PluginBranchAttestation>,
) -> Result<claimed_file::ClaimedFile> {
    if download_policy::is_offline_mode() {
        bail!("Cannot fetch audit model {file} via plugin in offline mode (HF_HUB_OFFLINE=1)");
    }
    validate_pinned_audit_file(file)?;
    let shard_names = split_shards_for_audit(&file.file)?;
    let required_files = shard_names
        .clone()
        .unwrap_or_else(|| vec![file.file.clone()]);
    let required_rel = required_files
        .iter()
        .map(|entry| validate_relative_path(entry))
        .collect::<Result<Vec<_>>>()?;

    let attestation = match branch_attestation {
        Some(att) => att.clone(),
        None => describe_plugin_commit_for_audit(plugin_name, file, None)?,
    };

    let (manager, handle) = download_policy::active_plugin_manager_and_handle().with_context(
        || {
            format!(
                "Model source plugin '{}' is configured for receipt audit but no plugin runtime is active",
                attestation.plugin_name
            )
        },
    )?;

    // Check local cache ONLY when every required shard has an attested SHA-256
    // digest from this provider, verifying each shard's bytes on disk so bytes
    // cached by a different provider can never satisfy this provider's audit.
    if attestation.has_digests_for_all(&required_rel)
        && let Some(committed) = handle.block_on(find_verified_cached_repo_files(
            &file.repo,
            &file.revision,
            &required_files,
            &attestation.file_digests,
        ))?
    {
        return open_local_verified_claimed_file(
            file,
            &attestation.plugin_name,
            &committed,
            cache_root,
        );
    }

    // Ordinary cold audits stay on sparse byte-range reads (`SparseCopy` +
    // `read_range`) so auditing one turn never downloads a whole multi-shard
    // model onto the audit worker.
    let plugin = handle
        .block_on(manager.ensure_model_source_plugin(&attestation.plugin_name))?
        .with_context(|| {
            format!(
                "Configured model source '{}' is not an installed model_source.v1 plugin",
                attestation.plugin_name
            )
        })?;
    if plugin.available && plugin.supports_range_read {
        match open_sparse_from_plugin(
            &attestation,
            file,
            shard_names.as_deref(),
            cache_root,
            &handle,
        ) {
            Ok(claimed) => return Ok(claimed),
            Err(err) if !download_policy::allow_full_audit_downloads() => return Err(err),
            Err(err) => {
                tracing::debug!(
                    plugin = attestation.plugin_name,
                    file = %file,
                    error = %err,
                    "Sparse receipt audit via plugin failed; falling back to opted-in full audit download"
                );
            }
        }
    }

    if !download_policy::allow_full_audit_downloads() {
        bail!(
            "Cold receipt audit for {file} via plugin '{}' requires sparse read_range support; set [downloads].allow_full_audit_downloads = true to allow full multi-shard audit downloads",
            attestation.plugin_name
        );
    }

    if !attestation.has_digests_for_all(&required_rel) {
        bail!(
            "Model source plugin '{}' describe response for {}@{} did not provide SHA-256 digests for all required audit shards",
            attestation.plugin_name,
            file.repo,
            file.revision
        );
    }

    let (committed, _) = handle.block_on(fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name: &attestation.plugin_name,
        effective_sources,
        repo: &file.repo,
        revision: Some(&file.revision),
        requested_files: &required_files,
        host_expected_sha256: &attestation.file_digests,
        require_host_digests: true,
        timeout: MODEL_SOURCE_AUDIT_FETCH_TIMEOUT,
    }))?;
    open_local_verified_claimed_file(file, &attestation.plugin_name, &committed, cache_root)
}

fn open_local_verified_claimed_file(
    file: &HfFile,
    plugin_name: &str,
    committed: &CommittedRepoFiles,
    cache_root: &Path,
) -> Result<claimed_file::ClaimedFile> {
    let rel = validate_relative_path(&file.file)?;
    let local_path = committed.files.get(&rel).with_context(|| {
        format!("Model source plugin '{plugin_name}' did not commit requested audit file {file}")
    })?;
    let mut claimed = claimed_file::open(local_path, cache_root)?;
    claimed.identity = file.to_string();
    claimed.pinned = Some(file.clone());
    Ok(claimed)
}

struct PluginRangeFetch {
    plugin_name: String,
    repo: String,
    revision: String,
    file: String,
    handle: tokio::runtime::Handle,
}

impl RangeFetch for PluginRangeFetch {
    fn fetch(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let (bytes, _) = self.handle.block_on(read_repo_range_bytes_via_plugin(
            &self.plugin_name,
            ModelSourceRangeRead {
                repo: &self.repo,
                revision: &self.revision,
                file: &self.file,
                offset,
                length: len,
            },
        ))?;
        if bytes.len() as u64 != len {
            bail!(
                "Model source plugin '{}' returned {} bytes for range {offset}+{len} of {}@{}/{}",
                self.plugin_name,
                bytes.len(),
                self.repo,
                self.revision,
                self.file
            );
        }
        Ok(bytes)
    }
}

fn open_sparse_from_plugin(
    attestation: &PluginBranchAttestation,
    file: &HfFile,
    shard_names: Option<&[String]>,
    cache_root: &Path,
    handle: &tokio::runtime::Handle,
) -> Result<claimed_file::ClaimedFile> {
    let first = open_plugin_sparse_copy(attestation, file, cache_root, handle)?;
    let path = first.path().to_owned();
    let weights = match shard_names {
        None => WeightFile::open_with_budget(Box::new(first), AUDIT_FETCH_BUDGET),
        Some(names) => {
            let mut shards: Vec<Box<dyn ByteSource>> = vec![Box::new(first)];
            for name in &names[1..] {
                let shard = file.sibling(name);
                shards.push(Box::new(open_plugin_sparse_copy(
                    attestation,
                    &shard,
                    cache_root,
                    handle,
                )?));
            }
            WeightFile::open_shards_with_budget(shards, AUDIT_FETCH_BUDGET)
        }
    }
    .with_context(|| {
        format!(
            "read the GGUF header of {file} via plugin '{}'",
            attestation.plugin_name
        )
    })?;

    Ok(claimed_file::ClaimedFile {
        path,
        weights,
        identity: file.to_string(),
        pinned: Some(file.clone()),
    })
}

fn open_plugin_sparse_copy(
    attestation: &PluginBranchAttestation,
    shard: &HfFile,
    cache_root: &Path,
    handle: &tokio::runtime::Handle,
) -> Result<SparseCopy> {
    let rel = validate_relative_path(&shard.file)?;
    let size = match attestation.file_sizes.get(&rel).copied() {
        Some(size) if size > 0 => size,
        _ => probe_plugin_file_size(&attestation.plugin_name, shard, &rel, handle)?,
    };
    let path = plugin_sparse_copy_path(cache_root, &attestation.plugin_name, shard)?;
    evict(cache_root, claimed_file::MAX_CACHED_COPY_BYTES, &path).with_context(|| {
        format!(
            "keep the copies under {} within their size",
            cache_root.display()
        )
    })?;
    let identity = RemoteIdentity {
        source: format!("plugin:{}:{shard}", attestation.plugin_name),
        size,
    };
    let fetcher = PluginRangeFetch {
        plugin_name: attestation.plugin_name.clone(),
        repo: shard.repo.clone(),
        revision: shard.revision.clone(),
        file: rel,
        handle: handle.clone(),
    };
    SparseCopy::open(&path, identity, Box::new(fetcher))
}

fn probe_plugin_file_size(
    plugin_name: &str,
    shard: &HfFile,
    rel: &str,
    handle: &tokio::runtime::Handle,
) -> Result<u64> {
    let (_, total_size) = handle.block_on(read_repo_range_bytes_via_plugin(
        plugin_name,
        ModelSourceRangeRead {
            repo: &shard.repo,
            revision: &shard.revision,
            file: rel,
            offset: 0,
            length: 1,
        },
    ))?;
    total_size.filter(|&size| size > 0).with_context(|| {
        format!(
            "Model source plugin '{plugin_name}' did not report file size for {shard} in describe or read_range"
        )
    })
}

fn plugin_sparse_copy_path(
    cache_root: &Path,
    plugin_name: &str,
    pinned: &HfFile,
) -> Result<PathBuf> {
    validate_pinned_audit_file(pinned)?;
    std::fs::create_dir_all(cache_root)
        .with_context(|| format!("create {}", cache_root.display()))?;
    let root = cache_root
        .canonicalize()
        .with_context(|| format!("resolve {}", cache_root.display()))?;
    let plugin_slug = sanitize_plugin_cache_segment(plugin_name)?;
    let mut parts = vec![
        "plugins".to_string(),
        plugin_slug,
        pinned.repo.replace('/', "--"),
        pinned.revision.clone(),
    ];
    parts.extend(pinned.file.split('/').map(str::to_owned));

    let mut path = cache_root.to_owned();
    let mut resolved = root.clone();
    for part in &parts {
        if !is_plain_component(part) {
            bail!("{part:?} is not a name of one file or directory");
        }
        path.push(part);
        resolved.push(part);
        refuse_symlink(&resolved)?;
    }
    let inside = resolved
        .strip_prefix(&root)
        .is_ok_and(|rest| rest.components().count() == parts.len());
    if !inside {
        bail!(
            "the sparse copy of {pinned} would be outside {}",
            cache_root.display()
        );
    }
    let existing = resolved
        .ancestors()
        .find(|ancestor| ancestor.exists())
        .unwrap_or(&root);
    let real = existing
        .canonicalize()
        .with_context(|| format!("resolve {}", existing.display()))?;
    if !real.starts_with(&root) {
        bail!(
            "{} resolves to {}, outside {}",
            existing.display(),
            real.display(),
            root.display()
        );
    }
    Ok(path)
}

fn sanitize_plugin_cache_segment(plugin_name: &str) -> Result<String> {
    let trimmed = plugin_name.trim().to_ascii_lowercase();
    if trimmed.is_empty()
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        || trimmed.starts_with('.')
        || trimmed.contains("..")
    {
        bail!("Invalid model source plugin name {plugin_name:?} for sparse audit cache");
    }
    Ok(trimmed)
}

fn is_plain_component(part: &str) -> bool {
    let mut components = Path::new(part).components();
    matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(name)), None) if name == part
    )
}

fn refuse_symlink(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => bail!(
            "{} is a symlink: the cache of claimed models holds none",
            path.display()
        ),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("inspect {}", path.display())),
    }
}

fn validate_pinned_audit_file(file: &HfFile) -> Result<()> {
    file.check()
        .with_context(|| format!("{file} names no file on Hugging Face"))?;
    if !file.is_pinned() {
        bail!(
            "the receipt names {file}, and the revision {:?} is not a 40-digit commit",
            file.revision
        );
    }
    Ok(())
}

fn split_shards_for_audit(file: &str) -> Result<Option<Vec<String>>> {
    let name = file.rsplit('/').next().unwrap_or(file);
    match skippy_model_ref::split_gguf_shard_info(name) {
        None => Ok(None),
        Some(shard) if shard.total == "00001" => Ok(None),
        Some(shard) if shard.part != "00001" => {
            bail!(
                "{file} is shard {} of a split GGUF: claim its first shard",
                shard.part
            )
        }
        Some(_) => shard_files(file),
    }
}

/// Test helper that runs the exact `ClaimedModels::get` sequence (branch check
/// capturing the plugin attestation, then opening the claimed file under that
/// attestation) without requiring a native model loader.
#[cfg(test)]
pub(crate) fn check_on_branch_and_open_claimed_file_via_sources(
    file: &HfFile,
    branch: &str,
    cache_root: &Path,
) -> Result<claimed_file::ClaimedFile> {
    clear_captured_branch_attestation();
    check_on_branch_via_sources(file, branch)?;
    let attestation = take_captured_branch_attestation();
    let _guard = ActiveBranchAttestationGuard::install(attestation);
    open_claimed_file_via_sources(file, cache_root)
}
