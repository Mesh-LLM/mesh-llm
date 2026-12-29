use super::local::HuggingFaceModelIdentity;
use super::{DownloadTransferStats, ModelCapabilities};
use super::{
    capabilities, catalog, format_size_bytes, huggingface_identity_for_path, remote_catalog,
    served_model_path, track_model_usage,
};
use crate::models::usage::ModelUsageRecord;
use anyhow::{Context, Result, bail};
use mesh_llm_events::terminal_progress::start_spinner;
use mesh_llm_skippy_adapter::local_gguf;
use serde::Deserialize;
use skippy_model_artifact::{ModelArtifactFile, select_primary_artifact_file};
use std::collections::HashSet;
use std::io::Write;
// std imports kept minimal; filesystem ops via std::fs::read_dir used in helper
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::{Arc, LazyLock, Mutex};
use tokio_stream::StreamExt;

// Resolver result type for model identifier resolution
#[derive(Clone, Debug)]
pub struct ResolvedModel {
    pub path: PathBuf,
    pub paths: Vec<PathBuf>,
    pub derived_stage_paths: Vec<PathBuf>,
    pub display_name: String,
    pub is_exact_path: bool,
    pub matched_records: Vec<ModelUsageRecord>,
}

#[derive(Clone, Debug)]
pub struct ModelDetails {
    pub display_name: String,
    pub exact_ref: String,
    pub source: &'static str,
    pub kind: &'static str,
    pub download_url: String,
    pub size_label: Option<String>,
    pub description: Option<String>,
    pub draft: Option<String>,
    pub capabilities: ModelCapabilities,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShowVariantsProgress {
    Inspecting { completed: usize, total: usize },
}

#[derive(Clone, Debug)]
enum ExactModelRef {
    Catalog(Box<remote_catalog::RemoteCatalogModel>),
    HuggingFace {
        repo: String,
        revision: Option<String>,
        file: String,
    },
}

pub(super) fn merge_capabilities(
    left: ModelCapabilities,
    right: ModelCapabilities,
) -> ModelCapabilities {
    ModelCapabilities {
        multimodal: left.multimodal || right.multimodal,
        vision: left.vision.max(right.vision),
        audio: left.audio.max(right.audio),
        reasoning: left.reasoning.max(right.reasoning),
        tool_use: left.tool_use.max(right.tool_use),
        moe: false,
        system_one: left.system_one.max(right.system_one),
    }
}

pub fn find_remote_catalog_model_exact(query: &str) -> Option<remote_catalog::RemoteCatalogModel> {
    remote_catalog::find_model_exact(query)
}

pub fn find_loaded_remote_catalog_model_exact(
    query: &str,
) -> Option<remote_catalog::RemoteCatalogModel> {
    remote_catalog::find_loaded_model_exact(query)
}

pub fn canonicalize_interest_model_ref(input: &str) -> Result<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        bail!("Missing 'model_ref' field");
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        bail!("Invalid 'model_ref'. Use a canonical ref returned by /api/search, not a direct URL");
    }

    if let Some(model) = find_loaded_remote_catalog_model_exact(trimmed) {
        return Ok(remote_catalog_model_ref(&model));
    }

    if let Some((repo, revision, file)) = parse_huggingface_ref(trimmed) {
        return Ok(canonicalize_huggingface_interest_ref(
            &repo,
            revision.as_deref(),
            &file,
        ));
    }
    if let Some((repo, revision, selector)) = parse_huggingface_repo_ref(trimmed) {
        let file = selector.unwrap_or_default();
        return Ok(canonicalize_huggingface_interest_ref(
            &repo,
            revision.as_deref(),
            &file,
        ));
    }

    bail!(
        "Expected an exact model ref. Use a catalog id or a Hugging Face ref like org/repo, org/repo@rev:QUANT, org/repo/file.gguf, or org/repo/file-stem for split GGUFs."
    )
}

fn canonicalize_huggingface_interest_ref(repo: &str, revision: Option<&str>, file: &str) -> String {
    // A bare repo ref (such as a layer package) names no file. Keep it as the
    // repo ref a split coordinator compares against, without a trailing `/`.
    if file.is_empty() {
        return match revision {
            Some(revision) => format!("{repo}@{revision}"),
            None => repo.to_string(),
        };
    }
    if is_quant_like_selector(file) {
        return format_repo_selector_ref(repo, revision, file);
    }
    format_huggingface_display_ref(repo, revision, file)
}

pub fn remote_catalog_model_ref(model: &remote_catalog::RemoteCatalogModel) -> String {
    model.exact_ref()
}

pub fn remote_catalog_model_draft_ref(
    model: &remote_catalog::RemoteCatalogModel,
) -> Option<String> {
    model.draft.as_deref().map(|draft| {
        find_remote_catalog_model_exact(draft)
            .map(|draft_model| remote_catalog_model_ref(&draft_model))
            .unwrap_or_else(|| draft.to_string())
    })
}

pub async fn download_model_ref_with_progress_details(
    input: &str,
    progress: bool,
) -> Result<ModelDownload> {
    download_model_ref_with_progress_details_direct(input, progress, false).await
}

pub struct ModelDownload {
    pub path: PathBuf,
    pub paths: Vec<PathBuf>,
    pub details: Option<ModelDetails>,
    pub transfer_stats: Option<DownloadTransferStats>,
}

pub async fn download_model_ref_with_progress_details_direct(
    input: &str,
    progress: bool,
    direct: bool,
) -> Result<ModelDownload> {
    // Capture the selected download sources for the configured model identity
    // BEFORE `show_exact_model` resolves it to an HF URL, and carry them
    // through discovery, the primary fetch, split shards, and sidecars so
    // distinct per-model policies on one repo (e.g. `org/repo:Q4_K_M` vs
    // `org/repo:Q8_0`) never collapse to an ambiguous repo lookup.
    let selected_sources = super::download_policy::effective_sources_for_target(Some(input), None);
    super::download_policy::with_scoped_download_sources(selected_sources, async {
        let details = if progress {
            let mut spinner = start_spinner(&format!("Resolving {input}"));
            let details = show_exact_model(input).await.ok();
            spinner.finish();
            details
        } else {
            show_exact_model(input).await.ok()
        };
        let download_ref = details
            .as_ref()
            .map(|detail| detail.download_url.as_str())
            .unwrap_or(input);
        let download =
            download_exact_ref_with_progress_direct(download_ref, progress, direct).await?;
        Ok(ModelDownload {
            path: download.path,
            paths: download.paths,
            details,
            transfer_stats: download.transfer_stats,
        })
    })
    .await
}

pub async fn download_exact_ref_with_progress(input: &str, progress: bool) -> Result<PathBuf> {
    download_exact_ref_with_progress_direct(input, progress, false)
        .await
        .map(|download| download.path)
}

pub(crate) async fn download_direct_ref_with_progress(
    input: &str,
    progress: bool,
) -> Result<PathBuf> {
    download_exact_ref_with_progress_direct(input, progress, true)
        .await
        .map(|download| download.path)
}

async fn download_exact_ref_with_progress_direct(
    input: &str,
    progress: bool,
    direct: bool,
) -> Result<catalog::HfDownload> {
    let selected_sources = super::download_policy::effective_sources_for_target(Some(input), None);
    let allow_hf_catalog_fetch = !super::download_policy::is_offline_mode()
        && selected_sources
            .iter()
            .any(|source| super::download_policy::is_huggingface_source(source));
    super::download_policy::with_scoped_download_sources(selected_sources, async {
        let mut err = mesh_llm_events::console_err();
        let input = canonicalize_model_ref_input(input).await?;
        match parse_exact_model_ref(&input)? {
            ExactModelRef::Catalog(model) => download_remote_catalog_model(&model, progress).await,
            ExactModelRef::HuggingFace {
                repo,
                revision,
                file,
            } => {
                let file = resolve_huggingface_file(
                    &repo,
                    revision.as_deref(),
                    &file,
                    Some(input.as_str()),
                )
                .await?;
                if !direct
                    && allow_hf_catalog_fetch
                    && let Some(model) = matching_remote_catalog_primary_for_huggingface(
                        &repo,
                        revision.as_deref(),
                        &file,
                    )
                {
                    if progress {
                        writeln!(err, "ℹ Using repackaged model from catalog: {}", model.name)?;
                    }
                    return download_remote_catalog_model(&model, progress).await;
                }
                catalog::download_hf_repo_file_with_progress_label(
                    &repo,
                    revision.as_deref(),
                    &file,
                    &input,
                    progress,
                )
                .await
            }
        }
    })
    .await
}

mod onnx;

pub(crate) use onnx::{is_onnx_ref, parse_onnx_model_ref};

pub async fn resolve_model_spec(input: &Path) -> Result<PathBuf> {
    resolve_model_spec_with_progress(input, true).await
}

/// Resolve a model specification requested by a remote mesh peer (split stage
/// load). Peer-originated loads unconditionally exclude `model_source.v1`
/// plugins for both direct URI schemes and repo-addressed fallback so a remote
/// peer can never trigger a plugin download on this node.
pub async fn resolve_model_spec_for_peer(input: &Path) -> Result<PathBuf> {
    super::download_policy::with_peer_originated_download(resolve_model_spec_inner(
        input, true, false,
    ))
    .await
}

pub async fn resolve_model_spec_with_progress(input: &Path, progress: bool) -> Result<PathBuf> {
    resolve_model_spec_inner(input, progress, true).await
}

/// Resolve and fetch a local direct plugin URI (for example `bt://...` or
/// `magnet:?...`) with an optional file/quant selector.
pub async fn download_direct_uri_with_file(
    uri: &str,
    file_selector: Option<&str>,
) -> Result<PathBuf> {
    let download = download_direct_uri_with_file_details(uri, file_selector).await?;
    Ok(download.path)
}

/// Resolve and fetch a local direct plugin URI, validating that the primary
/// artifact is a supported GGUF model file and returning all installed paths
/// (including split GGUF shards / sidecars) and transfer statistics.
pub async fn download_direct_uri_with_file_details(
    uri: &str,
    file_selector: Option<&str>,
) -> Result<ModelDownload> {
    let (committed, transfer_stats) =
        source_chain::download_direct_uri_via_plugin(uri, file_selector, Some(uri)).await?;
    let is_gguf = committed
        .primary_path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
    if !is_gguf {
        bail!(
            "Direct URI {uri:?} resolved to unsupported primary model format {} (expected a .gguf file)",
            committed.primary_path.display()
        );
    }
    Ok(ModelDownload {
        path: committed.primary_path,
        paths: committed.paths,
        details: None,
        transfer_stats,
    })
}

/// A name that is neither local nor cached, when no catalog could be read to look
/// it up. It may be right: the same name can work once Hugging Face answers.
#[derive(Debug, thiserror::Error)]
#[error(
    "The model catalog could not be read from Hugging Face, so the name {0} can't be checked.\n\
     Try again with a working connection, or use a path or a model already in the Hugging Face cache."
)]
pub(crate) struct UnreadCatalog(String);

async fn resolve_model_spec_inner(
    input: &Path,
    progress: bool,
    allow_direct_uri: bool,
) -> Result<PathBuf> {
    use skippy_model_resolver::startup::StartupModelSource;

    let mut err = mesh_llm_events::console_err();
    let raw = input.to_string_lossy();
    if let Some(synthetic) = crate::runtime::local_synthetic::resolve_synthetic_spec(&raw) {
        return Ok(synthetic);
    }
    if !input.exists()
        && let Some(reference) = parse_onnx_model_ref(&raw)
    {
        return onnx::resolve_onnx_bundle(&reference).await;
    }
    if super::download_policy::parse_direct_uri_scheme(&raw).is_some() {
        if !allow_direct_uri {
            bail!("Direct model source URIs are not permitted on peer stage-fetch paths: {raw}");
        }
        let (committed, _) =
            source_chain::download_direct_uri_via_plugin(&raw, None, Some(raw.as_ref())).await?;
        return Ok(committed.primary_path);
    }
    let named_by_content = (!input.exists() && local_gguf::is_content_ref(&raw))
        .then(|| {
            local_gguf::path_for_content_ref(&raw).with_context(|| {
                format!("No unchanged local file is known for {raw}. Load the file by its path.")
            })
        })
        .transpose()?;
    let input = named_by_content.as_deref().unwrap_or(input);
    match skippy_model_hf::startup::resolve_startup_model_source(input).await? {
        StartupModelSource::Passthrough(path) => Ok(path),
        StartupModelSource::Existing(path) => {
            // Multipart Hugging Face GGUFs keep their snapshot filename until
            // the packaging path enumerates the complete sibling set.
            let resolved = if crate::runtime::local_onnx::is_bundle_path(&path) {
                path
            } else if huggingface_identity_for_path(&path).is_some() {
                canonicalize_cached_hf_path(&path)?
            } else {
                path.canonicalize().unwrap_or(path)
            };
            record_resolved_model_usage(&resolved, Some(raw.as_ref()));
            Ok(resolved)
        }
        StartupModelSource::Catalog(hf_ref) => {
            if progress {
                writeln!(err, "📥 Found in remote catalog: {}", hf_ref.name)?;
            }
            catalog::download_hf_repo_file_with_progress_label(
                &hf_ref.repo,
                hf_ref.revision.as_deref(),
                &hf_ref.file,
                &hf_ref.name,
                progress,
            )
            .await
            .and_then(|download| canonicalize_hf_download_path(download.path))
        }
        StartupModelSource::Installed(path) => {
            let model_ref = if raw.contains('/') {
                raw.to_string()
            } else {
                huggingface_identity_for_path(&path)
                    .map(|identity| identity.canonical_ref)
                    .unwrap_or_else(|| raw.strip_suffix(".gguf").unwrap_or(&raw).to_string())
            };
            record_resolved_model_usage(&path, Some(&model_ref));
            canonicalize_cached_hf_path(&path)
        }
        StartupModelSource::MissingBareName
            if !raw.contains('\\') && remote_catalog::catalog_entries().is_none() =>
        {
            Err(UnreadCatalog(raw.into_owned()).into())
        }
        StartupModelSource::Download {
            reference,
            bare_name_fallback,
        } => {
            let path = if bare_name_fallback {
                download_exact_ref_with_progress(&reference, progress)
                    .await
                    .with_context(|| format!("Resolve model spec {raw}"))?
            } else {
                download_model_ref_with_progress_details(&reference, progress)
                    .await
                    .with_context(|| format!("Resolve model spec {raw}"))?
                    .path
            };
            canonicalize_hf_download_path(path)
        }
        StartupModelSource::MissingBareName => bail!(
            "Model not found: {raw}\nNot a local file, not in the Hugging Face cache, not in catalog.\n\
             Use a path, a catalog name (run `mesh-llm download` to list), or a Hugging Face exact ref/URL."
        ),
    }
}

mod downloaded_path;
pub(crate) mod source_chain;
pub use source_chain::read_repo_range_via_plugin;
#[cfg(test)]
mod direct_uri_cache_tests;
#[cfg(test)]
mod source_chain_review_tests;
#[cfg(test)]
pub(crate) mod source_chain_tests;

use downloaded_path::{canonicalize_cached_hf_path, canonicalize_hf_download_path};

fn record_resolved_model_usage(path: &Path, model_ref: Option<&str>) {
    if let Err(err) = track_model_usage(path, None, model_ref, Some("resolve")) {
        tracing::warn!("failed to record model usage for {}: {err}", path.display());
    }
}

pub async fn show_exact_model(input: &str) -> Result<ModelDetails> {
    let input = canonicalize_model_ref_input(input).await?;
    match parse_exact_model_ref(&input)? {
        ExactModelRef::Catalog(model) => {
            let exact_ref = remote_catalog_model_ref(&model);
            Ok(ModelDetails {
                display_name: exact_ref.clone(),
                exact_ref,
                source: "catalog",
                kind: remote_catalog_model_kind(&model),
                download_url: model.resolve_url(),
                size_label: model.size.clone(),
                description: model.description.clone(),
                draft: remote_catalog_model_draft_ref(&model),
                capabilities: capabilities::infer_remote_catalog_capabilities(&model),
            })
        }
        ExactModelRef::HuggingFace {
            repo,
            revision,
            file,
        } => {
            let file =
                resolve_huggingface_file(&repo, revision.as_deref(), &file, Some(input.as_str()))
                    .await?;
            let exact_ref = format_huggingface_display_ref(&repo, revision.as_deref(), &file);
            let download_url = huggingface_resolve_url(&repo, revision.as_deref(), &file);
            let allow_hf_probe = !super::download_policy::is_offline_mode()
                && super::download_policy::effective_sources_for_target(
                    Some(input.as_str()),
                    Some(&repo),
                )
                .iter()
                .any(|source| {
                    source.eq_ignore_ascii_case(mesh_llm_config::BUILTIN_HUGGINGFACE_SOURCE)
                });
            let catalog = if allow_hf_probe {
                matching_remote_catalog_model_for_huggingface(&repo, revision.as_deref(), &file)
            } else {
                None
            };
            let size_label = match catalog {
                Some(ref model) => model.size.clone(),
                None if allow_hf_probe => {
                    let probe_url = huggingface_probe_url(&download_url);
                    remote_size_label(&probe_url).await
                }
                None => None,
            };
            let capabilities = match catalog {
                Some(ref model) => {
                    let base = capabilities::infer_remote_catalog_capabilities(model);
                    let remote = if allow_hf_probe {
                        capabilities::infer_remote_hf_capabilities(
                            &repo,
                            revision.as_deref(),
                            &file,
                            None,
                        )
                        .await
                    } else {
                        capabilities::infer_remote_hf_capabilities_with_metadata(
                            &repo,
                            &file,
                            None,
                            &[],
                        )
                    };
                    merge_capabilities(base, remote)
                }
                None if allow_hf_probe => {
                    capabilities::infer_remote_hf_capabilities(
                        &repo,
                        revision.as_deref(),
                        &file,
                        None,
                    )
                    .await
                }
                None => capabilities::infer_remote_hf_capabilities_with_metadata(
                    &repo,
                    &file,
                    None,
                    &[],
                ),
            };
            Ok(ModelDetails {
                display_name: Path::new(&file)
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or(&file)
                    .to_string(),
                exact_ref,
                source: "huggingface",
                kind: artifact_kind_for_file(&file),
                download_url,
                size_label,
                description: catalog.as_ref().and_then(|model| model.description.clone()),
                draft: catalog.as_ref().and_then(remote_catalog_model_draft_ref),
                capabilities,
            })
        }
    }
}

pub async fn show_model_variants_with_progress<F>(
    input: &str,
    mut progress: F,
) -> Result<Option<Vec<ModelDetails>>>
where
    F: FnMut(ShowVariantsProgress),
{
    let input = canonicalize_model_ref_input(input).await?;
    let parsed = parse_huggingface_repo_ref(&input).or_else(|| parse_huggingface_repo_url(&input));
    let Some((repo, revision, _selector)) = parsed else {
        return Ok(None);
    };
    let revision_ref = revision.as_deref().unwrap_or("main");
    let sibling_entries =
        fetch_repo_sibling_entries(&repo, revision_ref, Some(input.as_str())).await?;
    let available_bytes =
        mesh_llm_system::capacity::local_fit_budget_bytes(&crate::system::hardware::survey());
    let variants = collect_show_gguf_variants_from_siblings(&sibling_entries, available_bytes);
    if variants.is_empty() {
        return Ok(Some(Vec::new()));
    }

    let quant_variants: Vec<_> = variants
        .into_iter()
        .filter(|(file, _)| quant_selector_from_gguf_file(file).is_some())
        .collect();
    let total = quant_variants.len();
    progress(ShowVariantsProgress::Inspecting {
        completed: 0,
        total,
    });

    let allow_hf_size_probe = !super::download_policy::is_offline_mode()
        && super::download_policy::effective_sources_for_target(Some(input.as_str()), Some(&repo))
            .iter()
            .any(|source| source.eq_ignore_ascii_case(mesh_llm_config::BUILTIN_HUGGINGFACE_SOURCE));
    let mut seen_refs = HashSet::new();
    let mut out = Vec::new();
    for (idx, (file, size_bytes)) in quant_variants.into_iter().enumerate() {
        let exact_ref = format_huggingface_display_ref(&repo, revision.as_deref(), &file);
        if !seen_refs.insert(exact_ref.clone()) {
            progress(ShowVariantsProgress::Inspecting {
                completed: idx + 1,
                total,
            });
            continue;
        }
        let size_label = match size_bytes {
            Some(bytes) => Some(format_size_bytes(bytes)),
            None if allow_hf_size_probe => {
                let probe_url = huggingface_probe_url(&huggingface_resolve_url(
                    &repo,
                    revision.as_deref(),
                    &file,
                ));
                remote_size_label(&probe_url).await
            }
            None => None,
        };
        out.push(ModelDetails {
            display_name: Path::new(&file)
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or(&file)
                .to_string(),
            exact_ref,
            source: "huggingface",
            kind: artifact_kind_for_file(&file),
            download_url: huggingface_resolve_url(&repo, revision.as_deref(), &file),
            size_label,
            description: None,
            draft: None,
            capabilities: ModelCapabilities::default(),
        });
        progress(ShowVariantsProgress::Inspecting {
            completed: idx + 1,
            total,
        });
    }

    Ok(Some(out))
}

pub(super) fn quant_selector_from_gguf_file(file: &str) -> Option<String> {
    skippy_model_ref::quant_selector_from_gguf_file(file)
}

fn is_quant_like_selector(value: &str) -> bool {
    skippy_model_ref::is_quant_like_selector(value)
}

fn format_repo_selector_ref(repo: &str, revision: Option<&str>, selector: &str) -> String {
    skippy_model_ref::format_model_ref(repo, revision, Some(selector))
}

fn format_huggingface_display_ref(repo: &str, revision: Option<&str>, file: &str) -> String {
    skippy_model_resolver::format_huggingface_display_ref(repo, revision, file)
}

fn artifact_kind_for_file(file: &str) -> &'static str {
    if file.ends_with(".safetensors") || file.ends_with(".safetensors.index.json") {
        "🍎 MLX"
    } else {
        "🦙 GGUF"
    }
}

fn remote_catalog_model_kind(model: &remote_catalog::RemoteCatalogModel) -> &'static str {
    artifact_kind_for_file(model.source_file())
}

pub fn installed_model_capabilities(model_name: &str) -> ModelCapabilities {
    let path = served_model_path(model_name);
    capabilities::infer_local_model_capabilities(model_name, &path)
}

pub fn loaded_remote_catalog_display_name(model_name: &str) -> Option<String> {
    find_loaded_remote_catalog_model_exact(model_name).map(|model| model.name.clone())
}

pub fn installed_model_display_name(model_name: &str) -> String {
    loaded_remote_catalog_display_name(model_name).unwrap_or_else(|| model_name.to_string())
}

pub fn installed_model_huggingface_ref(identity: &HuggingFaceModelIdentity) -> String {
    format_huggingface_display_ref(&identity.repo_id, None, &identity.file)
}

pub(super) fn matching_remote_catalog_model_for_huggingface(
    repo: &str,
    revision: Option<&str>,
    file: &str,
) -> Option<remote_catalog::RemoteCatalogModel> {
    remote_catalog::matching_model_for_huggingface(repo, revision, file)
}

fn matching_remote_catalog_primary_for_huggingface(
    repo: &str,
    revision: Option<&str>,
    file: &str,
) -> Option<remote_catalog::RemoteCatalogModel> {
    remote_catalog::matching_primary_for_huggingface(repo, revision, file)
}

#[cfg(test)]
fn matching_remote_catalog_primary_for_url(
    url: &str,
) -> Option<remote_catalog::RemoteCatalogModel> {
    remote_catalog::matching_primary_for_url(url)
}

#[cfg(test)]
pub(super) fn parse_hf_resolve_url(url: &str) -> Option<(String, Option<String>, String)> {
    skippy_model_resolver::parse_hf_resolve_url(url)
}

pub(super) fn parse_huggingface_ref(input: &str) -> Option<(String, Option<String>, String)> {
    skippy_model_resolver::parse_huggingface_file_ref(input)
}

fn parse_huggingface_repo_ref(input: &str) -> Option<(String, Option<String>, Option<String>)> {
    skippy_model_resolver::parse_huggingface_repo_ref(input)
}

fn parse_huggingface_repo_url(input: &str) -> Option<(String, Option<String>, Option<String>)> {
    skippy_model_resolver::parse_huggingface_repo_url(input)
}

fn parse_exact_model_ref(input: &str) -> Result<ExactModelRef> {
    if let Some((repo, revision, file)) = parse_huggingface_ref(input) {
        return Ok(ExactModelRef::HuggingFace {
            repo,
            revision,
            file,
        });
    }
    if let Some((repo, revision, selector)) = parse_huggingface_repo_ref(input) {
        return Ok(ExactModelRef::HuggingFace {
            repo,
            revision,
            file: selector.unwrap_or_default(),
        });
    }
    if let Some((repo, revision, selector)) = parse_huggingface_repo_url(input) {
        return Ok(ExactModelRef::HuggingFace {
            repo,
            revision,
            file: selector.unwrap_or_default(),
        });
    }
    if let Some(model) = find_remote_catalog_model_exact(input) {
        return Ok(ExactModelRef::Catalog(Box::new(model)));
    }
    bail!(
        "Expected an exact model ref. Use a catalog id or a Hugging Face ref like org/repo, org/repo@rev:QUANT, org/repo/file.gguf, or org/repo/file-stem for split GGUFs."
    )
}

fn split_bare_name_selector(input: &str) -> (&str, Option<&str>) {
    match input.split_once(':') {
        Some((name, selector))
            if !name.is_empty()
                && !selector.is_empty()
                && !name.contains('/')
                && !name.contains('@')
                && !name.contains("://") =>
        {
            (name, Some(selector))
        }
        _ => (input, None),
    }
}

fn normalize_repo_leaf_name(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect()
}

fn select_strong_repo_hit(query: &str, repo_ids: &[String]) -> Option<String> {
    let query_norm = normalize_repo_leaf_name(query);
    if query_norm.is_empty() {
        return None;
    }
    let mut exact = Vec::new();
    for repo_id in repo_ids {
        let leaf = repo_id.rsplit('/').next().unwrap_or(repo_id);
        if normalize_repo_leaf_name(leaf) == query_norm {
            exact.push(repo_id.clone());
        }
    }
    if let Some(first) = exact.into_iter().next() {
        return Some(first);
    }
    None
}

async fn discover_hf_repo_for_bare_name(name: &str) -> Result<Option<String>> {
    let api = super::build_hf_tokio_api(false)?;
    let stream = api
        .list_models()
        .search(name.to_string())
        .filter("gguf".to_string())
        .limit(20_usize)
        .send()
        .with_context(|| format!("Search Hugging Face for '{name}'"))?;
    tokio::pin!(stream);
    let mut repo_ids = Vec::new();
    while let Some(repo) = stream.next().await {
        repo_ids.push(repo?.id);
    }
    Ok(select_strong_repo_hit(name, &repo_ids))
}

async fn canonicalize_model_ref_input(input: &str) -> Result<String> {
    if parse_exact_model_ref(input).is_ok() {
        return Ok(input.to_string());
    }
    if input.contains('/') || input.starts_with("http://") || input.starts_with("https://") {
        return Ok(input.to_string());
    }

    let (name, selector) = split_bare_name_selector(input);
    if let Some(repo) = discover_hf_repo_for_bare_name(name).await? {
        if let Some(selector) = selector {
            return Ok(format!("{repo}:{selector}"));
        }
        return Ok(repo);
    }
    Ok(input.to_string())
}

fn resolve_hf_file_from_siblings(requested: &str, siblings: &[String]) -> Option<String> {
    if requested.ends_with(".gguf") {
        return Some(requested.to_string());
    }

    let files = siblings
        .iter()
        .cloned()
        .map(ModelArtifactFile::new)
        .collect::<Vec<_>>();
    let selector = (!requested.is_empty()).then_some(requested);
    select_primary_artifact_file(selector, &files)
        .ok()
        .map(|file| file.path)
}

/// whisper.cpp model files (`ggml-large-v3-turbo-q5_0.bin`), which are not
/// GGUF and are only ever named exactly. Legacy llama.cpp `ggml-model-*.bin`
/// files share the prefix but are not loadable, so they are excluded.
fn is_whisper_model_file_name(file: &str) -> bool {
    let basename = file.rsplit('/').next().unwrap_or(file);
    basename.starts_with("ggml-")
        && !basename.starts_with("ggml-model-")
        && basename.ends_with(".bin")
}

pub(super) fn is_known_gguf_sidecar(file: &str) -> bool {
    let basename = file.rsplit('/').next().unwrap_or(file);
    basename.to_ascii_lowercase().starts_with("mmproj")
}

fn is_companion_of_a_sibling(file: &str, siblings: &[(String, Option<u64>)]) -> bool {
    let names = siblings.iter().map(|(name, _)| name.as_str());
    skippy_model_ref::is_listed_mtp_companion(file, names)
}

fn split_gguf_shard_info(file: &str) -> Option<(&str, &str, &str)> {
    skippy_model_ref::split_gguf_shard_info(file)
        .map(|shard| (shard.prefix, shard.part, shard.total))
}

fn is_split_gguf_first_shard(file: &str) -> bool {
    split_gguf_shard_info(file)
        .map(|(_, part, _)| part == "00001")
        .unwrap_or(false)
}

pub(super) fn gguf_variant_size_bytes_from_siblings(
    file: &str,
    siblings: &[(String, Option<u64>)],
) -> Option<u64> {
    let files = siblings
        .iter()
        .map(|(path, size_bytes)| ModelArtifactFile {
            path: path.clone(),
            size_bytes: *size_bytes,
            sha256: None,
        })
        .collect::<Vec<_>>();
    skippy_model_artifact::selection::gguf_variant_size_bytes(file, &files)
}

fn collect_show_gguf_variants_from_siblings(
    siblings: &[(String, Option<u64>)],
    available_bytes: u64,
) -> Vec<(String, Option<u64>)> {
    let mut gguf_candidates: Vec<(String, Option<u64>)> = siblings
        .iter()
        .filter_map(|(file, _size)| {
            let lower = file.to_lowercase();
            if !lower.ends_with(".gguf") {
                return None;
            }
            if is_known_gguf_sidecar(file) || is_companion_of_a_sibling(file, siblings) {
                return None;
            }
            if split_gguf_shard_info(file).is_some() && !is_split_gguf_first_shard(file) {
                return None;
            }
            Some((
                file.clone(),
                gguf_variant_size_bytes_from_siblings(file, siblings),
            ))
        })
        .collect();

    if available_bytes == 0 {
        gguf_candidates.sort_by(|left, right| {
            file_preference_score(&left.0)
                .cmp(&file_preference_score(&right.0))
                .then_with(|| left.0.cmp(&right.0))
        });
        return gguf_candidates;
    }

    gguf_candidates.sort_by(|left, right| {
        compare_gguf_candidates_by_fit(&left.0, left.1, &right.0, right.1, available_bytes)
    });
    gguf_candidates
}

fn compare_gguf_candidates_by_fit(
    left_file: &str,
    left_size: Option<u64>,
    right_file: &str,
    right_size: Option<u64>,
    available_bytes: u64,
) -> std::cmp::Ordering {
    skippy_model_artifact::selection::compare_gguf_candidates_by_fit(
        left_file,
        left_size,
        right_file,
        right_size,
        available_bytes,
    )
}

async fn remote_size_bytes(url: &str) -> Option<u64> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .connect_timeout(std::time::Duration::from_secs(30))
        .user_agent(format!("mesh-llm/{}", crate::VERSION))
        .build()
        .ok()?;
    let response = client
        .head(url)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    response
        .headers()
        .get(reqwest::header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse::<u64>()
        .ok()
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    size: Option<u64>,
}

async fn fetch_hf_tree_entries(
    repo: &str,
    revision: Option<&str>,
    path: Option<&str>,
) -> Option<Vec<HfTreeEntry>> {
    let revision = revision.unwrap_or("main");
    let base = format!("https://huggingface.co/api/models/{repo}/tree/{revision}");
    let url = match path {
        Some(path) if !path.is_empty() => format!("{base}/{path}?recursive=1&expand=1"),
        _ => format!("{base}?recursive=1&expand=1"),
    };
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .connect_timeout(std::time::Duration::from_secs(30))
        .user_agent(format!("mesh-llm/{}", crate::VERSION))
        .build()
        .ok()?;
    client
        .get(url)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json::<Vec<HfTreeEntry>>()
        .await
        .ok()
}

fn sibling_entries_with_tree_sizes(
    siblings: &[(String, Option<u64>)],
    tree_entries: Vec<HfTreeEntry>,
) -> Vec<(String, Option<u64>)> {
    let tree_sizes = tree_entries
        .into_iter()
        .filter(|entry| entry.entry_type == "file")
        .filter_map(|entry| Some((entry.path, entry.size?)))
        .collect::<std::collections::HashMap<_, _>>();

    siblings
        .iter()
        .map(|(file, size)| (file.clone(), size.or_else(|| tree_sizes.get(file).copied())))
        .collect()
}

async fn select_default_hf_file_fit_aware(
    repo: &str,
    revision: Option<&str>,
    siblings: &[(String, Option<u64>)],
    model_id: Option<&str>,
) -> Option<String> {
    let mut gguf_candidates: Vec<(String, Option<u64>)> = Vec::new();
    for (file, api_size) in siblings {
        let lower = file.to_lowercase();
        if !lower.ends_with(".gguf") {
            continue;
        }
        if is_known_gguf_sidecar(file) || is_companion_of_a_sibling(file, siblings) {
            continue;
        }
        if lower.contains("-000") && !lower.contains("-00001-of-") {
            continue;
        }
        gguf_candidates.push((file.clone(), *api_size));
    }
    if gguf_candidates.is_empty() {
        return None;
    }

    let available_bytes =
        mesh_llm_system::capacity::local_fit_budget_bytes(&crate::system::hardware::survey());
    if available_bytes == 0 {
        gguf_candidates.sort_by(|left, right| {
            file_preference_score(&left.0)
                .cmp(&file_preference_score(&right.0))
                .then_with(|| left.0.cmp(&right.0))
        });
        return gguf_candidates.first().map(|(f, _)| f.clone());
    }

    let allow_hf_size_probe = !super::download_policy::is_offline_mode()
        && super::download_policy::effective_sources_for_target(model_id, Some(repo))
            .iter()
            .any(|source| source.eq_ignore_ascii_case(mesh_llm_config::BUILTIN_HUGGINGFACE_SOURCE));
    // Prefer API-provided sizes; only fall back to HEAD for files missing a size
    // when Hugging Face probing is permitted by the active download policy.
    let client = if allow_hf_size_probe {
        reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(300))
            .connect_timeout(std::time::Duration::from_secs(30))
            .user_agent(format!("mesh-llm/{}", crate::VERSION))
            .build()
            .ok()
    } else {
        None
    };
    let mut scored: Vec<(String, Option<u64>)> = Vec::with_capacity(gguf_candidates.len());
    for (file, api_size) in gguf_candidates {
        let size = if api_size.is_some() {
            api_size
        } else if let Some(ref c) = client {
            let url = huggingface_probe_url(&huggingface_resolve_url(repo, revision, &file));
            c.head(&url)
                .send()
                .await
                .ok()
                .and_then(|r| r.error_for_status().ok())
                .and_then(|r| {
                    r.headers()
                        .get(reqwest::header::CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                })
        } else {
            None
        };
        scored.push((file, size));
    }
    pick_gguf_for_budget(scored, available_bytes)
}

/// The preferred GGUF among sized candidates for a local fit budget: the
/// largest file that fits, before anything that does not.
fn pick_gguf_for_budget(
    mut scored: Vec<(String, Option<u64>)>,
    available_bytes: u64,
) -> Option<String> {
    scored.sort_by(|left, right| {
        compare_gguf_candidates_by_fit(&left.0, left.1, &right.0, right.1, available_bytes)
    });
    scored.first().map(|(file, _)| file.clone())
}

#[cfg(test)]
type RepoSiblingEntriesOverrideFn =
    Arc<dyn Fn(&str, &str) -> Option<Vec<(String, Option<u64>)>> + Send + Sync>;

#[cfg(test)]
static REPO_SIBLING_ENTRIES_OVERRIDE: LazyLock<Mutex<Option<RepoSiblingEntriesOverrideFn>>> =
    LazyLock::new(|| Mutex::new(None));

#[cfg(test)]
struct RepoSiblingEntriesOverrideGuard;

#[cfg(test)]
impl RepoSiblingEntriesOverrideGuard {
    fn set(func: RepoSiblingEntriesOverrideFn) -> Self {
        let mut slot = REPO_SIBLING_ENTRIES_OVERRIDE.lock().unwrap();
        *slot = Some(func);
        Self
    }
}

#[cfg(test)]
impl Drop for RepoSiblingEntriesOverrideGuard {
    fn drop(&mut self) {
        let mut slot = REPO_SIBLING_ENTRIES_OVERRIDE.lock().unwrap();
        *slot = None;
    }
}

async fn fetch_repo_sibling_entries(
    repo: &str,
    revision: &str,
    model_id: Option<&str>,
) -> Result<Vec<(String, Option<u64>)>> {
    #[cfg(test)]
    {
        let func = REPO_SIBLING_ENTRIES_OVERRIDE.lock().unwrap().clone();
        if let Some(func) = func
            && let Some(entries) = func(repo, revision)
        {
            return Ok(entries);
        }
    }

    let sources = super::download_policy::effective_sources_for_target(model_id, Some(repo));
    let mut last_error: Option<anyhow::Error> = None;

    for source in &sources {
        if super::download_policy::is_huggingface_source(source) {
            match fetch_repo_sibling_entries_from_hf(repo, revision).await {
                Ok(entries) => return Ok(entries),
                Err(err) => {
                    if !source_chain::should_fallback_hf_error_to_plugin(&err) {
                        return Err(err);
                    }
                    last_error = Some(err);
                }
            }
        } else {
            match source_chain::describe_repo_siblings_via_plugins(
                repo,
                Some(revision),
                std::slice::from_ref(source),
            )
            .await
            {
                Ok(entries) => return Ok(entries),
                Err(err) => {
                    last_error = Some(err);
                }
            }
        }
    }

    Err(last_error.unwrap_or_else(|| {
        anyhow::anyhow!("No configured download source could inspect repository {repo}@{revision}")
    }))
}

async fn fetch_repo_sibling_entries_from_hf(
    repo: &str,
    revision: &str,
) -> Result<Vec<(String, Option<u64>)>> {
    let api = super::build_hf_tokio_api(false)?;
    let (owner, name) = repo.split_once('/').unwrap_or(("", repo));
    let detail = api
        .model(owner, name)
        .info()
        .revision(revision.to_string())
        .send()
        .await
        .with_context(|| format!("Fetch Hugging Face repo {repo}@{revision}"))?;
    let siblings = detail
        .siblings
        .unwrap_or_default()
        .iter()
        .map(|sibling| (sibling.rfilename.clone(), sibling.size))
        .collect::<Vec<_>>();

    if siblings.iter().all(|(_, size)| size.is_some()) {
        return Ok(siblings);
    }

    let tree_entries = fetch_hf_tree_entries(repo, Some(revision), None).await;
    Ok(tree_entries
        .map(|entries| sibling_entries_with_tree_sizes(&siblings, entries))
        .unwrap_or(siblings))
}

#[cfg(test)]
pub(crate) async fn resolve_huggingface_file_from_sibling_entries(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    sibling_entries: &[(String, Option<u64>)],
) -> Result<String> {
    resolve_huggingface_file_from_sibling_entries_for_model(
        repo,
        revision,
        file,
        sibling_entries,
        None,
    )
    .await
}

async fn resolve_huggingface_file_from_sibling_entries_for_model(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    sibling_entries: &[(String, Option<u64>)],
    model_id: Option<&str>,
) -> Result<String> {
    if skippy_model_ref::is_safetensors_model_ref(file) {
        bail!(
            "{repo}/{file}: {}",
            skippy_model_ref::SAFETENSORS_SERVING_GUIDANCE
        );
    }
    if file.ends_with(".gguf") {
        return Ok(file.to_string());
    }
    if is_whisper_model_file_name(file) {
        // Named exactly, so it must exist; a typo should not become a
        // failed download.
        if sibling_entries.iter().any(|(sibling, _)| sibling == file) {
            return Ok(file.to_string());
        }
        bail!("No file {file} in {repo}@{}.", revision.unwrap_or("main"));
    }

    let revision = revision.unwrap_or("main");
    let siblings: Vec<String> = sibling_entries.iter().map(|(f, _)| f.clone()).collect();

    if file.is_empty() {
        if let Some(resolved) =
            select_default_hf_file_fit_aware(repo, Some(revision), sibling_entries, model_id).await
        {
            return Ok(resolved);
        }
        bail!(
            "No GGUF model files found in {repo}@{revision}. {}",
            skippy_model_ref::SAFETENSORS_SERVING_GUIDANCE
        );
    }

    if let Some(resolved) = resolve_hf_file_from_siblings(file, &siblings) {
        return Ok(resolved);
    }

    bail!(
        "No model file matching stem '{file}' in {repo}@{revision}. Use a full ref like org/repo/file.gguf."
    )
}

async fn resolve_huggingface_file(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    model_id: Option<&str>,
) -> Result<String> {
    if skippy_model_ref::is_safetensors_model_ref(file) {
        bail!(
            "{repo}/{file}: {}",
            skippy_model_ref::SAFETENSORS_SERVING_GUIDANCE
        );
    }
    // An explicitly named `.gguf` needs no sibling listing — allowing
    // fetch-only `model_source.v1` plugins (without `describe`) to serve it.
    if file.ends_with(".gguf") {
        return Ok(file.to_string());
    }
    let revision = revision.unwrap_or("main");
    let sibling_entries = fetch_repo_sibling_entries(repo, revision, model_id).await?;
    resolve_huggingface_file_from_sibling_entries_for_model(
        repo,
        Some(revision),
        file,
        &sibling_entries,
        model_id,
    )
    .await
}

pub(super) fn huggingface_resolve_url(repo: &str, revision: Option<&str>, file: &str) -> String {
    skippy_model_resolver::huggingface_resolve_url(repo, revision, file)
}

fn huggingface_probe_url(download_url: &str) -> String {
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_string())
        .filter(|value| !value.is_empty());
    match endpoint {
        Some(base) => {
            if let Some(rest) = download_url.strip_prefix("https://huggingface.co") {
                format!("{base}{rest}")
            } else {
                download_url.to_string()
            }
        }
        None => download_url.to_string(),
    }
}

pub(super) fn file_preference_score(file: &str) -> usize {
    skippy_model_artifact::selection::file_preference_score(file)
}

async fn remote_size_label(url: &str) -> Option<String> {
    let size = remote_size_bytes(url).await?;
    Some(format_size_bytes(size))
}

async fn download_remote_catalog_model(
    model: &remote_catalog::RemoteCatalogModel,
    progress: bool,
) -> Result<catalog::HfDownload> {
    catalog::download_hf_repo_file_with_progress_label(
        &model.repo,
        model.revision.as_deref(),
        &model.source_file,
        &model.name,
        progress,
    )
    .await
}

#[cfg(test)]
mod tests;
