//! Mesh presentation adapter for Skippy-owned model search.
use anyhow::Result;
use serde_json::Value;
pub use skippy_model_hf::search::{SearchArtifactFilter, SearchHit, SearchProgress, SearchSort};
use skippy_model_hf::{remote_catalog, search};
use std::io::Write;

pub(crate) fn fit_budget_bytes() -> u64 {
    mesh_llm_system::capacity::local_fit_budget_bytes(&crate::system::hardware::survey())
}

pub fn search_catalog_models(query: &str) -> Result<Vec<remote_catalog::RemoteCatalogModel>> {
    search::search_catalog_models(query)
}

pub fn search_catalog_json_payload(
    query: &str,
    filter: SearchArtifactFilter,
    sort: SearchSort,
    results: &[remote_catalog::RemoteCatalogModel],
    limit: usize,
) -> Value {
    let mut payload = search::projection::search_catalog_json_payload(
        query,
        filter,
        sort,
        results,
        limit,
        fit_budget_bytes(),
    );
    add_command_hints(&mut payload);
    payload
}

pub fn search_huggingface_json_payload(
    query: &str,
    filter: SearchArtifactFilter,
    sort: SearchSort,
    results: &[SearchHit],
    fit_budget_bytes: u64,
) -> Value {
    let mut payload = search::projection::search_huggingface_json_payload(
        query,
        filter,
        sort,
        results,
        fit_budget_bytes,
    );
    add_command_hints(&mut payload);
    payload
}

struct MeshSearchObserver<F>(F);
impl<F: FnMut(SearchProgress) + Send> search::SearchObserver for MeshSearchObserver<F> {
    fn progress(&mut self, progress: SearchProgress) {
        (self.0)(progress);
    }
    fn inspection_warning(&mut self, error: &anyhow::Error) -> Result<()> {
        writeln!(
            mesh_llm_events::console_err(),
            "⚠️  Failed to inspect Hugging Face repo: {error:#}"
        )?;
        Ok(())
    }
}

pub async fn search_huggingface<F>(
    query: &str,
    limit: usize,
    filter: SearchArtifactFilter,
    sort: SearchSort,
    progress: F,
) -> Result<Vec<SearchHit>>
where
    F: FnMut(SearchProgress) + Send,
{
    search::search_huggingface(
        query,
        limit,
        filter,
        sort,
        &mut MeshSearchObserver(progress),
    )
    .await
}

fn add_command_hints(payload: &mut Value) {
    for result in payload["results"].as_array_mut().into_iter().flatten() {
        let model_ref = result["ref"].as_str().unwrap_or_default().to_string();
        result["show"] = format!("mesh-llm models show {model_ref}").into();
        result["download"] = format!("mesh-llm models download {model_ref}").into();
    }
}

/// Maximum concurrent availability lookups per search request.
const SEARCH_AVAILABILITY_MAX_CONCURRENCY: usize = 8;
/// Overall wall-clock budget for annotating search results with plugin availability.
const SEARCH_AVAILABILITY_OVERALL_DEADLINE: std::time::Duration = std::time::Duration::from_secs(3);

/// Best-effort annotation of search results with availability metadata from
/// configured and active `model_source.v1` plugins (for example CDN region,
/// NAS mount status, or BitTorrent seeder counts in `metadata`).
///
/// When no `model_source.v1` plugins are configured or active (the default),
/// or when `HF_HUB_OFFLINE=1`, this is a no-op and leaves `payload` untouched.
/// Plugin errors or timeouts are ignored so search never fails because of an
/// external model source.
pub async fn annotate_search_payload_with_model_sources(payload: &mut Value) {
    if super::download_policy::is_offline_mode() {
        return;
    }
    let configured_plugins = super::download_policy::configured_plugin_sources(None);
    if configured_plugins.is_empty() {
        return;
    }
    let Some(manager) = super::download_policy::active_plugin_manager() else {
        return;
    };
    let Ok(installed) = manager.model_source_plugins().await else {
        return;
    };
    let active_sources: Vec<String> = configured_plugins
        .into_iter()
        .filter_map(|configured| {
            installed
                .iter()
                .find(|plugin| {
                    plugin.available && plugin.plugin_name.eq_ignore_ascii_case(&configured)
                })
                .map(|plugin| plugin.plugin_name.clone())
        })
        .collect();
    if active_sources.is_empty() {
        return;
    }

    let Some(results) = payload["results"].as_array_mut() else {
        return;
    };

    let targets: Vec<(usize, String, Option<String>)> = results
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            let repo = extract_search_result_repo(item)?;
            let file = item.get("file").and_then(Value::as_str).map(str::to_string);
            Some((idx, repo, file))
        })
        .collect();
    if targets.is_empty() {
        return;
    }

    let semaphore = std::sync::Arc::new(tokio::sync::Semaphore::new(
        SEARCH_AVAILABILITY_MAX_CONCURRENCY,
    ));
    let mut tasks = tokio::task::JoinSet::new();
    for (idx, repo, file) in targets {
        for source_name in &active_sources {
            let manager = manager.clone();
            let semaphore = semaphore.clone();
            let source_name = source_name.clone();
            let repo = repo.clone();
            let file = file.clone();
            tasks.spawn(async move {
                let _permit = semaphore.acquire_owned().await.ok()?;
                let availability = manager
                    .model_source_availability(
                        &source_name,
                        &repo,
                        None,
                        file.as_deref(),
                        crate::plugin::model_source::MODEL_SOURCE_SEARCH_TIMEOUT,
                    )
                    .await
                    .ok()?;
                let value = serde_json::to_value(availability).ok()?;
                Some((idx, source_name, value))
            });
        }
    }

    let _ = tokio::time::timeout(SEARCH_AVAILABILITY_OVERALL_DEADLINE, async {
        while let Some(joined) = tasks.join_next().await {
            if let Ok(Some((idx, source_name, value))) = joined
                && let Some(item) = results.get_mut(idx)
                && let Some(obj) = item.as_object_mut()
            {
                let sources_entry = obj
                    .entry("sources")
                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                if let Some(sources_map) = sources_entry.as_object_mut() {
                    sources_map.insert(source_name, value);
                }
            }
        }
    })
    .await;
    tasks.abort_all();
}

/// Best-effort discovery of private/non-Hugging-Face models from opted-in
/// `model_source.v1` plugins that declare `supports_search = true` (for
/// example private corporate registries, S3 buckets, or local NAS shares).
pub async fn append_model_source_search_hits(payload: &mut Value, query: &str, limit: usize) {
    if super::download_policy::is_offline_mode() {
        return;
    }
    let configured_plugins = super::download_policy::configured_plugin_sources(None);
    if configured_plugins.is_empty() || limit == 0 {
        return;
    }
    let Some(manager) = super::download_policy::active_plugin_manager() else {
        return;
    };
    let Ok(installed) = manager.model_source_plugins().await else {
        return;
    };
    let search_plugins: Vec<String> = configured_plugins
        .into_iter()
        .filter_map(|configured| {
            installed
                .iter()
                .find(|plugin| {
                    plugin.available
                        && plugin.supports_search
                        && plugin.plugin_name.eq_ignore_ascii_case(&configured)
                })
                .map(|plugin| plugin.plugin_name.clone())
        })
        .collect();
    if search_plugins.is_empty() {
        return;
    }

    let effective_sources = super::download_policy::effective_sources_for_model(None);
    let plugin_precedes_hf = effective_sources
        .first()
        .is_some_and(|source| !super::download_policy::is_huggingface_source(source));

    let limit_u32 = u32::try_from(limit).unwrap_or(u32::MAX);
    let mut tasks = tokio::task::JoinSet::new();
    for (order, plugin_name) in search_plugins.into_iter().enumerate() {
        let manager = manager.clone();
        let query = query.to_string();
        tasks.spawn(async move {
            let results = manager
                .model_source_search(
                    &plugin_name,
                    &query,
                    limit_u32,
                    crate::plugin::model_source::MODEL_SOURCE_SEARCH_TIMEOUT,
                )
                .await
                .ok()?;
            Some((order, plugin_name, results.hits))
        });
    }

    let mut ordered_batches: Vec<(
        usize,
        String,
        Vec<mesh_llm_plugin::model_source::ModelSourceSearchHit>,
    )> = Vec::new();
    while let Some(joined) = tasks.join_next().await {
        if let Ok(Some(batch)) = joined {
            ordered_batches.push(batch);
        }
    }
    ordered_batches.sort_by_key(|(order, _, _)| *order);

    let Some(results) = payload["results"].as_array_mut() else {
        return;
    };
    let mut existing_refs: std::collections::BTreeSet<String> = results
        .iter()
        .filter_map(|item| item.get("ref").and_then(Value::as_str))
        .map(str::to_string)
        .collect();

    let mut plugin_entries = Vec::new();
    for (_, plugin_name, hits) in ordered_batches {
        for hit in hits {
            if plugin_entries.len() >= limit {
                break;
            }
            let model_ref = hit.model_ref.trim();
            if model_ref.is_empty() || !existing_refs.insert(model_ref.to_string()) {
                continue;
            }
            let mut entry = serde_json::json!({
                "ref": model_ref,
                "source": plugin_name,
                "show": format!("mesh-llm models show {model_ref}"),
                "download": format!("mesh-llm models download {model_ref}"),
            });
            if let Some(name) = hit.name {
                entry["name"] = name.into();
            }
            if let Some(description) = hit.description {
                entry["description"] = description.into();
            }
            if let Some(size_bytes) = hit.size_bytes {
                entry["size_bytes"] = size_bytes.into();
            }
            if let Some(revision) = hit.revision {
                entry["revision"] = revision.into();
            }
            if !hit.metadata.is_empty()
                && let Ok(meta) = serde_json::to_value(&hit.metadata)
            {
                entry["metadata"] = meta;
            }
            plugin_entries.push(entry);
        }
    }

    if plugin_entries.is_empty() {
        return;
    }

    // Reserve slots for private plugin hits even when Hugging Face filled the
    // full `limit` page so private models remain discoverable on common
    // queries, while keeping total results bounded by `limit`.
    let free_slots = limit.saturating_sub(results.len());
    let plugin_cap = if results.is_empty() {
        limit
    } else if plugin_precedes_hf {
        limit.div_ceil(2).max(free_slots)
    } else {
        (limit / 2).max(free_slots)
    };
    let plugin_take = plugin_entries.len().min(plugin_cap);
    let hf_keep = limit.saturating_sub(plugin_take);
    results.truncate(hf_keep);
    if plugin_precedes_hf {
        let existing = std::mem::take(results);
        results.extend(plugin_entries.into_iter().take(plugin_take));
        results.extend(existing);
    } else {
        results.extend(plugin_entries.into_iter().take(plugin_take));
    }
}

fn extract_search_result_repo(item: &Value) -> Option<String> {
    if let Some(repo) = item.get("repo").and_then(Value::as_str)
        && repo.contains('/')
    {
        return Some(repo.to_string());
    }
    let model_ref = item.get("ref").and_then(Value::as_str)?;
    let before_selector = model_ref.split(':').next().unwrap_or(model_ref);
    let before_rev = before_selector.split('@').next().unwrap_or(before_selector);
    let mut parts = before_rev.split('/');
    let (Some(org), Some(name)) = (parts.next(), parts.next()) else {
        return None;
    };
    if org.is_empty() || name.is_empty() {
        return None;
    }
    Some(format!("{org}/{name}"))
}
