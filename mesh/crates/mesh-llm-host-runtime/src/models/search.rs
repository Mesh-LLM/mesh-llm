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

/// Best-effort annotation of search results with availability metadata from
/// configured and active `model_source.v1` plugins (for example seeder counts,
/// infohashes, or license-gate flags).
///
/// When no `model_source.v1` plugins are configured or active (the default),
/// this is a no-op and leaves `payload` untouched. Plugin errors or timeouts
/// are ignored so search never fails because of an external model source.
pub async fn annotate_search_payload_with_model_sources(payload: &mut Value) {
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

    let mut tasks = tokio::task::JoinSet::new();
    for (idx, repo, file) in targets {
        for source_name in &active_sources {
            let manager = manager.clone();
            let source_name = source_name.clone();
            let repo = repo.clone();
            let file = file.clone();
            tasks.spawn(async move {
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
