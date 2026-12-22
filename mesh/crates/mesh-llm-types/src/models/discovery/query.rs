//! Validated catalog queries shared by HTTP and in-process consumers.

use super::{MeshModel, MeshModelKind, MeshModelPage, MeshModelQuery};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

const DEFAULT_LIMIT: usize = 100;
const MAX_LIMIT: usize = 500;

/// Select a bounded page from one collected snapshot. Cursors expire when the
/// matching snapshot changes, rather than silently skipping changed records.
pub fn query_models(models: Vec<MeshModel>, query: MeshModelQuery) -> Result<MeshModelPage> {
    let limit = query.limit.unwrap_or(DEFAULT_LIMIT);
    ensure!(
        (1..=MAX_LIMIT).contains(&limit),
        "limit must be between 1 and {MAX_LIMIT}"
    );
    ensure!(
        query.kind != Some(MeshModelKind::Unknown),
        "unknown model kind"
    );
    let mut models = super::catalog::group_replicas(models);
    models.retain(|model| matches_query(model, &query));
    models.sort_by(|a, b| a.id.cmp(&b.id));
    let fingerprint = snapshot_fingerprint(&models, &query)?;
    let start = match query.cursor.as_deref() {
        Some(cursor) => cursor_offset(cursor, &fingerprint, models.len())?,
        None => 0,
    };
    let end = start.saturating_add(limit).min(models.len());
    let next_cursor = (end < models.len()).then(|| format!("{fingerprint}:{end}"));
    Ok(MeshModelPage {
        data: models.into_iter().skip(start).take(limit).collect(),
        next_cursor,
    })
}

fn matches_query(model: &MeshModel, query: &MeshModelQuery) -> bool {
    if query.kind == Some(MeshModelKind::Llm)
        && query
            .workload_class
            .is_some_and(|class| class != super::ModelWorkloadClass::CausalGeneration)
    {
        return false;
    }
    let class = query.workload_class.or_else(|| {
        (query.kind == Some(MeshModelKind::Llm))
            .then_some(super::ModelWorkloadClass::CausalGeneration)
    });
    let providers: Vec<_> = model
        .providers
        .iter()
        .filter(|provider| class.is_none_or(|class| provider.workload_class == Some(class)))
        .collect();
    query.kind.is_none_or(|kind| model.kind == kind)
        && !providers.is_empty()
        && query.available.is_none_or(|available| {
            providers.iter().any(|provider| provider.available) == available
        })
}

fn snapshot_fingerprint(models: &[MeshModel], query: &MeshModelQuery) -> Result<String> {
    let bytes = serde_json::to_vec(&(models, query.workload_class, query.kind, query.available))?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

fn cursor_offset(cursor: &str, fingerprint: &str, length: usize) -> Result<usize> {
    ensure!(cursor.len() <= 90, "invalid cursor");
    let (snapshot, offset) = cursor.split_once(':').context("invalid cursor")?;
    ensure!(
        snapshot == fingerprint,
        "cursor snapshot expired; restart the model list"
    );
    let offset: usize = offset.parse().context("invalid cursor offset")?;
    ensure!(offset > 0 && offset < length, "invalid cursor offset");
    Ok(offset)
}

/// Resolve an exact serving ID or the unambiguous quant alias of one artifact.
pub fn resolve_model<'a>(models: &'a [MeshModel], id: &str) -> Option<&'a MeshModel> {
    crate::mesh::model_names::resolve_public_id(
        id,
        models.iter().map(|model| (model, model.id.as_str())),
    )
}

pub fn lookup(models: Vec<MeshModel>, id: &str) -> Result<MeshModel> {
    validate_id(id)?;
    let models = if crate::mesh::model_names::is_artifact_id(id) {
        models
    } else {
        super::catalog::group_replicas(models)
    };
    resolve_model(&models, id)
        .cloned()
        .context("model not found")
}

pub fn validate_id(id: &str) -> Result<()> {
    ensure!(
        !id.trim().is_empty() && id.len() <= 4096 && !id.chars().any(char::is_control),
        "invalid model id"
    );
    Ok(())
}
