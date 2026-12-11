pub mod direct;
pub(crate) mod http;
pub mod json_index;
pub mod pirateface;

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;

use crate::types::TorrentCandidate;

/// Pluggable torrent index resolver mapping a repository `(owner/repo, optional revision)`
/// to zero or more candidate torrents.
#[async_trait]
pub trait TorrentIndex: Send + Sync {
    /// Human-readable identifier of this index (e.g. `"pirateface"`, `"json_index"`, `"gossip"`).
    fn name(&self) -> &str;

    /// Resolve available torrents for `repo` (and optional pinned `revision`).
    async fn resolve_repo(
        &self,
        repo: &str,
        revision: Option<&str>,
    ) -> Result<Vec<TorrentCandidate>>;
}

/// Ordered registry of configured [`TorrentIndex`] resolvers.
#[derive(Clone, Default)]
pub struct IndexRegistry {
    indexes: Vec<Arc<dyn TorrentIndex>>,
}

impl IndexRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, index: Arc<dyn TorrentIndex>) {
        self.indexes.push(index);
    }

    pub fn is_empty(&self) -> bool {
        self.indexes.is_empty()
    }

    pub fn names(&self) -> Vec<&str> {
        self.indexes.iter().map(|idx| idx.name()).collect()
    }

    /// Query every configured index in order, collecting all candidates while
    /// logging and skipping transient errors from individual indexes.
    pub async fn resolve_repo(&self, repo: &str, revision: Option<&str>) -> Vec<TorrentCandidate> {
        let mut candidates = Vec::new();
        for index in &self.indexes {
            match index.resolve_repo(repo, revision).await {
                Ok(found) => candidates.extend(found),
                Err(error) => {
                    tracing::warn!(
                        index = index.name(),
                        repo,
                        revision = revision.unwrap_or(""),
                        "torrent index resolution failed: {error:#}"
                    );
                }
            }
        }
        candidates
    }
}
