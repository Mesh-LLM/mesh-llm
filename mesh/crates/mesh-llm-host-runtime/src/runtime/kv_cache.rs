//! Disk prompt-cache (KV) status and eviction.
//!
//! The operations here are host mechanisms: which manager is live, what it
//! reports, and how eviction touches the store. The plugin-facing runtime
//! control RPC owns the request shapes and policy around them.

use serde::Serialize;
use skippy_cache::{
    L3ActivitySnapshot, L3EffectiveState, L3EffectiveStatus, L3InventoryEntry, L3StateReason,
    MANIFEST_VERSION, StoreReconciliation, StoreUsage,
};

use crate::runtime::kv_disk_config::{
    KvDiskConfigSources, node_kv_disk_cache, node_kv_disk_manager,
};

#[derive(Debug, Serialize)]
struct KvCacheConfiguredPayload {
    mode: mesh_llm_config::KvDiskTierMode,
    directory: std::path::PathBuf,
    budget_bytes: Option<u64>,
    minimum_free_bytes: u64,
    sources: KvDiskConfigSources,
}

#[derive(Debug, Serialize)]
struct KvCacheEffectivePayload {
    state: String,
    reason: Option<String>,
    manager: Option<L3EffectiveStatus>,
}

#[derive(Debug, Serialize)]
pub(crate) struct KvCacheStatusPayload {
    version: u32,
    format_version: u32,
    configured: KvCacheConfiguredPayload,
    effective: KvCacheEffectivePayload,
    usage: Option<StoreUsage>,
    activity: Option<L3ActivitySnapshot>,
    reconciliation: Option<StoreReconciliation>,
    inventory: Vec<L3InventoryEntry>,
}

#[derive(Clone, Debug)]
pub(crate) enum KvCacheOperation {
    Prune {
        target_bytes: Option<u64>,
        model_identity: Option<String>,
    },
    Clear {
        model_identity: Option<String>,
    },
}

#[derive(Debug)]
pub(crate) struct KvCacheOperationResult {
    pub(crate) status_json: Vec<u8>,
    pub(crate) freed_bytes: Option<u64>,
}

/// Trim the model filter so it compares with the identity in cache manifests.
pub(crate) fn normalize_model_identity(identity: Option<String>) -> Result<Option<String>, String> {
    match identity {
        Some(identity) => {
            let trimmed = identity.trim();
            if trimmed.is_empty() {
                return Err("model_identity must not be empty".to_string());
            }
            Ok(Some(trimmed.to_string()))
        }
        None => Ok(None),
    }
}

pub(crate) async fn execute_operation(
    operation: KvCacheOperation,
) -> anyhow::Result<KvCacheOperationResult> {
    let freed_bytes = match operation {
        KvCacheOperation::Prune {
            target_bytes,
            model_identity,
        } => {
            let manager = node_kv_disk_manager()
                .ok_or_else(|| anyhow::anyhow!("disk prompt cache is not active"))?;
            let target = target_bytes.unwrap_or_else(|| {
                manager
                    .limits()
                    .budget_bytes
                    .saturating_mul(85)
                    .checked_div(100)
                    .unwrap_or(0)
            });
            Some(
                tokio::task::spawn_blocking(move || match model_identity.as_deref() {
                    Some(identity) if identity.trim().is_empty() => {
                        anyhow::bail!("model_identity must not be empty")
                    }
                    Some(identity) => manager.prune_model_to(identity, target),
                    None => manager.prune_to(target),
                })
                .await??,
            )
        }
        KvCacheOperation::Clear { model_identity } => {
            let manager = node_kv_disk_manager()
                .ok_or_else(|| anyhow::anyhow!("disk prompt cache is not active"))?;
            Some(
                tokio::task::spawn_blocking(move || match model_identity.as_deref() {
                    Some(identity) if identity.trim().is_empty() => {
                        anyhow::bail!("model_identity must not be empty")
                    }
                    Some(identity) => manager.clear_model(identity),
                    None => manager.clear(),
                })
                .await??,
            )
        }
    };
    Ok(KvCacheOperationResult {
        status_json: serde_json::to_vec(&status_payload()?)?,
        freed_bytes,
    })
}

pub(crate) fn status_payload() -> anyhow::Result<KvCacheStatusPayload> {
    let cache =
        node_kv_disk_cache().ok_or_else(|| anyhow::anyhow!("disk cache not initialized"))?;
    let configured = cache.configured;
    let (effective, usage, activity, reconciliation, inventory) = match cache.manager {
        Some(manager) => {
            let manager_status = manager.effective_status();
            (
                KvCacheEffectivePayload {
                    state: match manager_status.state {
                        L3EffectiveState::Active => "active",
                        L3EffectiveState::ReadOnlyLowSpace => "read_only_low_space",
                        L3EffectiveState::Degraded => "degraded",
                    }
                    .to_string(),
                    reason: manager_status.reason.map(|reason| {
                        match reason {
                            L3StateReason::ReadOnlyLowSpace => "read_only_low_space",
                            L3StateReason::InsufficientSpace => "insufficient_space",
                            L3StateReason::StorageError => "storage_error",
                        }
                        .to_string()
                    }),
                    manager: Some(manager_status),
                },
                Some(manager.usage()?),
                Some(manager.activity()?),
                Some(manager.reconciliation()),
                manager.inventory()?,
            )
        }
        None if !configured.enabled() => (
            KvCacheEffectivePayload {
                state: "off".to_string(),
                reason: None,
                manager: None,
            },
            None,
            None,
            None,
            Vec::new(),
        ),
        None => (
            KvCacheEffectivePayload {
                state: "degraded".to_string(),
                reason: Some(if configured.budget_bytes == Some(0) {
                    "budget_below_entry_floor".to_string()
                } else {
                    "storage_unavailable".to_string()
                }),
                manager: None,
            },
            None,
            None,
            None,
            Vec::new(),
        ),
    };
    Ok(KvCacheStatusPayload {
        version: 1,
        format_version: MANIFEST_VERSION,
        configured: KvCacheConfiguredPayload {
            mode: configured.mode,
            directory: configured.directory,
            budget_bytes: configured.budget_bytes,
            minimum_free_bytes: configured.minimum_free_bytes,
            sources: configured.sources,
        },
        effective,
        usage,
        activity,
        reconciliation,
        inventory,
    })
}
