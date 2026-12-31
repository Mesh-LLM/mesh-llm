//! Transactions for the running node's persisted configuration.

use super::Node;
use crate::mesh::node_requirements::preflight_pushed_config_for_current_node;
use crate::runtime::config_state::{ApplyResult, ConfigApplyMode};
use std::sync::Arc;

mod exchange_grants;
pub(crate) mod plugin_command_approval;

impl Node {
    /// Last applied settings. Callers must reapply any process-level CLI overrides.
    pub(crate) async fn applied_config(&self) -> crate::plugin::MeshConfig {
        self.config_state.lock().await.config().clone()
    }

    #[cfg(test)]
    pub(crate) async fn set_applied_config_for_test(&self, config: crate::plugin::MeshConfig) {
        *self.config_state.lock().await =
            crate::runtime::config_state::ConfigState::in_memory(config);
    }

    #[cfg(test)]
    pub(crate) async fn replace_config_state_for_test(
        &self,
        path: &std::path::Path,
    ) -> anyhow::Result<()> {
        let state = crate::runtime::config_state::ConfigState::load(path)?;
        let revision = state.revision();
        *self.config_state.lock().await = state;
        let _ = self.config_revision_tx.send(revision);
        Ok(())
    }

    /// Even a refused draft can reveal a newer access policy on disk.
    fn read_applied_access_settings(&self, applied: bool) {
        let state = self.config_state.blocking_lock();
        if state.is_in_memory() {
            if applied {
                self.private_nodes.apply_in_memory(state.config());
                self.request_tier_owners.apply_in_memory(state.config());
            }
        } else {
            drop(state);
            self.private_nodes.reload_now();
            self.request_tier_owners.reload_now();
        }
    }

    pub(crate) async fn apply_runtime_config(
        &self,
        mesh_config: crate::plugin::MeshConfig,
        raw_toml: Option<String>,
        expected_revision: u64,
    ) -> anyhow::Result<(ApplyResult, u64, [u8; 32])> {
        let config_state = Arc::clone(&self.config_state);
        let node = self.clone();
        let runtime = tokio::runtime::Handle::current();
        let current_plugins = self.config_state.lock().await.config().plugins.clone();
        let enforced = self
            .plugin_manager()
            .await
            .map(|manager| manager.enforced_approvals())
            .unwrap_or_default();
        tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            if let Err(error) =
                preflight_pushed_config_for_current_node(&mesh_config, &current_plugins, &enforced)
            {
                node.read_applied_access_settings(false);
                return Err(error);
            }
            let applied = exchange_grants::apply_with_exchange_grants_and_raw_toml(
                Arc::clone(&config_state),
                mesh_config,
                raw_toml.as_deref(),
                expected_revision,
                crate::runtime::config_state::PendingConfigApply::persist,
                || runtime.block_on(node.plugin_manager()),
                runtime.clone(),
            );
            node.read_applied_access_settings(applied.0.is_applied());
            if let Some(revision) = committed_revision(&applied.0) {
                node.config_revision_tx.send_if_modified(|published| {
                    if revision > *published {
                        *published = revision;
                        true
                    } else {
                        false
                    }
                });
            }
            Ok(applied)
        })
        .await
        .map_err(|e| anyhow::anyhow!("config apply task panicked: {e}"))?
    }
}

fn committed_revision(result: &ApplyResult) -> Option<u64> {
    match result {
        ApplyResult::Applied {
            apply_mode: ConfigApplyMode::Noop,
            ..
        } => None,
        ApplyResult::Applied { revision, .. }
        | ApplyResult::AppliedWithRestartRequired { revision, .. }
        | ApplyResult::PersistedWithRevisionTrackingError { revision, .. } => Some(*revision),
        _ => None,
    }
}

#[cfg(test)]
fn apply_config_with_persistence<F>(
    config_state: Arc<tokio::sync::Mutex<crate::runtime::config_state::ConfigState>>,
    mesh_config: crate::plugin::MeshConfig,
    expected_revision: u64,
    persist: F,
) -> (crate::runtime::config_state::ApplyResult, u64, [u8; 32])
where
    F: FnOnce(
        &crate::runtime::config_state::PendingConfigApply,
    ) -> crate::runtime::config_state::ConfigPersistence,
{
    apply_config_with_persistence_and_raw_toml(
        config_state,
        mesh_config,
        None,
        expected_revision,
        persist,
        |_| {},
    )
}

fn apply_config_with_persistence_and_raw_toml<F>(
    config_state: Arc<tokio::sync::Mutex<crate::runtime::config_state::ConfigState>>,
    mesh_config: crate::plugin::MeshConfig,
    raw_toml: Option<&str>,
    expected_revision: u64,
    persist: F,
    committed: impl FnOnce(&crate::runtime::config_state::ApplyResult),
) -> (crate::runtime::config_state::ApplyResult, u64, [u8; 32])
where
    F: FnOnce(
        &crate::runtime::config_state::PendingConfigApply,
    ) -> crate::runtime::config_state::ConfigPersistence,
{
    use crate::runtime::config_state::apply_prepared_config_with_live_logging;

    // Applies must remain serialized from revision preflight through commit so
    // a stale request cannot persist after a newer revision wins. The lock is
    // independent from `config_state`, letting snapshots and watches proceed
    // while the synchronous config and sidecar writes run.
    let apply_serialization_lock = {
        let state = config_state.blocking_lock();
        state.apply_serialization_lock()
    };
    let _apply_serialization_guard = apply_serialization_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let preparation = {
        let state = config_state.blocking_lock();
        state.prepare_apply_with_raw_toml(mesh_config, raw_toml, expected_revision)
    };
    let result =
        apply_prepared_config_with_live_logging(preparation, persist, |pending, persistence| {
            let mut state = config_state.blocking_lock();
            state.finish_apply(pending, persistence)
        });
    // Publish approvals in commit order under the serialization lock.
    committed(&result);
    let state = config_state.blocking_lock();
    let current_revision = state.revision();
    let current_hash = *state.config_hash();
    (result, current_revision, current_hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn config_persistence_releases_config_state_mutex() {
        let directory = std::env::temp_dir().join(format!(
            "mesh-llm-owner-control-config-lock-{}",
            rand::random::<u64>()
        ));
        std::fs::create_dir_all(&directory).expect("create test directory");
        let config_path = directory.join("config.toml");
        let config_state = Arc::new(tokio::sync::Mutex::new(
            crate::runtime::config_state::ConfigState::load(&config_path)
                .expect("load config state"),
        ));
        let persistence_lock_check = Arc::clone(&config_state);
        let apply_state = Arc::clone(&config_state);
        let config = crate::plugin::MeshConfig {
            version: Some(1),
            ..Default::default()
        };

        let (result, revision, _hash) = tokio::task::spawn_blocking(move || {
            apply_config_with_persistence(apply_state, config, 0, |pending| {
                assert!(
                    persistence_lock_check.try_lock().is_ok(),
                    "config_state mutex must be released while config persistence runs"
                );
                pending.persist()
            })
        })
        .await
        .expect("config apply task should not panic");

        assert!(
            matches!(
                result,
                crate::runtime::config_state::ApplyResult::Applied { revision: 1, .. }
            ),
            "config apply should commit after persistence: {result:?}"
        );
        assert_eq!(revision, 1);
        std::fs::remove_dir_all(&directory).ok();
    }
}
