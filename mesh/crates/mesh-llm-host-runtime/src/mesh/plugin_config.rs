use super::Node;
use crate::runtime::config_state::{ApplyResult, ConfigApplyMode};
use std::collections::BTreeMap;
use std::sync::Arc;

impl Node {
    /// Whether the operator enabled `exclusive_gpu = true` for `plugin_id` in
    /// the live config, opting into unloading on-demand native models before
    /// routing inference requests to this plugin.
    pub(crate) async fn plugin_exclusive_gpu_enabled(&self, plugin_id: &str) -> bool {
        self.config_state
            .lock()
            .await
            .config()
            .plugins
            .iter()
            .any(|plugin| plugin.name == plugin_id && plugin.exclusive_gpu_enabled())
    }

    pub(crate) async fn set_plugin_web_ui_enabled(
        &self,
        plugin_name: &str,
        enabled: bool,
    ) -> anyhow::Result<()> {
        let config_state = Arc::clone(&self.config_state);
        let revision_tx = Arc::clone(&self.config_revision_tx);
        let plugin_name = plugin_name.to_string();
        let apply_result = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            let apply_serialization_lock = {
                let state = config_state.blocking_lock();
                state.apply_serialization_lock()
            };
            let _apply_serialization_guard = apply_serialization_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut state = config_state.blocking_lock();
            let expected_revision = state.revision();
            let mut config = state.config().clone();
            match config
                .plugins
                .iter_mut()
                .find(|plugin| plugin.name == plugin_name)
            {
                Some(plugin) => plugin.web_ui_enabled = Some(enabled),
                None => config.plugins.push(crate::plugin::PluginConfigEntry {
                    operation_bindings: Vec::new(),
                    approve_operations: Vec::new(),
                    name: plugin_name,
                    enabled: None,
                    web_ui_enabled: Some(enabled),
                    web_ui_primary_tab: None,
                    allow_peer_blocks: None,
                    allow_inference_observation: None,
                    allow_receipt_evidence: None,
                    exclusive_gpu: None,
                    openai_exchange_grant: None,
                    command: None,
                    args: Vec::new(),
                    models: None,
                    settings: BTreeMap::new(),
                    startup: crate::plugin::PluginStartupConfig::default(),
                }),
            }
            let result = state.apply(config, expected_revision);
            Ok((result, state.revision()))
        })
        .await
        .map_err(|error| anyhow::anyhow!("plugin web UI config task panicked: {error}"))??;

        match apply_result {
            (ApplyResult::Applied { apply_mode, .. }, revision) => {
                if apply_mode == ConfigApplyMode::Staged {
                    let _ = revision_tx.send(revision);
                }
                Ok(())
            }
            (ApplyResult::AppliedWithRestartRequired { revision, .. }, _) => {
                let _ = revision_tx.send(revision);
                Ok(())
            }
            (
                ApplyResult::PersistedWithRevisionTrackingError {
                    revision, error, ..
                },
                _,
            ) => {
                let _ = revision_tx.send(revision);
                anyhow::bail!(error)
            }
            (ApplyResult::RevisionConflict { current_revision }, _) => {
                anyhow::bail!("config revision conflict at revision {current_revision}")
            }
            (ApplyResult::ValidationError { error, .. }, _)
            | (ApplyResult::PersistError(error), _) => anyhow::bail!(error),
        }
    }

    pub(crate) async fn set_plugin_web_ui_primary_tab(
        &self,
        plugin_name: &str,
        primary_tab_enabled: bool,
    ) -> anyhow::Result<()> {
        let config_state = Arc::clone(&self.config_state);
        let revision_tx = Arc::clone(&self.config_revision_tx);
        let plugin_name = plugin_name.to_string();
        let apply_result = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            let apply_serialization_lock = {
                let state = config_state.blocking_lock();
                state.apply_serialization_lock()
            };
            let _apply_serialization_guard = apply_serialization_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut state = config_state.blocking_lock();
            let expected_revision = state.revision();
            let mut config = state.config().clone();
            match config
                .plugins
                .iter_mut()
                .find(|plugin| plugin.name == plugin_name)
            {
                Some(plugin) => plugin.web_ui_primary_tab = Some(primary_tab_enabled),
                None => config.plugins.push(crate::plugin::PluginConfigEntry {
                    operation_bindings: Vec::new(),
                    approve_operations: Vec::new(),
                    name: plugin_name,
                    enabled: None,
                    web_ui_enabled: None,
                    web_ui_primary_tab: Some(primary_tab_enabled),
                    allow_peer_blocks: None,
                    allow_inference_observation: None,
                    allow_receipt_evidence: None,
                    exclusive_gpu: None,
                    openai_exchange_grant: None,
                    command: None,
                    args: Vec::new(),
                    models: None,
                    settings: BTreeMap::new(),
                    startup: crate::plugin::PluginStartupConfig::default(),
                }),
            }
            let result = state.apply(config, expected_revision);
            Ok((result, state.revision()))
        })
        .await
        .map_err(|error| anyhow::anyhow!("plugin web UI config task panicked: {error}"))??;

        match apply_result {
            (ApplyResult::Applied { apply_mode, .. }, revision) => {
                if apply_mode == ConfigApplyMode::Staged {
                    let _ = revision_tx.send(revision);
                }
                Ok(())
            }
            (ApplyResult::AppliedWithRestartRequired { revision, .. }, _) => {
                let _ = revision_tx.send(revision);
                Ok(())
            }
            (
                ApplyResult::PersistedWithRevisionTrackingError {
                    revision, error, ..
                },
                _,
            ) => {
                let _ = revision_tx.send(revision);
                anyhow::bail!(error)
            }
            (ApplyResult::RevisionConflict { current_revision }, _) => {
                anyhow::bail!("config revision conflict at revision {current_revision}")
            }
            (ApplyResult::ValidationError { error, .. }, _)
            | (ApplyResult::PersistError(error), _) => anyhow::bail!(error),
        }
    }

    pub(crate) async fn plugin_settings(&self, plugin_name: &str) -> BTreeMap<String, toml::Value> {
        let state = self.config_state.lock().await;
        state
            .config()
            .plugins
            .iter()
            .find(|plugin| plugin.name == plugin_name)
            .map(|plugin| plugin.settings.clone())
            .unwrap_or_default()
    }

    pub(crate) async fn patch_plugin_settings(
        &self,
        plugin_name: &str,
        settings: BTreeMap<String, toml::Value>,
        unset: Vec<String>,
    ) -> anyhow::Result<BTreeMap<String, toml::Value>> {
        let config_state = Arc::clone(&self.config_state);
        let revision_tx = Arc::clone(&self.config_revision_tx);
        let plugin_name = plugin_name.to_string();
        let apply_result = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            let apply_serialization_lock = {
                let state = config_state.blocking_lock();
                state.apply_serialization_lock()
            };
            let _apply_serialization_guard = apply_serialization_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut state = config_state.blocking_lock();
            let expected_revision = state.revision();
            let mut config = state.config().clone();
            let plugin = match config
                .plugins
                .iter_mut()
                .find(|plugin| plugin.name == plugin_name)
            {
                Some(plugin) => plugin,
                None => {
                    config.plugins.push(crate::plugin::PluginConfigEntry {
                        operation_bindings: Vec::new(),
                        approve_operations: Vec::new(),
                        name: plugin_name.clone(),
                        enabled: None,
                        web_ui_enabled: None,
                        web_ui_primary_tab: None,
                        allow_peer_blocks: None,
                        allow_inference_observation: None,
                        allow_receipt_evidence: None,
                        exclusive_gpu: None,
                        openai_exchange_grant: None,
                        command: None,
                        args: Vec::new(),
                        models: None,
                        settings: BTreeMap::new(),
                        startup: crate::plugin::PluginStartupConfig::default(),
                    });
                    config.plugins.last_mut().expect("new plugin entry")
                }
            };
            for key in unset {
                plugin.settings.remove(&key);
            }
            plugin.settings.extend(settings);
            let updated_settings = plugin.settings.clone();
            let result = state.apply(config, expected_revision);
            Ok((result, state.revision(), updated_settings))
        })
        .await
        .map_err(|error| anyhow::anyhow!("plugin settings config task panicked: {error}"))??;

        match apply_result {
            (ApplyResult::Applied { apply_mode, .. }, revision, settings) => {
                if apply_mode == ConfigApplyMode::Staged {
                    let _ = revision_tx.send(revision);
                }
                Ok(settings)
            }
            (ApplyResult::AppliedWithRestartRequired { revision, .. }, _, settings) => {
                let _ = revision_tx.send(revision);
                Ok(settings)
            }
            (
                ApplyResult::PersistedWithRevisionTrackingError {
                    revision, error, ..
                },
                _,
                _,
            ) => {
                let _ = revision_tx.send(revision);
                anyhow::bail!(error)
            }
            (ApplyResult::RevisionConflict { current_revision }, _, _) => {
                anyhow::bail!("config revision conflict at revision {current_revision}")
            }
            (ApplyResult::ValidationError { error, .. }, _, _)
            | (ApplyResult::PersistError(error), _, _) => anyhow::bail!(error),
        }
    }
}
