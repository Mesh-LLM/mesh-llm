//! Whether each `approve_operations` name is one a payment can be made under.
//! A misspelled name would leave its owner believing payments are checked.

use super::{MeshConfig, PluginManager, PluginSummary};
use anyhow::{Context, Result, bail};
use mesh_llm_plugin_manager::{InstalledPluginMetadata, PluginStore, default_store_root};
use std::collections::BTreeSet;

/// Refuses a name that no configured binding and no installed manifest lists.
/// For the node that will run `config`: another machine's installs differ.
pub(crate) fn check_approval_names(config: &MeshConfig) -> Result<()> {
    let mut known: BTreeSet<&String> = BTreeSet::new();
    for grant in config.plugins.iter().flat_map(|e| &e.operation_bindings) {
        known.insert(&grant.setup_operation);
        known.extend(&grant.operations);
    }
    let required = || {
        config.plugins.iter().flat_map(|entry| {
            let names = entry.approve_operations.iter();
            names.map(move |name| (&entry.name, name))
        })
    };
    if required().all(|(_, name)| known.contains(name)) {
        return Ok(());
    }
    // An unreadable store runs no installed plugin, so startup carries on and
    // the name shows as checking nothing.
    let Ok(installed) = installed_plugins() else {
        return Ok(());
    };
    for plugin in &installed {
        for request in plugin.manifest.iter().flat_map(|m| &m.operation_bindings) {
            known.insert(&request.setup_operation);
            known.extend(&request.operations);
        }
    }
    if let Some((approver, name)) = required().find(|(_, name)| !known.contains(name)) {
        let allowed = known.into_iter().cloned().collect::<Vec<_>>().join(", ");
        let allowed = if allowed.is_empty() {
            "none until the paying plugin's operation_bindings are set up".to_string()
        } else {
            allowed
        };
        bail!(
            "plugin '{approver}': approve_operations names unknown operation '{name}'; \
             correct the name or remove the entry (allowed: {allowed})"
        );
    }
    Ok(())
}

fn installed_plugins() -> Result<Vec<InstalledPluginMetadata>> {
    #[cfg(test)]
    if std::env::var_os("MESH_LLM_PLUGIN_DIR").is_none() {
        return Ok(Vec::new());
    }
    let root = default_store_root().context("Cannot determine plugin install root")?;
    PluginStore::new(root).list()
}

fn idle_message(operation: &str) -> String {
    format!(
        "approve_operations '{operation}' checks nothing right now: \
         no enabled plugin binding sends it"
    )
}

impl PluginManager {
    /// Logs the required approvals no loaded binding can trigger, and keeps
    /// them for the plugin status. Runs after grants are applied.
    pub(super) fn note_idle_approvals(&self, config: &MeshConfig) {
        let sendable = self
            .inner
            .operation_bindings
            .sendable_operations(|provider| self.inner.plugins.contains_key(provider));
        let mut idle = Vec::new();
        for entry in &config.plugins {
            for name in &entry.approve_operations {
                if !sendable.contains(name) {
                    let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Warning {
                        message: idle_message(name),
                        context: Some("plugins".to_string()),
                    });
                    idle.push((entry.name.clone(), name.clone()));
                }
            }
        }
        self.inner.operation_approvals.set_idle(idle);
    }

    pub(super) fn project_approval_status(&self, summaries: &mut [PluginSummary]) {
        let idle = self.inner.operation_approvals.idle();
        for summary in summaries {
            let names = idle
                .iter()
                .filter(|(approver, _)| *approver == summary.name);
            let warnings: Vec<_> = names.map(|(_, name)| idle_message(name)).collect();
            for warning in warnings {
                match &mut summary.error {
                    None => summary.error = Some(warning),
                    Some(error) if !error.contains(&warning) => {
                        *error = format!("{error}; {warning}");
                    }
                    Some(_) => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(approve: &str, payer_enabled: bool) -> MeshConfig {
        serde_json::from_value(serde_json::json!({
            "plugin": [
                {"name": "rules", "command": "x", "approve_operations": [approve]},
                {"name": "payer", "command": "x", "enabled": payer_enabled, "operation_bindings": [{
                    "name": "wallet", "provider": "wallet", "profile": "one",
                    "setup_operation": "wallet_open", "setup_input_json": "{}",
                    "operations": ["wallet_pay", "wallet_pay_onchain"],
                }]},
            ],
        }))
        .unwrap()
    }

    #[test]
    fn a_misspelled_name_is_refused_with_the_allowed_ones() {
        let error = check_approval_names(&config("wallet_pya", true)).unwrap_err();
        assert_eq!(
            error.to_string(),
            "plugin 'rules': approve_operations names unknown operation 'wallet_pya'; \
             correct the name or remove the entry \
             (allowed: wallet_open, wallet_pay, wallet_pay_onchain)"
        );
    }

    #[test]
    fn a_name_bound_only_by_a_disabled_entry_is_still_known() {
        check_approval_names(&config("wallet_pay", false)).unwrap();
    }

    #[test]
    fn only_node_start_and_pushed_config_refuse_a_name() {
        // The shared resolver also serves one-shot and sender-side callers.
        let mode = crate::plugin::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        };
        crate::plugin::resolve_plugins(&config("wallet_pya", true), mode).unwrap();
    }

    #[test]
    fn a_broken_install_does_not_refuse_a_configured_name() {
        let store = tempfile::tempdir().unwrap();
        let broken = store.path().join("broken");
        std::fs::create_dir_all(&broken).unwrap();
        std::fs::write(broken.join("plugin.json"), "not json").unwrap();
        mesh_llm_config::with_env_override_for_test(
            "MESH_LLM_PLUGIN_DIR",
            store.path().to_str().unwrap(),
            || {
                check_approval_names(&config("wallet_pay", true)).unwrap();
            },
        );
    }
}
