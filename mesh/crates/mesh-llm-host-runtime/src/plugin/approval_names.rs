//! Whether each `approve_operations` name is one a payment can be made under.
//! A misspelled name would leave its owner believing payments are checked.

use super::{MeshConfig, PluginManager, PluginSummary};
use anyhow::{Context, Result, bail};
use mesh_llm_plugin_manager::{InstalledPluginMetadata, PluginStore, default_store_root};
use std::collections::BTreeSet;

/// Refuses a name that no configured binding and no installed manifest lists.
/// Returns each `(approver, name)` that no binding can send as `config` stands.
pub(crate) fn check_approval_names(config: &MeshConfig) -> Result<Vec<(String, String)>> {
    if config
        .plugins
        .iter()
        .all(|entry| entry.approve_operations.is_empty())
    {
        return Ok(Vec::new());
    }
    classify(config, &installed_plugins()?)
}

fn idle_message(operation: &str) -> String {
    format!(
        "approve_operations '{operation}' checks nothing right now: \
         no enabled plugin binding sends it"
    )
}

impl PluginManager {
    /// Logs the required approvals nothing can trigger, and keeps them for the
    /// plugin status. Runs at start and after each applied config.
    pub(super) fn note_idle_approvals(&self, config: &MeshConfig) {
        let idle = check_approval_names(config).unwrap_or_default();
        for (_, operation) in &idle {
            let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Warning {
                message: idle_message(operation),
                context: Some("plugins".to_string()),
            });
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
            if summary.error.is_none() && !warnings.is_empty() {
                summary.error = Some(warnings.join("; "));
            }
        }
    }
}

fn installed_plugins() -> Result<Vec<InstalledPluginMetadata>> {
    #[cfg(test)]
    if std::env::var_os("MESH_LLM_PLUGIN_DIR").is_none() {
        return Ok(Vec::new());
    }
    let root = default_store_root().context("Cannot determine plugin install root")?;
    PluginStore::new(root)
        .list()
        .context("Cannot read installed plugins to check approve_operations")
}

fn classify(
    config: &MeshConfig,
    installed: &[InstalledPluginMetadata],
) -> Result<Vec<(String, String)>> {
    let disabled = |name: &str| {
        config
            .plugins
            .iter()
            .any(|entry| entry.name == name && entry.enabled == Some(false))
    };
    let mut known = BTreeSet::new();
    let mut bound = BTreeSet::new();
    for entry in &config.plugins {
        for grant in &entry.operation_bindings {
            let names = std::iter::once(&grant.setup_operation).chain(&grant.operations);
            known.extend(names.clone().cloned());
            if !disabled(&entry.name) && !disabled(&grant.provider) {
                bound.extend(names.cloned());
            }
        }
    }
    for plugin in installed {
        // A config entry with bindings of its own replaces the package's.
        let replaced = config
            .plugins
            .iter()
            .any(|entry| entry.name == plugin.name && !entry.operation_bindings.is_empty());
        for request in plugin.manifest.iter().flat_map(|m| &m.operation_bindings) {
            let names = std::iter::once(&request.setup_operation).chain(&request.operations);
            known.extend(names.clone().cloned());
            if plugin.enabled && !replaced && !disabled(&plugin.name) {
                bound.extend(names.cloned());
            }
        }
    }
    let mut idle = Vec::new();
    for entry in &config.plugins {
        for name in &entry.approve_operations {
            if !known.contains(name) {
                let allowed = known.iter().cloned().collect::<Vec<_>>().join(", ");
                let allowed = if allowed.is_empty() {
                    "none until the paying plugin's operation_bindings are set up".to_string()
                } else {
                    allowed
                };
                bail!(
                    "plugin '{}': approve_operations names unknown operation '{name}'; \
                     correct the name or remove the entry (allowed: {allowed})",
                    entry.name
                );
            }
            if !bound.contains(name) {
                idle.push((entry.name.clone(), name.clone()));
            }
        }
    }
    Ok(idle)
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
    fn a_name_warns_only_while_its_binding_is_off() {
        let on = check_approval_names(&config("wallet_pay", true)).unwrap();
        assert!(on.is_empty());
        let off = check_approval_names(&config("wallet_pay", false)).unwrap();
        assert_eq!(off, [("rules".to_string(), "wallet_pay".to_string())]);
    }

    #[test]
    fn an_unknown_name_refuses_startup() {
        let bad = config("wallet_pya", true);
        let mode = crate::plugin::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        };
        let started = crate::plugin::resolve_plugins(&bad, mode).unwrap_err();
        assert!(started.to_string().contains("'wallet_pya'"), "{started:#}");
    }
}
