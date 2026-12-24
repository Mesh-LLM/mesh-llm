//! Whether each `approve_operations` name is one a payment can be made under.
//! A misspelled name would leave its owner believing payments are checked.

use super::{MeshConfig, PluginManager, PluginSummary};
use anyhow::{Context, Result, bail};
use mesh_llm_plugin_manager::{InstalledPluginMetadata, PluginStore, default_store_root};
use std::collections::BTreeSet;

/// Refuses a name that no configured binding and no installed manifest lists,
/// and one that cannot be looked up. For a config applied to a running node,
/// which may hold bindings from installs that can no longer be read.
pub(crate) fn check_approval_names(config: &MeshConfig) -> Result<()> {
    check(config, false)
}

/// The same at node start, where an unreadable store runs no installed plugin:
/// a config with no binding of its own then has nothing to check, and starts.
pub(crate) fn check_approval_names_at_start(config: &MeshConfig) -> Result<()> {
    check(config, true)
}

fn check(config: &MeshConfig, starting: bool) -> Result<()> {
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
    let installed = match installed_plugins() {
        Ok(installed) => installed,
        // Nothing can pay, so the name shows as checking nothing.
        Err(_) if starting && known.is_empty() => return Ok(()),
        Err(error) => {
            return Err(error.context(
                "cannot check an approve_operations name that no configured binding lists: \
                 the installed plugins can't be read; repair the install or correct the name",
            ));
        }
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
    /// The required approvals that no call could trigger now.
    async fn idle_approvals(&self) -> Vec<(String, String)> {
        let mut idle = self.inner.operation_approvals.required();
        if !idle.is_empty() {
            let sendable = self.sendable_operations().await;
            idle.retain(|(_, name)| !sendable.contains(name));
        }
        idle
    }

    /// Logs them. Runs after grants are applied.
    pub(super) async fn note_idle_approvals(&self) {
        for (_, name) in self.idle_approvals().await {
            let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Warning {
                message: idle_message(&name),
                context: Some("plugins".to_string()),
            });
        }
    }

    pub(super) async fn project_approval_status(&self, summaries: &mut [PluginSummary]) {
        let idle = self.idle_approvals().await;
        for summary in summaries {
            let names = idle
                .iter()
                .filter(|(approver, _)| *approver == summary.name);
            for warning in names.map(|(_, name)| idle_message(name)) {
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
        // An empty store, whatever the builder's environment names.
        let store = tempfile::tempdir().unwrap();
        if !mesh_llm_config::env_override_in_child_for_test(
            concat!(
                module_path!(),
                "::a_misspelled_name_is_refused_with_the_allowed_ones"
            ),
            "MESH_LLM_PLUGIN_DIR",
            store.path().to_str().unwrap(),
        ) {
            return;
        }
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
    fn an_unreadable_store_refuses_only_what_it_could_hide() {
        let store = tempfile::tempdir().unwrap();
        let broken = store.path().join("broken");
        std::fs::create_dir_all(&broken).unwrap();
        std::fs::write(broken.join("plugin-install.json"), "not json").unwrap();
        // In a child process: other tests must not see this store.
        if !mesh_llm_config::env_override_in_child_for_test(
            concat!(
                module_path!(),
                "::an_unreadable_store_refuses_only_what_it_could_hide"
            ),
            "MESH_LLM_PLUGIN_DIR",
            store.path().to_str().unwrap(),
        ) {
            return;
        }
        assert!(installed_plugins().is_err());
        check_approval_names(&config("wallet_pay", true)).unwrap();
        check_approval_names_at_start(&config("wallet_pay", true)).unwrap();
        // A configured payer can pay, so a misspelling must not pass.
        for refused in [
            check_approval_names(&config("wallet_pya", true)),
            check_approval_names_at_start(&config("wallet_pya", true)),
        ] {
            let error = format!("{:#}", refused.unwrap_err());
            assert!(error.contains("installed plugins can't be read"), "{error}");
        }
        // With no configured binding only a running node may still hold one.
        let mut unbound = config("wallet_pay", true);
        unbound.plugins.retain(|entry| entry.name == "rules");
        check_approval_names_at_start(&unbound).unwrap();
        check_approval_names(&unbound).unwrap_err();
    }
}
