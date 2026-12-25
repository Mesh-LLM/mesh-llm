use super::config::{ExternalPluginSpec, PluginConfigEntry};
use super::startup::PluginStartupOptions;
use super::support::describe_error;
use super::{PluginSummary, PluginWebUiState, derive_plugin_web_ui_state};
use anyhow::{Context, Result, bail};
use mesh_llm_plugin_manager::{InstalledPluginMetadata, PluginStore, default_store_root};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Status of a configured entry whose plugin could not be found at start.
pub(super) const MISSING_PLUGIN_STATUS: &str = "missing";
/// What such an entry's `error` puts before the reason.
pub(super) const NOT_LOADED_PREFIX: &str = "optional plugin not loaded: ";

// The active spec carries every grant; the inactive summary is a few strings.
#[allow(clippy::large_enum_variant)]
pub(crate) enum ConfiguredExternalPlugin {
    Active(ExternalPluginSpec),
    Inactive(PluginSummary),
}

pub(crate) fn configured_disabled_installed_plugin_summary(
    entry: &PluginConfigEntry,
) -> Option<PluginSummary> {
    let metadata = installed_plugin_metadata_for_name(&entry.name)
        .ok()
        .flatten()?;
    metadata
        .manifest
        .as_ref()
        .and_then(|manifest| manifest.web_ui.as_ref())?;
    Some(disabled_entry_summary(entry, &metadata))
}

fn disabled_entry_summary(
    entry: &PluginConfigEntry,
    metadata: &InstalledPluginMetadata,
) -> PluginSummary {
    PluginSummary {
        name: entry.name.clone(),
        kind: "installed".to_string(),
        enabled: false,
        status: "disabled".to_string(),
        pid: None,
        version: Some(metadata.installed_version.clone()),
        capabilities: Vec::new(),
        command: Some(installed_plugin_command(metadata).display().to_string()),
        args: entry.args.clone(),
        tools: Vec::new(),
        manifest: None,
        web_ui: derive_plugin_web_ui_state(super::PluginWebUiStateInput {
            plugin_name: &entry.name,
            live_manifest: None,
            installed_metadata: Some(metadata),
            web_ui_enabled: entry.web_ui_enabled,
            web_ui_primary_tab: entry.web_ui_primary_tab_preference(),
            runtime_available: false,
            runtime_unavailable_reason: Some("plugin process is disabled"),
        }),
        startup: None,
        error: None,
    }
}

pub(crate) fn configured_external_plugin_spec(
    entry: &PluginConfigEntry,
) -> Result<ConfiguredExternalPlugin> {
    let command = entry
        .command
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let mut startup = PluginStartupOptions::from_config(&entry.startup);
    // Package assets and identity still belong to an explicitly selected
    // installed executable, but never to an unrelated same-name command.
    let installed_metadata = installed_plugin_metadata_for_name(&entry.name)
        .ok()
        .flatten()
        .filter(|metadata| {
            command
                .as_deref()
                .is_none_or(|command| Path::new(command) == metadata.executable_path())
        });
    // A bare entry (no `command` of its own) runs the store's copy, which the
    // operator did not choose by path; it starts optional so a broken or
    // deleted plugin install never stops the node, unless the entry grants
    // access to requests and nothing is installed. The store's enabled flag
    // (`mesh-llm plugins disable`) decides whether it starts at all.
    let grants_access = entry
        .openai_exchange_grant
        .as_ref()
        .is_some_and(|grant| !grant.is_empty());
    if command.is_none() && (installed_metadata.is_some() || !grants_access) {
        startup.optional = true;
    }

    // An entry without its own command runs the store's copy, so the store's
    // enabled flag (`mesh-llm plugins disable`) decides whether it starts.
    if command.is_none()
        && let Some(metadata) = installed_metadata
            .as_ref()
            .filter(|metadata| !metadata.enabled)
    {
        return Ok(ConfiguredExternalPlugin::Inactive(disabled_entry_summary(
            entry, metadata,
        )));
    }

    if let Some(metadata) = installed_metadata.as_ref()
        && let Some(reason) = incompatible_with_host(metadata)
    {
        return Ok(ConfiguredExternalPlugin::Inactive(
            incompatible_installed_plugin_summary(metadata, &reason),
        ));
    }

    let command = match command {
        Some(command) => command,
        None => match installed_plugin_command_for_name(&entry.name) {
            Ok(command) => command,
            Err(error) if startup.optional => {
                return Ok(ConfiguredExternalPlugin::Inactive(
                    optional_configured_plugin_summary(entry, &startup, error),
                ));
            }
            Err(error) => return Err(error),
        },
    };

    let operation_bindings = if entry.operation_bindings.is_empty() {
        installed_metadata
            .as_ref()
            .map(installed_operation_bindings)
            .unwrap_or_default()
    } else {
        entry.operation_bindings.clone()
    };
    let openai_exchange_grant = entry.openai_exchange_grant.clone().or_else(|| {
        installed_metadata
            .as_ref()
            .and_then(installed_exchange_grant)
    });
    Ok(ConfiguredExternalPlugin::Active(ExternalPluginSpec {
        operation_bindings,
        openai_exchange_grant: openai_exchange_grant.map(Box::new),
        name: entry.name.clone(),
        command,
        args: entry.args.clone(),
        #[cfg(test)]
        test_url: None,
        env: BTreeMap::new(),
        settings: plugin_settings(&entry.settings),
        startup,
        web_ui_enabled: entry.web_ui_enabled,
        web_ui_primary_tab: entry.web_ui_primary_tab,
        endpoint_models: entry.models.clone(),
        installed_metadata,
    }))
}

/// The operator's `[plugin.settings]` in the JSON the plugin is handed at
/// startup. A value TOML can hold and JSON cannot is reported, not dropped.
fn plugin_settings(
    settings: &BTreeMap<String, toml::Value>,
) -> BTreeMap<String, serde_json::Value> {
    settings
        .iter()
        .filter_map(|(key, value)| match serde_json::to_value(value) {
            Ok(value) => Some((key.clone(), value)),
            Err(err) => {
                tracing::warn!(
                    plugin = %key,
                    error = %err,
                    "Plugin setting cannot be represented as JSON; the plugin will not see it"
                );
                None
            }
        })
        .collect()
}

pub(crate) fn append_installed_plugins(
    externals: &mut Vec<ExternalPluginSpec>,
    inactive: &mut Vec<PluginSummary>,
    names: &mut BTreeMap<String, ()>,
) {
    #[cfg(test)]
    if std::env::var_os("MESH_LLM_PLUGIN_DIR").is_none() {
        return;
    }

    let Ok(root) = default_store_root() else {
        return;
    };
    let store = PluginStore::new(root);
    // Rewrite surviving legacy default-managed records to normal managed ones
    // so their recorded surface grants carry forward. A failed migration is
    // reported and leaves the records as they are; startup installs nothing.
    if let Err(error) = store.migrate_legacy_defaults() {
        let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Warning {
            message: format!("Legacy default plugin records were not migrated: {error:#}"),
            context: Some("plugins".to_string()),
        });
    }
    let installed = match store.list() {
        Ok(installed) => installed,
        Err(error) => {
            inactive.push(installed_store_error_summary(error));
            return;
        }
    };
    for metadata in installed {
        if names.contains_key(&metadata.name) {
            continue;
        }
        names.insert(metadata.name.clone(), ());
        if !metadata.enabled {
            inactive.push(disabled_installed_plugin_summary(&metadata));
            continue;
        }
        if let Some(reason) = incompatible_with_host(&metadata) {
            inactive.push(incompatible_installed_plugin_summary(&metadata, &reason));
            continue;
        }
        let command = installed_plugin_command(&metadata);
        if !command.exists() {
            inactive.push(missing_installed_plugin_summary(&metadata, &command));
            continue;
        }
        externals.push(installed_plugin_spec(&metadata));
    }
}

fn installed_plugin_command_for_name(name: &str) -> Result<String> {
    let root = default_store_root().context("Cannot determine plugin install root")?;
    let store = PluginStore::new(root);
    let metadata = store
        .load_optional(name)?
        .with_context(|| {
            format!(
                "Plugin '{name}' is not installed. Run `mesh-llm plugins install {name}` (a name resolves from the plugin catalog; `mesh-llm plugins install OWNER/REPO` installs from a GitHub repository) or set `command` to the plugin binary."
            )
        })?;
    let command = installed_plugin_command(&metadata);
    if !command.exists() {
        bail!(
            "Plugin '{}' is installed but its executable is missing: {}",
            name,
            command.display()
        );
    }
    Ok(command.display().to_string())
}

pub(super) fn installed_plugin_metadata_for_name(
    name: &str,
) -> Result<Option<InstalledPluginMetadata>> {
    let root = default_store_root().context("Cannot determine plugin install root")?;
    let mut metadata = PluginStore::new(root).load_optional(name)?;
    // Configured specs resolve before persistent migration, which can also fail.
    if let Some(metadata) = metadata.as_mut()
        && metadata.default_managed
        && metadata.allowed_surfaces.is_none()
    {
        metadata.allowed_surfaces = Some(mesh_llm_plugin_manager::migrated_allows_keys(
            &metadata.name,
        ));
    }
    Ok(metadata)
}

/// Grants an installed package carries. `plugins install` printed what the
/// package asks for and the operator accepted it by installing; a `[[plugin]]`
/// entry that sets the same field replaces (or removes) the grant.
pub(crate) fn installed_exchange_grant(
    metadata: &InstalledPluginMetadata,
) -> Option<mesh_llm_config::OpenAiExchangeGrant> {
    let hook = metadata.manifest.as_ref()?.openai_exchange_hook.as_ref()?;
    let grant = mesh_llm_config::OpenAiExchangeGrant {
        endpoints: hook.endpoints.clone(),
        phases: hook.phases.clone(),
        request_body: hook.request_body,
        effective_request_body: hook.effective_request_body,
        response_body: hook.response_body,
        headers: hook.headers.clone(),
        admission: hook.admission,
        metadata: hook.metadata,
        read_identity_bundle: hook.read_identity_bundle,
        delegate_signing_key: hook.delegate_signing_key,
        signing_scopes: hook.signing_scopes.clone(),
        deadline_ms: hook.deadline_ms,
        max_body_bytes: hook.max_body_bytes,
        max_queue_bytes: hook.max_queue_bytes,
        max_in_flight: hook.max_in_flight,
        max_delegation_ttl_secs: hook.max_delegation_ttl_secs,
        ..mesh_llm_config::OpenAiExchangeGrant::default()
    };
    // Only the operator can opt out with an empty grant, never the package.
    (!grant.is_empty()).then_some(grant)
}

/// Capability bindings an installed package asks for, as grants the binding
/// registry resolves to the single running provider of each capability.
pub(crate) fn installed_operation_bindings(
    metadata: &InstalledPluginMetadata,
) -> Vec<mesh_llm_config::PluginOperationBinding> {
    metadata
        .manifest
        .as_ref()
        .map(|manifest| {
            manifest
                .operation_bindings
                .iter()
                .map(|request| mesh_llm_config::PluginOperationBinding {
                    name: request.name.clone(),
                    provider: String::new(),
                    capability: Some(request.capability.clone()),
                    setup_directory: request.setup_directory,
                    profile: "default".into(),
                    setup_operation: request.setup_operation.clone(),
                    setup_input_json: "{}".into(),
                    operations: request.operations.clone(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Whether the installed package asks for peer-block permission.
pub(crate) fn installed_peer_blocks(metadata: &InstalledPluginMetadata) -> bool {
    metadata
        .manifest
        .as_ref()
        .is_some_and(|manifest| manifest.peer_blocks)
}

fn installed_plugin_spec(metadata: &InstalledPluginMetadata) -> ExternalPluginSpec {
    ExternalPluginSpec {
        operation_bindings: installed_operation_bindings(metadata),
        openai_exchange_grant: installed_exchange_grant(metadata).map(Box::new),
        name: metadata.name.clone(),
        command: installed_plugin_command(metadata).display().to_string(),
        args: Vec::new(),
        #[cfg(test)]
        test_url: None,
        env: BTreeMap::new(),
        settings: Default::default(),
        // An installed plugin a config entry does not name starts optional:
        // the node must start with or without it.
        startup: PluginStartupOptions {
            optional: true,
            ..PluginStartupOptions::default()
        },
        web_ui_enabled: None,
        web_ui_primary_tab: None,
        endpoint_models: None,
        installed_metadata: Some(metadata.clone()),
    }
}

fn optional_configured_plugin_summary(
    entry: &PluginConfigEntry,
    startup: &PluginStartupOptions,
    error: anyhow::Error,
) -> PluginSummary {
    PluginSummary {
        name: entry.name.clone(),
        kind: "external".to_string(),
        enabled: true,
        status: MISSING_PLUGIN_STATUS.to_string(),
        pid: None,
        version: None,
        capabilities: Vec::new(),
        command: entry.command.clone(),
        args: entry.args.clone(),
        tools: Vec::new(),
        manifest: None,
        web_ui: derive_plugin_web_ui_state(super::PluginWebUiStateInput {
            plugin_name: &entry.name,
            live_manifest: None,
            installed_metadata: None,
            web_ui_enabled: entry.web_ui_enabled,
            web_ui_primary_tab: entry.web_ui_primary_tab_preference(),
            runtime_available: false,
            runtime_unavailable_reason: Some("optional plugin is not loaded"),
        }),
        startup: Some(startup.summary()),
        error: Some(format!("{NOT_LOADED_PREFIX}{}", describe_error(&error))),
    }
}

fn installed_plugin_command(metadata: &InstalledPluginMetadata) -> PathBuf {
    metadata.executable_path()
}

fn disabled_installed_plugin_summary(metadata: &InstalledPluginMetadata) -> PluginSummary {
    installed_plugin_summary(metadata, "disabled", metadata.last_error.clone())
}

fn missing_installed_plugin_summary(
    metadata: &InstalledPluginMetadata,
    command: &Path,
) -> PluginSummary {
    installed_plugin_summary(
        metadata,
        "error",
        Some(format!(
            "installed plugin executable is missing: {}",
            command.display()
        )),
    )
}

/// Why this installed release cannot run on this host, when that is known:
/// either its recorded host compatibility excludes this host version, or the
/// plugin protocol it last spoke is not the one this host speaks. Unknown
/// metadata never blocks an install: a legacy record keeps starting.
fn incompatible_with_host(metadata: &InstalledPluginMetadata) -> Option<String> {
    if let mesh_llm_plugin_manager::compatibility::Verdict::Incompatible(reason) =
        mesh_llm_plugin_manager::compatibility::evaluate(
            metadata.host_compatibility.as_ref(),
            mesh_llm_build_info::RELEASE_VERSION,
        )
    {
        return Some(reason);
    }
    if metadata
        .last_protocol_version
        .is_some_and(|version| version != mesh_llm_plugin::PROTOCOL_VERSION)
    {
        return Some(format!(
            "speaks plugin protocol {}, this host speaks {}",
            metadata.last_protocol_version.unwrap_or_default(),
            mesh_llm_plugin::PROTOCOL_VERSION
        ));
    }
    None
}

fn incompatible_installed_plugin_summary(
    metadata: &InstalledPluginMetadata,
    reason: &str,
) -> PluginSummary {
    installed_plugin_summary(
        metadata,
        "error",
        Some(format!(
            "incompatible with MeshLLM {}: {}; run mesh-llm plugins update {}",
            mesh_llm_build_info::RELEASE_VERSION,
            reason,
            metadata.name
        )),
    )
}

fn installed_store_error_summary(error: anyhow::Error) -> PluginSummary {
    PluginSummary {
        name: "installed-plugins".to_string(),
        kind: "installed".to_string(),
        enabled: false,
        status: "error".to_string(),
        pid: None,
        version: None,
        capabilities: Vec::new(),
        command: None,
        args: Vec::new(),
        tools: Vec::new(),
        manifest: None,
        web_ui: PluginWebUiState::default(),
        startup: None,
        error: Some(describe_error(&error)),
    }
}

fn installed_plugin_summary(
    metadata: &InstalledPluginMetadata,
    status: &str,
    error: Option<String>,
) -> PluginSummary {
    PluginSummary {
        name: metadata.name.clone(),
        kind: "installed".to_string(),
        enabled: metadata.enabled,
        status: status.to_string(),
        pid: None,
        version: Some(metadata.installed_version.clone()),
        capabilities: Vec::new(),
        command: Some(installed_plugin_command(metadata).display().to_string()),
        args: Vec::new(),
        tools: Vec::new(),
        manifest: None,
        web_ui: derive_plugin_web_ui_state(super::PluginWebUiStateInput {
            plugin_name: &metadata.name,
            live_manifest: None,
            installed_metadata: Some(metadata),
            web_ui_enabled: None,
            web_ui_primary_tab: false,
            runtime_available: false,
            runtime_unavailable_reason: Some("plugin process is not running"),
        }),
        startup: None,
        error,
    }
}

#[cfg(test)]
#[path = "installed_tests.rs"]
mod tests;
