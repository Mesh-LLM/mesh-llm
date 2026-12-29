use super::installed::{
    ConfiguredExternalPlugin, append_installed_plugins,
    configured_disabled_installed_plugin_summary, configured_external_plugin_spec,
};
use super::schema_validation::{
    strict_plugin_schema_availability, strict_plugin_schema_availability_for_config,
};
use super::uninstalled_entries::without_uninstalled_plugin_settings;
use super::{BLOBSTORE_PLUGIN_ID, PluginStartupOptions, PluginSummary};
use crate::{
    MeshRequirementRejectReason, MeshRequirements, NodeVersionBounds, ProtocolGenerationBounds,
    ReleaseAttestationRequirement,
};
use anyhow::{Context, Result, bail};
#[cfg(test)]
pub use mesh_llm_config::{
    BoolOrAuto, HardwareConfig, IntegerOrString, ModelFitConfig, ReasoningBudget,
    RequestDefaultsConfig, ThroughputConfig,
};
pub use mesh_llm_config::{
    ConfigDiagnostic, ConfigEditor, ConfigStore, GpuAssignment, GpuConfig, LocalServingNodeConfig,
    MeshConfig, MeshRequirementsConfig, ModelConfigDefaults, ModelConfigEditor, ModelConfigEntry,
    ModelDefaultsEditor, ModelRuntimeKind, OwnerControlConfig, PluginConfigEditor,
    PluginConfigEntry, PluginStartupConfig, PluginWebUiPreference, SkippyConfig, SpeculativeConfig,
    TelemetryConfig, TelemetryMetricsConfig, apply_env_overrides, config_path, config_to_toml,
    parse_config_toml as base_parse_config_toml, validate_config_with_plugin_schemas,
};
use mesh_llm_plugin::MeshVisibility;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct ConfigFileValidation {
    pub path: PathBuf,
    pub diagnostics: Vec<ConfigDiagnostic>,
}

pub fn load_config(override_path: Option<&Path>) -> Result<MeshConfig> {
    load_config_with_source(&config_path(override_path)?).map(|(config, _)| config)
}

pub(crate) fn read_config_file(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(raw) => Ok(Some(raw)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => {
            Err(error).with_context(|| format!("Failed to read config {}", path.display()))
        }
    }
}

pub(crate) fn load_config_with_source(path: &Path) -> Result<(MeshConfig, Option<String>)> {
    let source = read_config_file(path)?;
    let mut config = if let Some(raw) = source.as_deref() {
        parse_config_toml(raw).with_context(|| format!("Invalid config {}", path.display()))?
    } else {
        MeshConfig::default()
    };
    apply_env_overrides(&mut config)?;
    config.source_directory = Some(
        std::path::absolute(path)?
            .parent()
            .unwrap_or(Path::new("."))
            .to_path_buf(),
    );

    Ok((config, source))
}

pub fn parse_config_toml(raw: &str) -> Result<MeshConfig> {
    let config = base_parse_config_toml(raw)?;
    validate_config_with_plugin_command_manifests(&config, Some(raw))?;
    Ok(config)
}

pub fn validate_config_file(override_path: Option<&Path>) -> Result<ConfigFileValidation> {
    let path = config_path(override_path)?;
    if !path.exists() {
        bail!(
            "Failed to read config file {}: file does not exist",
            path.display()
        );
    }
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("Failed to read config {}", path.display()))?;
    let mut config = mesh_llm_config::parse_config_toml_structural(&raw)
        .with_context(|| format!("Invalid config {}", path.display()))?;
    apply_env_overrides(&mut config)?;
    let diagnostics =
        validate_config_diagnostics_with_plugin_command_manifests(&config, Some(&raw));
    Ok(ConfigFileValidation { path, diagnostics })
}

#[cfg(test)]
fn validate_config(config: &MeshConfig) -> Result<()> {
    validate_config_with_plugin_command_manifests(config, None)
}

/// The check behind a node start and every read of the config. It accepts the
/// settings of a plugin that is not installed, unlike the diagnostics below,
/// which `config validate` and every save from the console go through.
pub(crate) fn validate_config_with_plugin_command_manifests(
    config: &MeshConfig,
    raw_toml: Option<&str>,
) -> Result<()> {
    let checked = without_uninstalled_plugin_settings(config);
    validate_config_with_plugin_schemas(&checked, raw_toml, |plugin_name| {
        strict_plugin_schema_availability_for_config(&checked, plugin_name)
    })?;
    validate_model_providers(config)
}

fn validate_model_providers(config: &MeshConfig) -> Result<()> {
    if config.models.iter().any(|model| model.provider.is_some()) {
        resolve_plugins(
            config,
            PluginHostMode {
                mesh_visibility: MeshVisibility::Private,
            },
        )?;
    }
    Ok(())
}

pub(crate) fn validate_config_diagnostics_with_installed_plugin_schemas(
    config: &MeshConfig,
    raw_toml: Option<&str>,
) -> Vec<mesh_llm_config::ConfigDiagnostic> {
    let mut diagnostics = mesh_llm_config::validate_config_diagnostics_with_plugin_schemas(
        config,
        raw_toml,
        strict_plugin_schema_availability,
    );
    if let Err(error) = validate_model_providers(config) {
        diagnostics.push(mesh_llm_config::ConfigDiagnostic::error(
            mesh_llm_config::ConfigDiagnosticCode::InvalidValue,
            mesh_llm_config::ConfigDiagnosticSource::Validation,
            error.to_string(),
        ));
    }
    diagnostics
}

pub(crate) fn validate_config_diagnostics_with_plugin_command_manifests(
    config: &MeshConfig,
    raw_toml: Option<&str>,
) -> Vec<mesh_llm_config::ConfigDiagnostic> {
    let mut diagnostics = mesh_llm_config::validate_config_diagnostics_with_plugin_schemas(
        config,
        raw_toml,
        |plugin_name| strict_plugin_schema_availability_for_config(config, plugin_name),
    );
    if let Err(error) = validate_model_providers(config) {
        diagnostics.push(mesh_llm_config::ConfigDiagnostic::error(
            mesh_llm_config::ConfigDiagnosticCode::InvalidValue,
            mesh_llm_config::ConfigDiagnosticSource::Validation,
            error.to_string(),
        ));
    }
    diagnostics
}

pub(crate) fn mesh_requirements_config_to_runtime(
    config: &MeshRequirementsConfig,
) -> MeshRequirements {
    MeshRequirements {
        require_signed_gossip: config.require_signed_gossip,
        node_version: NodeVersionBounds {
            min: config.min_node_version.clone(),
            max: config.max_node_version.clone(),
        },
        protocol_generation: ProtocolGenerationBounds {
            min: config.min_protocol_version,
            max: config.max_protocol_version,
        },
        release_attestation: ReleaseAttestationRequirement {
            required: config.require_release_attestation,
            allowed_signer_keys: config.release_signer_keys.clone(),
        },
    }
}

pub(crate) fn mesh_requirements_config_from_runtime(
    requirements: &MeshRequirements,
) -> MeshRequirementsConfig {
    MeshRequirementsConfig {
        require_signed_gossip: requirements.require_signed_gossip,
        min_node_version: requirements.node_version.min.clone(),
        max_node_version: requirements.node_version.max.clone(),
        min_protocol_version: requirements.protocol_generation.min,
        max_protocol_version: requirements.protocol_generation.max,
        require_release_attestation: requirements.release_attestation.required,
        release_signer_keys: requirements.release_attestation.allowed_signer_keys.clone(),
    }
}

pub(crate) fn mesh_requirements_validation_error(reason: MeshRequirementRejectReason) -> String {
    match reason {
        MeshRequirementRejectReason::NodeVersionMalformed => {
            "mesh_requirements node version bounds must be valid semver strings (an optional leading 'v' is allowed)".into()
        }
        MeshRequirementRejectReason::NodeVersionBoundsInvalid => {
            "mesh_requirements.min_node_version must be less than or equal to mesh_requirements.max_node_version".into()
        }
        MeshRequirementRejectReason::ProtocolGenerationBoundsInvalid => {
            "mesh_requirements.min_protocol_version must be less than or equal to mesh_requirements.max_protocol_version".into()
        }
        MeshRequirementRejectReason::ReleaseSignerUntrusted => {
            "mesh_requirements.release_signer_keys entries must not be empty".into()
        }
        MeshRequirementRejectReason::ReleaseSignerListEmpty => {
            "mesh_requirements.require_release_attestation is true but mesh_requirements.release_signer_keys is empty; certified-build admission is not remote runtime attestation, so trust must be anchored in at least one release signer key".into()
        }
        MeshRequirementRejectReason::ReleaseSignerKeyMalformed => {
            "mesh_requirements.release_signer_keys entries must be of the form 'ed25519:<64-character-hex-public-key>'".into()
        }
        other => format!("mesh_requirements are invalid: {other:?}"),
    }
}

#[cfg(test)]
pub(crate) fn assert_mesh_requirements_config_accepts_unset_min_only_max_only_and_full_ranges() {
    let config: MeshConfig = toml::from_str(
        r#"
version = 1

[mesh_requirements]
min_node_version = "0.65.0"
min_protocol_version = 1
require_release_attestation = true
release_signer_keys = [
    "ed25519:d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
    "ed25519:3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
]
"#,
    )
    .expect("config should parse");
    validate_config(&config).expect("min-only config should validate");
    assert_eq!(
        config.mesh_requirements.min_node_version.as_deref(),
        Some("0.65.0")
    );
    assert_eq!(config.mesh_requirements.max_node_version, None);
    assert_eq!(config.mesh_requirements.min_protocol_version, Some(1));
    assert_eq!(config.mesh_requirements.max_protocol_version, None);
    assert!(config.mesh_requirements.require_release_attestation);
    assert_eq!(
        config.mesh_requirements.release_signer_keys,
        vec![
            "ed25519:d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a".to_string(),
            "ed25519:3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c".to_string(),
        ]
    );

    let max_only: MeshConfig = toml::from_str(
        r#"
[mesh_requirements]
max_node_version = "0.65.9"
max_protocol_version = 3
"#,
    )
    .expect("config should parse");
    validate_config(&max_only).expect("max-only config should validate");
    assert_eq!(max_only.mesh_requirements.min_node_version, None);
    assert_eq!(
        max_only.mesh_requirements.max_node_version.as_deref(),
        Some("0.65.9")
    );
    assert_eq!(max_only.mesh_requirements.min_protocol_version, None);
    assert_eq!(max_only.mesh_requirements.max_protocol_version, Some(3));

    let full_range: MeshConfig = toml::from_str(
        r#"
[mesh_requirements]
min_node_version = "0.65.0"
max_node_version = "0.65.9"
min_protocol_version = 1
max_protocol_version = 3
"#,
    )
    .expect("config should parse");
    validate_config(&full_range).expect("full-range config should validate");
    assert_eq!(
        full_range.mesh_requirements.min_node_version.as_deref(),
        Some("0.65.0")
    );
    assert_eq!(
        full_range.mesh_requirements.max_node_version.as_deref(),
        Some("0.65.9")
    );
    assert_eq!(full_range.mesh_requirements.min_protocol_version, Some(1));
    assert_eq!(full_range.mesh_requirements.max_protocol_version, Some(3));

    let unset = MeshConfig::default();
    validate_config(&unset).expect("omitted mesh_requirements should validate");
    assert_eq!(unset.mesh_requirements, MeshRequirementsConfig::default());
}

#[cfg(test)]
pub(crate) fn assert_mesh_requirements_config_rejects_required_attestation_without_signer_keys() {
    let config: MeshConfig = toml::from_str(
        r#"
[mesh_requirements]
require_release_attestation = true
"#,
    )
    .expect("config should parse");
    let err = validate_config(&config)
        .expect_err("require_release_attestation=true with no signer keys must be rejected");
    let message = format!("{err:#}");
    assert!(
        message.contains("certified-build admission is not remote runtime attestation"),
        "operator error must reference the certified-build / runtime-attestation distinction; got: {message}"
    );
}

#[cfg(test)]
pub(crate) fn assert_mesh_requirements_config_rejects_non_ed25519_signer_key() {
    let config: MeshConfig = toml::from_str(
        r#"
[mesh_requirements]
require_release_attestation = true
release_signer_keys = ["not-an-ed25519-key"]
"#,
    )
    .expect("config should parse");
    let err = validate_config(&config)
        .expect_err("non-ed25519 release_signer_keys entry must be rejected at policy creation");
    let message = format!("{err:#}");
    assert!(
        message.contains("ed25519:<64-character-hex-public-key>"),
        "operator error must spell out the required ed25519:<hex> shape; got: {message}"
    );
}

#[derive(Clone, Debug)]
pub struct ResolvedPlugins {
    pub externals: Vec<ExternalPluginSpec>,
    pub inactive: Vec<PluginSummary>,
}

impl ResolvedPlugins {
    /// Tell each plugin process where this node's console is, so a plugin that
    /// reads the node's own `/api/*` (such as `plugin_keys.v1`) does not poll a
    /// default address that may belong to another node on the machine.
    ///
    /// The value is the loopback URL of the configured console port, also with
    /// `--listen-all`. A port of 0 has no address until the listener binds,
    /// after plugins start, so nothing is added. The value replaces one the
    /// node process inherited from its own environment.
    pub fn provide_console_url(&mut self, console_port: u16) {
        if console_port == 0 {
            return;
        }
        let url = format!("http://127.0.0.1:{console_port}");
        for spec in &mut self.externals {
            spec.env.insert(CONSOLE_URL_ENV.to_string(), url.clone());
        }
    }
}

/// Environment variable naming this node's console base URL for a plugin.
pub const CONSOLE_URL_ENV: &str = "MESH_LLM_CONSOLE_URL";

#[derive(Clone, Debug)]
pub struct ExternalPluginSpec {
    pub operation_bindings: Vec<mesh_llm_config::PluginOperationBinding>,
    pub openai_exchange_grant: Option<Box<mesh_llm_config::OpenAiExchangeGrant>>,
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    #[cfg(test)]
    pub test_url: Option<String>,
    /// Extra environment passed only to the plugin process.
    pub env: BTreeMap<String, String>,
    /// The operator's `[plugin.settings]` for this plugin, validated against
    /// the plugin's `config_schema` at startup.
    pub settings: BTreeMap<String, serde_json::Value>,
    pub startup: PluginStartupOptions,
    pub web_ui_enabled: Option<bool>,
    pub web_ui_primary_tab: Option<bool>,
    /// Inference endpoint models the operator allows this plugin to expose;
    /// `None` exposes every model the endpoint lists.
    pub endpoint_models: Option<Vec<String>>,
    pub installed_metadata: Option<mesh_llm_plugin_manager::InstalledPluginMetadata>,
}

impl ExternalPluginSpec {
    /// Whether this entry launches a plugin process this host did not build in.
    ///
    /// `blobstore` is appended to the resolved list whenever it is enabled, and
    /// this executable runs it itself. It cannot serve models in place of the
    /// native runtime, so the startup fallback must not mistake it for an
    /// external provider.
    pub fn serves_models_itself(&self) -> bool {
        self.name != BLOBSTORE_PLUGIN_ID && !self.command.trim().is_empty()
    }

    /// The exchange access this plugin starts with. The operator's empty grant
    /// is kept in the spec, because it differs from no grant at startup.
    pub fn exchange_grant(&self) -> Option<&mesh_llm_config::OpenAiExchangeGrant> {
        self.openai_exchange_grant
            .as_deref()
            .filter(|grant| !grant.is_empty())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PluginHostMode {
    pub mesh_visibility: MeshVisibility,
}

pub fn resolve_plugins(config: &MeshConfig, _host_mode: PluginHostMode) -> Result<ResolvedPlugins> {
    warn_once_about_retired_payment_config(config);
    let mut externals = Vec::new();
    let mut inactive = Vec::new();
    let mut names = BTreeMap::<String, ()>::new();
    let mut blobstore_enabled = true;
    for entry in &config.plugins {
        if names.insert(entry.name.clone(), ()).is_some() {
            bail!("Duplicate plugin entry '{}'", entry.name);
        }
        let enabled = entry.enabled.unwrap_or(true);
        if entry.name == BLOBSTORE_PLUGIN_ID {
            ensure_builtin_entry_only_toggles_enabled(entry)?;
            blobstore_enabled = enabled;
            continue;
        }
        if !enabled {
            if let Some(summary) = configured_disabled_installed_plugin_summary(entry) {
                inactive.push(summary);
            }
            continue;
        }
        match configured_external_plugin_spec(entry)? {
            ConfiguredExternalPlugin::Active(spec) => externals.push(spec),
            ConfiguredExternalPlugin::Inactive(summary) => inactive.push(summary),
        }
    }

    append_installed_plugins(&mut externals, &mut inactive, &mut names);

    if blobstore_enabled {
        externals.push(builtin_plugin_spec(BLOBSTORE_PLUGIN_ID, &[])?);
    }
    for spec in &mut externals {
        let models = config
            .models
            .iter()
            .filter_map(|entry| entry.managed_model_config())
            .map(|mut model| {
                if let Some(directory) = &model.source.local_dir
                    && directory.is_relative()
                {
                    let origin = config.source_directory.clone().map(Ok).unwrap_or_else(|| {
                        config_path(None).and_then(|path| {
                            Ok(std::path::absolute(path)?
                                .parent()
                                .unwrap_or(Path::new("."))
                                .to_path_buf())
                        })
                    });
                    model.source.local_dir = Some(origin?.join(directory));
                }
                Ok(model)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .filter(|entry| entry.provider == spec.name)
            .collect::<Vec<_>>();
        spec.env.insert(
            mesh_llm_plugin::models::CONFIG_ENV.into(),
            serde_json::to_string(&models)?,
        );
    }
    if let Some(diagnostic) =
        mesh_llm_config::managed_models::provider_diagnostics(config, |name| {
            externals
                .iter()
                .any(|spec| spec.name == name && spec.serves_models_itself())
        })
        .first()
    {
        bail!("{}", diagnostic.message);
    }
    Ok(ResolvedPlugins {
        externals,
        inactive,
    })
}

/// Built-in plugins are served by this executable; the only thing an operator
/// may change about them is whether they run.
fn ensure_builtin_entry_only_toggles_enabled(entry: &PluginConfigEntry) -> Result<()> {
    if entry.command.is_some()
        || !entry.args.is_empty()
        || !entry.settings.is_empty()
        || entry.models.is_some()
        || !entry.startup.is_default()
    {
        bail!(
            "Plugin '{}' is served by mesh-llm itself; only `enabled` may be set",
            entry.name
        );
    }
    Ok(())
}

/// Spec for a builtin served as a task in this process: no command, so the
/// plugin manager starts it from the runner supplied for its name.
pub fn in_process_builtin_spec(name: &str) -> ExternalPluginSpec {
    ExternalPluginSpec {
        operation_bindings: Vec::new(),
        openai_exchange_grant: None,
        name: name.to_string(),
        command: String::new(),
        args: Vec::new(),
        #[cfg(test)]
        test_url: None,
        env: BTreeMap::new(),
        settings: Default::default(),
        startup: PluginStartupOptions {
            optional: true,
            ..PluginStartupOptions::default()
        },
        web_ui_enabled: None,
        web_ui_primary_tab: None,
        endpoint_models: None,
        installed_metadata: None,
    }
}

/// Launch spec for a plugin served by this executable: the host re-executes
/// itself with `--plugin <name>`, passing each of `plugin_args` as a
/// `--plugin-arg=<arg>`. Built-ins are optional so a failure to start one
/// degrades that capability instead of blocking node startup.
pub fn builtin_plugin_spec(name: &str, plugin_args: &[String]) -> Result<ExternalPluginSpec> {
    let command = std::env::current_exe()
        .context("Cannot determine mesh-llm executable path")?
        .display()
        .to_string();
    let mut args: Vec<String> = vec![
        "--log-format".into(),
        "json".into(),
        "--plugin".into(),
        name.into(),
    ];
    // `=` keeps an argument that starts with `-` bound to its flag.
    args.extend(plugin_args.iter().map(|arg| format!("--plugin-arg={arg}")));
    Ok(ExternalPluginSpec {
        operation_bindings: Vec::new(),
        openai_exchange_grant: None,
        name: name.to_string(),
        command,
        args,
        #[cfg(test)]
        test_url: None,
        env: BTreeMap::new(),
        settings: Default::default(),
        startup: PluginStartupOptions {
            optional: true,
            ..PluginStartupOptions::default()
        },
        web_ui_enabled: None,
        web_ui_primary_tab: None,
        endpoint_models: None,
        installed_metadata: None,
    })
}

pub fn bundled_cli_plugin_spec(_name: &str) -> Result<Option<ExternalPluginSpec>> {
    Ok(None)
}

#[cfg(test)]
mod tests;

/// The built-in payment plugin of older versions. There is no such plugin to
/// install.
pub(super) const RETIRED_PAYMENT_PLUGIN: &str = "wallet-lexe";

/// Paid inference left the node: a `[payments]` table or a `[[plugin]]`
/// entry for the retired built-in `wallet-lexe` is parsed as unknown config
/// (`extra`) or an ordinary missing plugin and does nothing. Say so once at
/// start, as an output event (the default log filter drops host-runtime
/// warnings), so the operator moves the settings to the payments plugin
/// instead of discovering a silently unpaid node.
fn warn_once_about_retired_payment_config(config: &MeshConfig) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let mut retired = Vec::new();
    if config.extra.contains_key("payments") {
        retired.push("the [payments] table".to_string());
    }
    if config
        .plugins
        .iter()
        .any(|entry| entry.name == RETIRED_PAYMENT_PLUGIN)
    {
        retired.push(format!(
            "the [[plugin]] entry name = \"{RETIRED_PAYMENT_PLUGIN}\""
        ));
    }
    if retired.is_empty() {
        return;
    }
    WARNED.call_once(|| {
        let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Warning {
            message: format!(
                "config.toml still has {}: paid inference is no longer part of mesh-llm and these settings do nothing. Install a payments plugin and configure it there, then remove them.",
                retired.join(" and ")
            ),
            context: None,
        });
    });
}
