use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::source_ref::is_valid_name;

mod control_behavior;
mod exchange_access;
pub use exchange_access::InstalledOpenAiExchangeAccess;

pub use control_behavior::{
    InstalledPluginConditionOperator, InstalledPluginConditionValue,
    InstalledPluginConditionalDisable, InstalledPluginConflictRule,
    InstalledPluginControlAvailability, InstalledPluginControlAvailabilitySource,
    InstalledPluginControlBehavior, InstalledPluginControlCondition,
    InstalledPluginDisabledWritePolicy, InstalledPluginNumericControl,
    InstalledPluginOptionsSource, InstalledPluginTextFormat,
};

const METADATA_FILE: &str = "plugin-install.json";
/// Marks a default plugin the operator turned off while it was not installed.
const DEFAULT_OFF_FILE: &str = "default-off";
pub const SUPPORTED_PLUGIN_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstalledPluginManifestMetadata {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub openai_exchange_hook: Option<InstalledOpenAiExchangeAccess>,
    /// Provider connections the package asks for, by capability. Granted at
    /// install; an operator `operation_bindings` entry replaces them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operation_bindings: Vec<InstalledOperationBindingRequest>,
    /// The package asks to block/unblock routing to peers.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub peer_blocks: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub config_schema: Option<InstalledPluginConfigSchema>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub web_ui: Option<InstalledPluginWebUiMetadata>,
}

/// A provider connection requested by capability (see `OperationBindingManifest`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InstalledOperationBindingRequest {
    pub name: String,
    pub capability: String,
    pub setup_operation: String,
    pub operations: Vec<String>,
    pub setup_directory: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginWebUiMetadata {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pages: Vec<InstalledPluginWebUiPageMetadata>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub config_sections: Vec<InstalledPluginWebUiConfigSectionMetadata>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contributions: Vec<InstalledPluginWebUiContributionMetadata>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bundles: Vec<InstalledPluginWebUiBundleMetadata>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub asset_root: Option<PathBuf>,
    #[serde(default)]
    pub validation: InstalledPluginWebUiValidation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginWebUiPageMetadata {
    pub id: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub icon: Option<String>,
    pub route: String,
    pub bundle_id: String,
    pub entry_script: String,
    #[serde(default)]
    pub placement: InstalledPluginWebUiPagePlacement,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub host_header: Option<bool>,
}

/// A manifest-declared placement request, not a promotion decision: the
/// host also requires the persisted `web_ui_primary_tab` operator
/// preference before it renders a page as a primary tab. Absent on disk
/// (a `plugin-manifest.json` packaged before this field existed) defaults
/// to `Auxiliary` via `#[serde(default)]`, so older packages keep working.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstalledPluginWebUiPagePlacement {
    #[default]
    Auxiliary,
    Primary,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginWebUiConfigSectionMetadata {
    pub id: String,
    pub title: String,
    pub entry_script: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub parent_tab: Option<String>,
    pub bundle_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginWebUiContributionMetadata {
    pub id: String,
    pub slot: String,
    pub label: String,
    pub bundle_id: String,
    pub entry_script: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginWebUiBundleMetadata {
    pub id: String,
    pub root_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginWebUiValidation {
    pub status: InstalledPluginWebUiValidationStatus,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub reason: Option<String>,
}

impl Default for InstalledPluginWebUiValidation {
    fn default() -> Self {
        Self {
            status: InstalledPluginWebUiValidationStatus::Invalid,
            reason: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstalledPluginWebUiValidationStatus {
    Valid,
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstalledPluginConfigSchema {
    pub plugin_name: String,
    pub schema_version: u32,
    #[serde(default)]
    pub allow_unvalidated_config: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub settings: Vec<InstalledPluginSettingSchema>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstalledPluginSettingSchema {
    pub key: String,
    pub value_schema: InstalledPluginValueSchema,
    #[serde(default)]
    pub required: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub default_json: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<InstalledPluginConstraint>,
    pub apply_mode: InstalledPluginApplyMode,
    pub restart_scope: InstalledPluginRestartScope,
    pub visibility: InstalledPluginVisibility,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub presentation: Option<InstalledPluginPresentationMetadata>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub control_behavior: Option<InstalledPluginControlBehavior>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginPresentationMetadata {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub help: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub category_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub category_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub category_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub category_order: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub setting_order: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub placeholder: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub control_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub renderer_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginValueSchema {
    pub kind: InstalledPluginValueKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub enum_values: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub items: Option<Box<InstalledPluginValueSchema>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub object_properties: Vec<InstalledPluginObjectProperty>,
    #[serde(default)]
    pub allow_additional_properties: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginObjectProperty {
    pub key: String,
    pub value_schema: InstalledPluginValueSchema,
    #[serde(default)]
    pub required: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstalledPluginValueKind {
    Boolean,
    Integer,
    Float,
    String,
    Path,
    Url,
    Enum,
    Array,
    Object,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstalledPluginApplyMode {
    StaticOnLoad,
    DynamicValidationOnly,
    DynamicApply,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstalledPluginRestartScope {
    None,
    ModelReload,
    ProcessRestart,
    MeshRestart,
    PluginProcess,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstalledPluginVisibility {
    User,
    Advanced,
    Hidden,
    Internal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InstalledPluginConstraint {
    NonEmpty,
    Positive,
    Range {
        #[serde(skip_serializing_if = "Option::is_none", default)]
        min: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        max: Option<String>,
    },
    AllowedValues {
        values: Vec<String>,
    },
    Requires {
        key: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstalledPluginMetadata {
    pub name: String,
    pub source_repository: String,
    pub installed_version: String,
    pub target_triple: String,
    pub downloaded_asset_name: String,
    pub install_path: PathBuf,
    pub enabled: bool,
    /// Legacy: whether this record was installed by the retired
    /// bundled-default system. New installs are never default-managed;
    /// `migrate_legacy_defaults` rewrites surviving records to normal managed
    /// ones while keeping their verified identity and recorded grants.
    #[serde(default)]
    pub default_managed: bool,
    /// The host-version compatibility the installed release declared, kept
    /// from install time so an upgrade judges the installed version rather
    /// than re-deriving it from the catalog. `None` for legacy installs:
    /// compatibility is then unknown, not excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_compatibility: Option<crate::compatibility::HostCompatibility>,
    /// The host surfaces a legacy default-managed install was reviewed to
    /// use, stored as surface keys and enforced at launch. `None` for a
    /// plugin whose whole package is trusted as installed (the disclosure at
    /// install time is the grant).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_surfaces: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub manifest: Option<InstalledPluginManifestMetadata>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub last_protocol_version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub last_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub last_error: Option<String>,
    /// The SHA-256 the installed archive was verified against when it was
    /// installed: the digest the plugin catalog pins for this platform, or,
    /// for a reference that names no catalog entry, the digest GitHub reported
    /// for the release asset. Absent for a local `--archive` install and for
    /// metadata written before installs recorded provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_sha256: Option<String>,
}

impl InstalledPluginMetadata {
    /// The plugin's executable, named for the target it was installed for,
    /// the same name the install checked. A stored triple this build does not
    /// support (a hand-written or test record) falls back to the host's suffix.
    pub fn executable_path(&self) -> PathBuf {
        let suffix = crate::target::PluginTarget::executable_suffix_for(&self.target_triple)
            .unwrap_or(std::env::consts::EXE_SUFFIX);
        self.install_path.join(format!("{}{suffix}", self.name))
    }

    pub fn web_ui_asset_root_path(&self) -> Option<PathBuf> {
        let web_ui = self.manifest.as_ref()?.web_ui.as_ref()?;
        if web_ui.validation.status != InstalledPluginWebUiValidationStatus::Valid {
            return None;
        }
        web_ui
            .asset_root
            .as_ref()
            .map(|asset_root| self.install_path.join(asset_root))
    }
}

#[derive(Debug, Clone)]
pub struct PluginStore {
    root: PathBuf,
}

impl PluginStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn save(&self, metadata: &InstalledPluginMetadata) -> Result<()> {
        validate_plugin_name(&metadata.name)?;
        let _lock = self.lock_mutations()?;
        self.save_locked(metadata)
    }

    /// Serialize package placement and metadata changes across processes.
    pub(crate) fn lock_mutations(&self) -> Result<fs::File> {
        fs::create_dir_all(&self.root)
            .with_context(|| format!("create plugin store {}", self.root.display()))?;
        let path = self.root.join(".mutations.lock");
        let lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .with_context(|| format!("open plugin store lock {}", path.display()))?;
        lock.lock()
            .with_context(|| format!("lock plugin store {}", self.root.display()))?;
        Ok(lock)
    }

    /// Write metadata with the mutation lock held by the caller.
    pub(crate) fn save_locked(&self, metadata: &InstalledPluginMetadata) -> Result<()> {
        validate_plugin_name(&metadata.name)?;
        let plugin_dir = self.plugin_dir(&metadata.name);
        fs::create_dir_all(&plugin_dir).with_context(|| {
            format!("create plugin metadata directory {}", plugin_dir.display())
        })?;
        let metadata_path = self.metadata_path(&metadata.name);
        let temp_path = metadata_path.with_extension("json.tmp");
        let contents = serde_json::to_vec_pretty(metadata)?;
        fs::write(&temp_path, contents)
            .with_context(|| format!("write plugin metadata {}", temp_path.display()))?;
        fs::rename(&temp_path, &metadata_path).with_context(|| {
            format!(
                "replace plugin metadata {} with {}",
                metadata_path.display(),
                temp_path.display()
            )
        })?;
        Ok(())
    }

    pub fn load(&self, name: &str) -> Result<InstalledPluginMetadata> {
        self.try_load(name)?
            .with_context(|| format!("plugin '{name}' is not installed"))
    }

    pub fn try_load(&self, name: &str) -> Result<Option<InstalledPluginMetadata>> {
        validate_plugin_name(name)?;
        let metadata_path = self.metadata_path(name);
        if !metadata_path.exists() {
            return Ok(None);
        }
        let contents = fs::read(&metadata_path)
            .with_context(|| format!("read plugin metadata {}", metadata_path.display()))?;
        Ok(Some(serde_json::from_slice(&contents).with_context(
            || format!("parse plugin metadata {}", metadata_path.display()),
        )?))
    }

    pub fn load_optional(&self, name: &str) -> Result<Option<InstalledPluginMetadata>> {
        self.try_load(name)
    }

    pub fn list(&self) -> Result<Vec<InstalledPluginMetadata>> {
        if !self.root.exists() {
            return Ok(Vec::new());
        }

        let mut plugins = Vec::new();
        for entry in fs::read_dir(&self.root)
            .with_context(|| format!("read plugin store {}", self.root.display()))?
        {
            let entry = entry
                .with_context(|| format!("read plugin store entry {}", self.root.display()))?;
            if !entry
                .file_type()
                .with_context(|| format!("read file type for {}", entry.path().display()))?
                .is_dir()
            {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if is_valid_name(&name) && self.metadata_path(&name).exists() {
                plugins.push(self.load(&name)?);
            }
        }
        plugins.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(plugins)
    }

    pub fn set_enabled(&self, name: &str, enabled: bool) -> Result<InstalledPluginMetadata> {
        validate_plugin_name(name)?;
        if !self.root.exists() {
            bail!("plugin '{name}' is not installed");
        }
        let _lock = self.lock_mutations()?;
        let mut metadata = self.load(name)?;
        metadata.enabled = enabled;
        self.save_locked(&metadata)?;
        Ok(metadata)
    }

    /// Rewrite surviving legacy default-managed records to normal managed
    /// ones. The bundled-default system that installed them is retired, so
    /// the flag no longer means anything; what the operator had keeps its
    /// verified identity, settings, data, enabled state, and effective
    /// grants (the legacy surface allowlist, recorded now so it survives).
    /// Never expands grants and never enables or disables anything. Returns
    /// the names that were migrated; empty once nothing is left to migrate.
    pub fn migrate_legacy_defaults(&self) -> Result<Vec<String>> {
        let legacy_names: Vec<_> = self
            .list()?
            .into_iter()
            .filter(|metadata| metadata.default_managed)
            .map(|metadata| metadata.name)
            .collect();
        if legacy_names.is_empty() {
            return Ok(legacy_names);
        }
        let _lock = self.lock_mutations()?;
        let mut migrated = Vec::new();
        for name in legacy_names {
            let Some(mut metadata) = self
                .try_load(&name)?
                .filter(|metadata| metadata.default_managed)
            else {
                continue;
            };
            metadata.default_managed = false;
            metadata
                .allowed_surfaces
                .get_or_insert_with(|| crate::legacy_defaults::migrated_allows_keys(&name));
            self.save_locked(&metadata)?;
            migrated.push(name);
        }
        Ok(migrated)
    }

    /// Remove what the store holds under `name`, also when its record cannot
    /// be read. `false` when there was nothing to remove.
    pub fn delete(&self, name: &str) -> Result<bool> {
        validate_plugin_name(name)?;
        if !self.root.exists() {
            return Ok(false);
        }
        let _lock = self.lock_mutations()?;
        let metadata = self.load(name).ok();
        if let Some(parent) = metadata
            .as_ref()
            .and_then(|metadata| metadata.install_path.parent())
        {
            crate::placement::remove_stale_backups(parent, name);
        }
        crate::placement::remove_stale_backups(&self.root.join("installed"), name);
        if let Some(metadata) = metadata
            && metadata.install_path.exists()
        {
            crate::placement::discard_installed_tree(&metadata.install_path)?;
        }
        let plugin_dir = self.plugin_dir(name);
        let records: Vec<_> = [METADATA_FILE, DEFAULT_OFF_FILE]
            .iter()
            .map(|file| plugin_dir.join(file))
            .filter(|record| record.is_file())
            .collect();
        if name.eq_ignore_ascii_case("installed") {
            // A valid name too, but this directory holds the files of every plugin.
            // Windows and macOS open it under any case.
            for record in &records {
                fs::remove_file(record)
                    .with_context(|| format!("delete plugin metadata {}", record.display()))?;
            }
        } else if !records.is_empty() {
            fs::remove_dir_all(&plugin_dir)
                .with_context(|| format!("delete plugin metadata {}", plugin_dir.display()))?;
        }
        Ok(!records.is_empty())
    }

    /// Record whether a default plugin is turned off: while it is, the
    /// installers and `mesh-llm update` do not install it. This works when
    /// the plugin is not installed: `plugins delete` leaves this record for a
    /// default, and `plugins disable` leaves it for a default not installed.
    pub fn set_default_turned_off(&self, name: &str, off: bool) -> Result<()> {
        validate_plugin_name(name)?;
        if !off && !self.root.exists() {
            return Ok(());
        }
        let _lock = self.lock_mutations()?;
        let marker = self.plugin_dir(name).join(DEFAULT_OFF_FILE);
        if off {
            let plugin_dir = self.plugin_dir(name);
            fs::create_dir_all(&plugin_dir).with_context(|| {
                format!("create plugin metadata directory {}", plugin_dir.display())
            })?;
            fs::write(&marker, b"").with_context(|| format!("write {}", marker.display()))?;
        } else if marker.exists() {
            fs::remove_file(&marker).with_context(|| format!("remove {}", marker.display()))?;
        }
        Ok(())
    }

    /// Whether `plugins disable` turned this default off while it was not installed.
    pub fn default_turned_off(&self, name: &str) -> bool {
        is_valid_name(name) && self.plugin_dir(name).join(DEFAULT_OFF_FILE).exists()
    }

    fn plugin_dir(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    fn metadata_path(&self, name: &str) -> PathBuf {
        self.plugin_dir(name).join(METADATA_FILE)
    }
}

pub fn default_store_root() -> Result<PathBuf> {
    // A non-UTF-8 value stays unset: the path is saved in JSON metadata.
    store_root_from(
        std::env::var("MESH_LLM_PLUGIN_DIR").ok().map(Into::into),
        dirs::home_dir(),
    )
}

/// An empty `MESH_LLM_PLUGIN_DIR` (what a systemd `Environment=` line that
/// clears it sets) counts as unset, not as the working directory.
fn store_root_from(
    plugin_dir: Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> Result<PathBuf> {
    if let Some(path) = plugin_dir.filter(|path| !path.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    let home = home.context("Cannot determine home directory")?;
    Ok(home.join(".mesh-llm").join("plugins"))
}

fn validate_plugin_name(name: &str) -> Result<()> {
    if is_valid_name(name) {
        Ok(())
    } else {
        bail!("invalid plugin name: {name}")
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn an_empty_plugin_dir_falls_back_to_home() {
        let home = PathBuf::from("/home/node");
        assert_eq!(
            store_root_from(Some("".into()), Some(home.clone())).unwrap(),
            home.join(".mesh-llm").join("plugins")
        );
        assert_eq!(
            store_root_from(Some("/srv/plugins".into()), Some(home)).unwrap(),
            PathBuf::from("/srv/plugins")
        );
    }

    #[test]
    fn executable_path_follows_the_stored_target_on_any_host() {
        let mut item = metadata("demo");
        for (triple, executable) in [
            ("x86_64-pc-windows-msvc", "demo.exe".to_string()),
            ("aarch64-pc-windows-msvc", "demo.exe".to_string()),
            ("x86_64-unknown-linux-gnu", "demo".to_string()),
            ("aarch64-apple-darwin", "demo".to_string()),
            (
                "test-target",
                format!("demo{}", std::env::consts::EXE_SUFFIX),
            ),
        ] {
            item.target_triple = triple.to_string();
            assert_eq!(
                item.executable_path(),
                item.install_path.join(&executable),
                "{triple}"
            );
        }
    }

    fn metadata(name: &str) -> InstalledPluginMetadata {
        InstalledPluginMetadata {
            name: name.to_string(),
            source_repository: "https://github.com/mesh-llm/blackboard".to_string(),
            installed_version: "v1.0.0".to_string(),
            target_triple: "aarch64-apple-darwin".to_string(),
            downloaded_asset_name: "blackboard-v1.0.0-aarch64-apple-darwin.tar.gz".to_string(),
            install_path: PathBuf::from("/tmp/plugins/blackboard"),
            enabled: true,
            default_managed: false,
            host_compatibility: None,
            allowed_surfaces: None,
            manifest: Some(InstalledPluginManifestMetadata {
                openai_exchange_hook: None,
                operation_bindings: Vec::new(),
                peer_blocks: false,
                config_schema: Some(InstalledPluginConfigSchema {
                    plugin_name: name.to_string(),
                    schema_version: SUPPORTED_PLUGIN_SCHEMA_VERSION,
                    allow_unvalidated_config: false,
                    settings: vec![InstalledPluginSettingSchema {
                        key: "retention_days".to_string(),
                        value_schema: InstalledPluginValueSchema {
                            kind: InstalledPluginValueKind::Integer,
                            enum_values: Vec::new(),
                            items: None,
                            object_properties: Vec::new(),
                            allow_additional_properties: false,
                        },
                        required: true,
                        default_json: Some("14".to_string()),
                        constraints: vec![InstalledPluginConstraint::Range {
                            min: Some("1".to_string()),
                            max: Some("365".to_string()),
                        }],
                        apply_mode: InstalledPluginApplyMode::DynamicValidationOnly,
                        restart_scope: InstalledPluginRestartScope::PluginProcess,
                        visibility: InstalledPluginVisibility::User,
                        description: Some("How long to retain entries.".to_string()),
                        presentation: Some(InstalledPluginPresentationMetadata {
                            label: Some("Retention days".to_string()),
                            help: Some("How long to retain entries.".to_string()),
                            category_id: Some("retention".to_string()),
                            category_label: Some("Retention".to_string()),
                            category_summary: Some("Retention settings".to_string()),
                            category_order: Some(10),
                            setting_order: Some(20),
                            unit: Some("days".to_string()),
                            placeholder: None,
                            control_hint: Some("number".to_string()),
                            renderer_id: None,
                        }),
                        control_behavior: None,
                    }],
                }),
                web_ui: None,
            }),
            last_protocol_version: Some(2),
            last_status: Some("running".to_string()),
            last_error: None,
            verified_sha256: None,
        }
    }

    #[test]
    fn saves_loads_and_lists_metadata() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());

        store.save(&metadata("blackboard")).unwrap();
        store.save(&metadata("notes")).unwrap();

        let loaded = store.load("blackboard").unwrap();
        assert_eq!(loaded.name, "blackboard");
        assert!(loaded.enabled);
        assert_eq!(
            loaded
                .manifest
                .as_ref()
                .and_then(|manifest| manifest.config_schema.as_ref())
                .map(|schema| schema.schema_version),
            Some(SUPPORTED_PLUGIN_SCHEMA_VERSION)
        );
        assert_eq!(
            loaded
                .manifest
                .as_ref()
                .and_then(|manifest| manifest.config_schema.as_ref())
                .and_then(|schema| schema.settings.first())
                .and_then(|setting| setting.presentation.as_ref())
                .and_then(|presentation| presentation.unit.as_deref()),
            Some("days")
        );
        assert_eq!(loaded.last_protocol_version, Some(2));

        let listed = store.list().unwrap();
        assert_eq!(
            listed
                .iter()
                .map(|plugin| plugin.name.as_str())
                .collect::<Vec<_>>(),
            vec!["blackboard", "notes"]
        );
    }

    #[test]
    fn legacy_migration_preserves_explicit_grants_and_is_idempotent() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        for allowed in [None, Some(Vec::new()), Some(vec!["web_ui".to_string()])] {
            let mut old = metadata("capsules");
            old.default_managed = true;
            old.enabled = false;
            old.allowed_surfaces = allowed.clone();
            store.save(&old).unwrap();

            assert_eq!(store.migrate_legacy_defaults().unwrap(), ["capsules"]);
            let migrated = store.load("capsules").unwrap();
            assert!(!migrated.default_managed);
            assert!(!migrated.enabled);
            assert_eq!(
                migrated.allowed_surfaces,
                allowed.or_else(|| Some(crate::legacy_defaults::migrated_allows_keys("capsules")))
            );
            assert_eq!(migrated.last_protocol_version, old.last_protocol_version);
            assert!(store.migrate_legacy_defaults().unwrap().is_empty());
        }
    }

    #[test]
    fn updates_enabled_state() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        store.save(&metadata("blackboard")).unwrap();

        let disabled = store.set_enabled("blackboard", false).unwrap();
        assert!(!disabled.enabled);
        assert!(!store.load("blackboard").unwrap().enabled);
    }

    #[test]
    fn load_optional_distinguishes_missing_metadata() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());

        assert!(store.load_optional("blackboard").unwrap().is_none());

        store.save(&metadata("blackboard")).unwrap();
        assert_eq!(
            store.load_optional("blackboard").unwrap().unwrap().name,
            "blackboard"
        );
    }

    #[test]
    fn deletes_metadata_directory() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let install_temp = TempDir::new().unwrap();
        let install_path = install_temp.path().join("blackboard");
        std::fs::create_dir_all(&install_path).unwrap();
        let mut metadata = metadata("blackboard");
        metadata.install_path = install_path.clone();
        store.save(&metadata).unwrap();

        assert!(store.delete("blackboard").unwrap());
        assert!(store.list().unwrap().is_empty());
        assert!(!install_path.exists());
    }

    // When the install cannot be moved aside, the delete fails with the
    // install whole: every file is still there and the metadata stays.
    #[cfg(windows)]
    #[test]
    fn delete_keeps_the_install_whole_when_it_cannot_be_moved_aside() {
        use std::os::windows::fs::OpenOptionsExt;

        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let install_path = temp.path().join("installed").join("demo");
        std::fs::create_dir_all(&install_path).unwrap();
        std::fs::write(install_path.join("data.txt"), b"keep").unwrap();
        let held = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0x1 | 0x2)
            .open(install_path.join("data.txt"))
            .unwrap();
        let mut metadata = metadata("demo");
        metadata.install_path = install_path.clone();
        store.save(&metadata).unwrap();

        let result = store.delete("demo");

        assert!(
            result.is_err(),
            "a file that blocks the move blocks the delete"
        );
        assert_eq!(
            std::fs::read(install_path.join("data.txt")).unwrap(),
            b"keep"
        );
        assert!(store.load("demo").is_ok(), "the metadata stays recorded");
        let leftovers: Vec<_> = std::fs::read_dir(temp.path().join("installed"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(leftovers, ["demo"], "nothing is moved aside");

        drop(held);
        store.delete("demo").unwrap();
        assert!(store.list().unwrap().is_empty());
        assert!(!install_path.exists());
    }

    // Windows keeps a running executable from being deleted, but the install
    // can be moved aside: the plugin is gone, and what is left of the
    // executable is removed by the next delete once it has exited.
    #[cfg(windows)]
    #[test]
    fn delete_moves_aside_a_running_executable_for_an_earlier_delete_to_remove() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let install_path = temp.path().join("installed").join("demo");
        std::fs::create_dir_all(&install_path).unwrap();
        std::fs::write(install_path.join("data.txt"), b"keep").unwrap();
        let system_root = std::env::var_os("SystemRoot").expect("SystemRoot is set on Windows");
        let exe = install_path.join("demo.exe");
        std::fs::copy(Path::new(&system_root).join(r"System32\PING.EXE"), &exe).unwrap();
        let mut running = std::process::Command::new(&exe)
            .args(["-n", "60", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut metadata = metadata("demo");
        metadata.install_path = install_path.clone();
        store.save(&metadata).unwrap();

        store.delete("demo").unwrap();

        assert!(store.list().unwrap().is_empty());
        assert!(!install_path.exists(), "the install path is free again");
        let leftovers: Vec<_> = std::fs::read_dir(temp.path().join("installed"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(leftovers.len(), 1, "{leftovers:?}");
        let discarded = temp.path().join("installed").join(&leftovers[0]);
        assert!(discarded.join("demo").join("demo.exe").exists());

        running.kill().unwrap();
        running.wait().unwrap();
        store.delete("demo").unwrap();
        assert!(!discarded.exists(), "the next delete removes what was left");
    }

    #[test]
    fn delete_removes_a_tree_moved_aside_by_an_earlier_delete() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let install_root = temp.path().join("installed");
        let install_path = install_root.join("demo");
        std::fs::create_dir_all(&install_path).unwrap();
        std::fs::write(install_path.join("demo.exe"), b"binary").unwrap();
        // What a delete of a running plugin leaves after the executable exits.
        let leftover = install_root.join("+discarded-leftover").join("demo");
        std::fs::create_dir_all(leftover.parent().unwrap()).unwrap();
        std::fs::rename(&install_path, &leftover).unwrap();
        let mut metadata = metadata("demo");
        metadata.install_path = install_path.clone();
        store.save(&metadata).unwrap();

        store.delete("demo").unwrap();

        assert!(store.list().unwrap().is_empty());
        assert!(!install_root.join("+discarded-leftover").exists());
    }

    #[test]
    fn a_delete_that_finds_nothing_says_so() {
        let temp = TempDir::new().unwrap();
        // The store is created by the first install.
        let store = PluginStore::new(temp.path().join("plugins"));
        assert!(!store.delete("blackbord").unwrap());

        store.save(&metadata("blackboard")).unwrap();
        assert!(!store.delete("blackbord").unwrap());
        assert!(store.load("blackboard").is_ok());
    }

    #[test]
    fn deleting_the_name_of_the_files_directory_keeps_every_plugin() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let mut metadata = metadata("blackboard");
        metadata.install_path = temp.path().join("installed").join("blackboard");
        std::fs::create_dir_all(&metadata.install_path).unwrap();
        store.save(&metadata).unwrap();

        assert!(!store.delete("installed").unwrap());
        assert!(metadata.install_path.exists());

        // A default that is turned off has no record, and can be deleted.
        store.set_default_turned_off("agents", true).unwrap();
        assert!(store.delete("agents").unwrap());
        assert!(!store.default_turned_off("agents"));
    }

    #[test]
    fn deleting_a_plugin_named_installed_keeps_the_other_plugins() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let files = temp.path().join("installed");
        // The package of this plugin has the name of a record.
        std::fs::create_dir_all(files.join(DEFAULT_OFF_FILE)).unwrap();
        assert!(!store.delete("installed").unwrap());
        assert!(files.join(DEFAULT_OFF_FILE).exists());

        let mut named_installed = metadata("installed");
        named_installed.install_path = files.join("installed");
        std::fs::create_dir_all(&named_installed.install_path).unwrap();
        store.save(&named_installed).unwrap();

        // Windows and macOS find the record under this name too.
        store.delete("Installed").unwrap();
        assert!(files.join(DEFAULT_OFF_FILE).exists());

        std::fs::create_dir_all(&named_installed.install_path).unwrap();
        store.save(&named_installed).unwrap();
        assert!(store.delete("installed").unwrap());
        assert!(store.load("installed").is_err());
        assert!(!named_installed.install_path.exists());
        assert!(files.join(DEFAULT_OFF_FILE).exists());
    }

    #[test]
    fn a_plugin_whose_record_cannot_be_read_can_be_deleted() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        store.save(&metadata("blackboard")).unwrap();
        std::fs::write(store.metadata_path("blackboard"), "{").unwrap();
        assert!(store.load("blackboard").is_err());

        assert!(store.delete("blackboard").unwrap());
        assert!(!store.plugin_dir("blackboard").exists());
    }

    #[test]
    fn dot_names_do_not_reach_the_store_root_or_its_parent() {
        let temp = TempDir::new().unwrap();
        let root = temp.path().join("plugins");
        let store = PluginStore::new(&root);
        store.save(&metadata("blackboard")).unwrap();
        let sibling = temp.path().join("config.toml");
        std::fs::write(&sibling, "keep").unwrap();

        for name in [".", "..", "..."] {
            assert!(store.delete(name).is_err(), "{name}");
            assert!(store.save(&metadata(name)).is_err(), "{name}");
            assert!(store.set_enabled(name, false).is_err(), "{name}");
        }
        assert!(sibling.exists());
        assert_eq!(store.list().unwrap().len(), 1);
    }

    #[test]
    fn list_ignores_non_metadata_directories() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        std::fs::create_dir_all(temp.path().join("installed").join("blackboard")).unwrap();
        store.save(&metadata("blackboard")).unwrap();

        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "blackboard");
    }

    #[test]
    fn load_legacy_metadata_without_control_behavior() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let plugin_dir = temp.path().join("blackboard");
        std::fs::create_dir_all(&plugin_dir).unwrap();
        std::fs::write(
            plugin_dir.join(METADATA_FILE),
            r#"{
  "name": "blackboard",
  "source_repository": "https://github.com/mesh-llm/blackboard",
  "installed_version": "v1.0.0",
  "target_triple": "aarch64-apple-darwin",
  "downloaded_asset_name": "blackboard-v1.0.0-aarch64-apple-darwin.tar.gz",
  "install_path": "/tmp/plugins/blackboard",
  "enabled": true,
  "manifest": {
    "config_schema": {
      "plugin_name": "blackboard",
      "schema_version": 1,
      "allow_unvalidated_config": false,
      "settings": [
        {
          "key": "retention_days",
          "value_schema": { "kind": "integer" },
          "required": true,
          "apply_mode": "dynamic_validation_only",
          "restart_scope": "plugin_process",
          "visibility": "user"
        }
      ]
    }
  }
}"#,
        )
        .unwrap();

        let loaded = store.load("blackboard").unwrap();
        let setting = loaded
            .manifest
            .as_ref()
            .and_then(|manifest| manifest.config_schema.as_ref())
            .and_then(|schema| schema.settings.first())
            .expect("legacy setting should load");

        assert!(setting.control_behavior.is_none());
    }
}
