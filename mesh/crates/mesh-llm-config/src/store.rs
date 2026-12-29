use crate::{ConfigEditor, ConfigValueSource, MeshConfig, validate_config};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use toml_edit::{ArrayOfTables, DocumentMut, Item, Table, value};

pub fn config_path(override_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = override_path {
        return Ok(path.to_path_buf());
    }
    if let Some(path) = crate::env_overrides::config_path_override() {
        return Ok(path);
    }
    let home = dirs::home_dir().context("Cannot determine home directory")?;
    Ok(home.join(".mesh-llm").join("config.toml"))
}

/// Refuse a config file named with `--config` or `MESH_LLM_CONFIG` that does
/// not exist. [`load_config`] reads a missing file as the defaults, which is
/// right for `~/.mesh-llm/config.toml` but turns a typo in a named path into
/// the defaults too, public relays included. A path whose existence cannot
/// be checked is an error as well, never taken for a missing file.
pub fn ensure_explicit_config_exists(override_path: Option<&Path>) -> Result<()> {
    check_explicit_config_exists(override_path, crate::env_overrides::config_path_override())
}

fn check_explicit_config_exists(
    override_path: Option<&Path>,
    environment_path: Option<PathBuf>,
) -> Result<()> {
    let (path, source) = match (override_path, environment_path) {
        (Some(path), _) => (path.to_path_buf(), ""),
        (None, Some(path)) => (path, " (from MESH_LLM_CONFIG)"),
        (None, None) => return Ok(()),
    };
    if !config_file_exists(&path, source)? {
        bail!("config file {}{source} does not exist", path.display());
    }
    Ok(())
}

/// Whether the config file is there. One that can't be checked is an error, never a missing one.
fn config_file_exists(path: &Path, source: &str) -> Result<bool> {
    path.try_exists()
        .with_context(|| format!("cannot check config file {}{source}", path.display()))
}

pub fn load_config(override_path: Option<&Path>) -> Result<MeshConfig> {
    let path = config_path(override_path)?;
    let mut config = if config_file_exists(&path, "")? {
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read config {}", path.display()))?;
        parse_config_toml(&raw).with_context(|| format!("Invalid config {}", path.display()))?
    } else {
        MeshConfig::default()
    };
    crate::env_overrides::apply_env_overrides(&mut config)?;
    Ok(config)
}

pub fn parse_config_toml(raw: &str) -> Result<MeshConfig> {
    let config = parse_config_toml_structural(raw)?;
    let diagnostics = crate::plugin_validation::plugin_misplaced_key_diagnostics(Some(raw));
    if !diagnostics.is_empty() {
        bail!("{}", crate::legacy_validation_error_text(&diagnostics));
    }
    validate_config(&config)?;
    Ok(config)
}

/// Structurally deserializes `raw` into a `MeshConfig`, performing the same
/// config-source tagging as `parse_config_toml` (e.g.
/// `runtime.lifecycle_log_parser_source`), but WITHOUT enforcing semantic
/// validation.
///
/// This exists for callers like `mesh-llm config validate` that want to
/// report semantic diagnostics themselves (so an operator sees the full
/// diagnostics list for a broken file) rather than hard-failing on the first
/// error the way `parse_config_toml` / `load_config` do for production config
/// loading, where refusing to boot on an invalid config is the correct
/// behavior.
pub fn parse_config_toml_structural(raw: &str) -> Result<MeshConfig> {
    let document: toml::Value = toml::from_str(raw).context("failed to parse config TOML")?;
    let has_lifecycle_log_parser = document
        .get("runtime")
        .and_then(toml::Value::as_table)
        .is_some_and(|runtime| runtime.contains_key("lifecycle_log_parser"));
    let mut config: MeshConfig = document.try_into().context("failed to parse config TOML")?;
    if has_lifecycle_log_parser {
        config.runtime.lifecycle_log_parser_source = ConfigValueSource::Config;
    }
    Ok(config)
}

pub fn config_to_toml(config: &MeshConfig) -> Result<String> {
    validate_config(config)?;
    toml::to_string(config).context("toml serialization failed")
}

/// An exclusive hold on a config file, for one read-modify-write of it.
///
/// Every process that rewrites the file from what it read takes this first:
/// the CLI's edits and a running node's local configuration writes. It is an
/// advisory lock on a `<file>.lock` beside the config, released on drop.
#[derive(Debug)]
pub struct ConfigFileLock {
    _file: std::fs::File,
}

/// The lock file guarding the config file at `path`.
pub fn config_lock_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_else(|| "config".into());
    name.push(".lock");
    path.with_file_name(name)
}

/// Wait for the exclusive hold on the config file at `path`.
pub fn lock_config_file(path: &Path) -> Result<ConfigFileLock> {
    let lock_path = config_lock_path(path);
    if let Some(parent) = lock_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        crate::private_file::create_private_dirs(parent)
            .with_context(|| format!("failed to create config directory {}", parent.display()))?;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .with_context(|| format!("failed to open config lock {}", lock_path.display()))?;
    file.lock()
        .with_context(|| format!("failed to lock config {}", lock_path.display()))?;
    Ok(ConfigFileLock { _file: file })
}

#[derive(Clone, Debug)]
pub struct ConfigStore {
    path: PathBuf,
}

impl ConfigStore {
    pub fn open(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn default_path() -> Result<Self> {
        Ok(Self {
            path: config_path(None)?,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> Result<MeshConfig> {
        load_config(Some(&self.path))
    }

    /// Write `config` over the file. This does not take the config file's
    /// lock: for a read-modify-write, use [`Self::update`] or
    /// [`Self::edit_preserving`], or hold [`lock_config_file`] across it.
    pub fn save(&self, config: &MeshConfig) -> Result<()> {
        let toml_str = config_to_toml(config)?;
        crate::private_file::write_private_file(&self.path, toml_str.as_bytes())
            .with_context(|| format!("failed to write config {}", self.path.display()))
    }

    pub fn update<F>(&self, edit: F) -> Result<MeshConfig>
    where
        F: FnOnce(&mut ConfigEditor) -> Result<()>,
    {
        let _lock = lock_config_file(&self.path)?;
        let mut editor = ConfigEditor::new(self.load()?);
        edit(&mut editor)?;
        let config = editor.into_config();
        self.save(&config)?;
        Ok(config)
    }

    pub fn edit_preserving<F>(&self, edit: F) -> Result<MeshConfig>
    where
        F: FnOnce(&mut DocumentMut) -> Result<()>,
    {
        let _lock = lock_config_file(&self.path)?;
        let mut doc = self.read_document()?;
        edit(&mut doc)?;
        let config = parse_config_toml(&doc.to_string())
            .with_context(|| format!("invalid edited config {}", self.path.display()))?;
        self.write_document(&doc)?;
        Ok(config)
    }

    pub fn model_refs(&self) -> Result<Vec<String>> {
        let doc = self.read_document()?;
        let Some(models) = doc.get("models").and_then(Item::as_array_of_tables) else {
            return Ok(Vec::new());
        };
        Ok(models.iter().filter_map(model_ref_from_table).collect())
    }

    pub fn add_model_ref(&self, model_ref: &str) -> Result<Vec<String>> {
        let model_ref = normalize_model_ref(model_ref)?;
        self.edit_preserving(|doc| {
            let models = ensure_models_array(doc)?;
            if !models
                .iter()
                .filter_map(model_ref_from_table)
                .any(|configured| configured == model_ref)
            {
                let mut table = Table::new();
                table["model"] = value(model_ref);
                models.push(table);
            }
            Ok(())
        })?;
        self.model_refs()
    }

    pub fn remove_model_ref(&self, model_ref: &str) -> Result<Vec<String>> {
        let model_ref = normalize_model_ref(model_ref)?;
        self.edit_preserving(|doc| {
            let Some(models) = doc.get("models").and_then(Item::as_array_of_tables) else {
                return Ok(());
            };
            let mut next = ArrayOfTables::new();
            for table in models.iter() {
                let keep = model_ref_from_table(table)
                    .map(|configured| configured != model_ref)
                    .unwrap_or(true);
                if keep {
                    next.push(table.clone());
                }
            }
            doc["models"] = Item::ArrayOfTables(next);
            Ok(())
        })?;
        self.model_refs()
    }

    fn read_document(&self) -> Result<DocumentMut> {
        if !self.path.exists() {
            return Ok(DocumentMut::new());
        }
        let raw = std::fs::read_to_string(&self.path)
            .with_context(|| format!("failed to read config {}", self.path.display()))?;
        raw.parse::<DocumentMut>()
            .with_context(|| format!("failed to parse config {}", self.path.display()))
    }

    fn write_document(&self, doc: &DocumentMut) -> Result<()> {
        crate::private_file::write_private_file(&self.path, doc.to_string().as_bytes())
            .with_context(|| format!("failed to write config {}", self.path.display()))
    }
}

fn ensure_models_array(doc: &mut DocumentMut) -> Result<&mut ArrayOfTables> {
    if !doc.as_table().contains_key("models") {
        doc["models"] = Item::ArrayOfTables(ArrayOfTables::new());
    }
    doc["models"]
        .as_array_of_tables_mut()
        .ok_or_else(|| anyhow::anyhow!("config key `models` is not a TOML array of tables"))
}

fn model_ref_from_table(table: &Table) -> Option<String> {
    table
        .get("model")
        .and_then(Item::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn normalize_model_ref(model_ref: &str) -> Result<&str> {
    let model_ref = model_ref.trim();
    if model_ref.is_empty() {
        bail!("model ref cannot be empty");
    }
    Ok(model_ref)
}

#[cfg(test)]
mod explicit_config_tests {
    use super::*;

    #[test]
    fn a_named_config_that_does_not_exist_is_refused() {
        let directory = tempfile::TempDir::new().unwrap();
        let missing = directory.path().join("privte.toml");

        let error = check_explicit_config_exists(Some(&missing), None).unwrap_err();
        assert!(
            error.to_string().contains("privte.toml does not exist"),
            "{error}"
        );

        let error = check_explicit_config_exists(None, Some(missing.clone())).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("privte.toml (from MESH_LLM_CONFIG) does not exist"),
            "{error}"
        );
    }

    #[test]
    fn a_named_config_that_exists_and_the_default_path_are_accepted() {
        let directory = tempfile::TempDir::new().unwrap();
        let present = directory.path().join("config.toml");
        std::fs::write(&present, "").unwrap();
        let missing = directory.path().join("missing.toml");

        check_explicit_config_exists(Some(&present), None).unwrap();
        check_explicit_config_exists(None, Some(present.clone())).unwrap();
        // `--config` wins over MESH_LLM_CONFIG, as in `config_path`.
        check_explicit_config_exists(Some(&present), Some(missing)).unwrap();
        // Neither names a file: the default path may be absent.
        check_explicit_config_exists(None, None).unwrap();
    }

    #[test]
    fn a_config_that_cannot_be_checked_is_not_read_as_the_defaults() {
        let temp = tempfile::TempDir::new().unwrap();
        assert!(!config_file_exists(&temp.path().join("absent.toml"), "").unwrap());

        // No system can look up a path with a NUL in it. That comes before any override is read.
        let error = load_config(Some(Path::new("config\0.toml"))).unwrap_err();
        assert!(error.to_string().starts_with("cannot check config file"));
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn mode(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn edits_create_missing_config_directories_owner_only() {
        let temp = tempfile::TempDir::new().unwrap();
        std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o755)).unwrap();

        let updated = temp.path().join("a").join("b").join("config.toml");
        ConfigStore::open(&updated).update(|_| Ok(())).unwrap();
        assert_eq!(mode(&temp.path().join("a")), 0o700);
        assert_eq!(mode(&temp.path().join("a").join("b")), 0o700);
        assert_eq!(mode(&updated), 0o600);

        let edited = temp.path().join("c").join("config.toml");
        ConfigStore::open(&edited)
            .edit_preserving(|_| Ok(()))
            .unwrap();
        assert_eq!(mode(&temp.path().join("c")), 0o700);
        assert_eq!(mode(&edited), 0o600);
        // A parent that already existed is not ours to tighten.
        assert_eq!(mode(temp.path()), 0o755);
    }
}
