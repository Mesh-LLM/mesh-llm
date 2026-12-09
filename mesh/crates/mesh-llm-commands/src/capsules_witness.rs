//! Keeps checkpoint delivery off for a capsules install made by setup's
//! default plugins.
//!
//! Capsules v0.1.25 and earlier send signed checkpoints to Action State's
//! hosted witness when the `witness` setting is unset; v0.1.26 and later
//! default to off. Setup installs capsules without the operator choosing it
//! (it is a default plugin, installed with no prompt), so setup writes
//! `witness = "off"` into the plugin's settings whichever release the catalog
//! pins, and an operator who wants a witness sets it. The write goes to the
//! config file the node reads: the service's when setup installs the service.
//! Agreed on Mesh-LLM/mesh-llm#3219.

use std::{io::Write, path::Path};

use anyhow::{Context, Result};
use mesh_llm_config::ConfigStore;
use toml_edit::{ArrayOfTables, DocumentMut, Item, Table, value};

pub const CAPSULES: &str = "capsules";
const WITNESS_SETTING: &str = "witness";

/// Keep capsules' checkpoints local in `config_file`, or in the invoking
/// shell's config when `None`. Setup does this before it places the package,
/// so the plugin is never loaded without the setting, and refuses the install
/// when the config cannot be written.
pub fn keep_checkpoints_local(config_file: Option<&Path>) -> Result<()> {
    let store = match config_file {
        Some(path) => ConfigStore::open(path),
        None => ConfigStore::default_path()?,
    };
    if keep_witness_off(&store)? {
        let _ = writeln!(
            mesh_llm_events::console_err(),
            "Capsules keeps its checkpoints on this node: its witness is set to off. To send them to a witness, set `witness` in the capsules plugin settings (Configuration tab or `[plugin.settings]` in config.toml)."
        );
    }
    Ok(())
}

/// Set `[[plugin]] name = "capsules"` `settings.witness = "off"` unless the
/// operator already set a witness. True when the file changed.
fn keep_witness_off(store: &ConfigStore) -> Result<bool> {
    let mut changed = false;
    store
        .edit_preserving(|doc| {
            changed = set_witness_off(doc)?;
            Ok(())
        })
        .with_context(|| format!("update {}", store.path().display()))?;
    Ok(changed)
}

fn set_witness_off(doc: &mut DocumentMut) -> Result<bool> {
    if doc.get("plugin").is_none() {
        doc["plugin"] = Item::ArrayOfTables(ArrayOfTables::new());
    }
    let plugins = doc["plugin"]
        .as_array_of_tables_mut()
        .context("`plugin` in the config is not a list of [[plugin]] tables")?;
    let index = plugins
        .iter()
        .position(|plugin| plugin.get("name").and_then(Item::as_str) == Some(CAPSULES));
    let plugin = match index {
        Some(index) => plugins.get_mut(index).context("capsules plugin entry")?,
        None => {
            let mut entry = Table::new();
            entry["name"] = value(CAPSULES);
            plugins.push(entry);
            let last = plugins.len() - 1;
            plugins.get_mut(last).context("capsules plugin entry")?
        }
    };
    if plugin.get("settings").is_none() {
        plugin["settings"] = Item::Table(Table::new());
    }
    let settings = plugin["settings"]
        .as_table_like_mut()
        .context("capsules `settings` in the config is not a table")?;
    if settings.contains_key(WITNESS_SETTING) {
        return Ok(false);
    }
    settings.insert(WITNESS_SETTING, value("off"));
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(initial: Option<&str>) -> (bool, String) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        if let Some(initial) = initial {
            std::fs::write(&path, initial).unwrap();
        }
        let store = ConfigStore::open(&path);
        let changed = keep_witness_off(&store).unwrap();
        (changed, std::fs::read_to_string(&path).unwrap())
    }

    #[test]
    fn a_missing_config_gets_a_capsules_entry_with_the_witness_off() {
        let (changed, text) = run(None);
        assert!(changed);
        let config = mesh_llm_config::parse_config_toml(&text).unwrap();
        assert_eq!(config.plugins.len(), 1);
        assert_eq!(config.plugins[0].name, "capsules");
        assert_eq!(config.plugins[0].settings["witness"].as_str(), Some("off"));
    }

    #[test]
    fn an_operator_chosen_witness_is_left_alone() {
        let initial = "[[plugin]]\nname = \"capsules\"\n\n[plugin.settings]\nwitness = \"https://witness.example.org\"\n";
        let (changed, text) = run(Some(initial));
        assert!(!changed);
        assert_eq!(text, initial);
    }

    #[test]
    fn other_settings_and_comments_survive_and_other_plugins_are_untouched() {
        let initial = "# my node\n[[plugin]]\nname = \"other\"\n\n[[plugin]]\nname = \"capsules\"\nenabled = true\n\n[plugin.settings]\nshare_record_at_completion = \"off\"\n";
        let (changed, text) = run(Some(initial));
        assert!(changed);
        assert!(text.starts_with("# my node\n"), "{text}");
        let config = mesh_llm_config::parse_config_toml(&text).unwrap();
        assert_eq!(config.plugins.len(), 2);
        let capsules = &config.plugins[1];
        assert_eq!(capsules.enabled, Some(true));
        assert_eq!(capsules.settings["witness"].as_str(), Some("off"));
        assert_eq!(
            capsules.settings["share_record_at_completion"].as_str(),
            Some("off")
        );
        assert!(config.plugins[0].settings.is_empty());
    }

    /// Setup passes the service's config file, and the write goes there.
    #[test]
    fn an_explicit_config_file_receives_the_setting() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("service.toml");
        keep_checkpoints_local(Some(&path)).unwrap();
        let config =
            mesh_llm_config::parse_config_toml(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(config.plugins[0].settings["witness"].as_str(), Some("off"));
    }

    /// A config that cannot be written is an error, so setup does not install.
    #[test]
    fn an_unwritable_config_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        // A directory where the file goes.
        let path = dir.path().join("config.toml");
        std::fs::create_dir(&path).unwrap();
        assert!(keep_checkpoints_local(Some(&path)).is_err());
    }

    #[test]
    fn a_second_run_changes_nothing() {
        let (_, once) = run(None);
        let (changed, twice) = run(Some(&once));
        assert!(!changed);
        assert_eq!(once, twice);
    }
}
