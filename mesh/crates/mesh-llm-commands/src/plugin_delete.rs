//! `mesh-llm plugins delete`: remove an installed plugin, then name what the
//! config file still says about it.

use std::io::Write;
use std::path::Path;

use anyhow::Result;
use mesh_llm_plugin_manager::{PluginStore, default_store_root};

pub(crate) fn delete(name: &str, config_path: Option<&Path>) -> Result<()> {
    let store = PluginStore::new(default_store_root()?);
    delete_in(
        &store,
        name,
        config_path,
        &mut mesh_llm_events::console_err(),
    )
}

fn delete_in(
    store: &PluginStore,
    name: &str,
    config_path: Option<&Path>,
    err: &mut impl Write,
) -> Result<()> {
    // Read first: nothing says where the package was once it is deleted.
    let package = store.load_optional(name).ok().flatten();
    if store.delete(name)? {
        writeln!(err, "🗑️  Deleted {name}")?;
    } else {
        writeln!(
            err,
            "⚠️  {name} is not installed, so nothing was deleted. `mesh-llm plugins list` shows the names."
        )?;
    }
    let package_dir = package
        .as_ref()
        .map(|package| package.install_path.as_path());
    if let Some(note) = config_entry_note(name, config_path, package_dir) {
        writeln!(err, "{note}")?;
    }
    Ok(())
}

/// What the config still has for `name`, if anything: its `[[plugin]]` entry,
/// and the models that only it can load. Deleting never edits the config: the
/// entry holds the operator's settings, which a later install uses again. A
/// config that cannot be read says nothing here. `package_dir` is where the
/// deleted package was.
fn config_entry_note(
    name: &str,
    config_path: Option<&Path>,
    package_dir: Option<&Path>,
) -> Option<String> {
    let path = mesh_llm_config::config_path(config_path).ok()?;
    let raw = std::fs::read_to_string(&path).ok()?;
    let config = mesh_llm_config::parse_config_toml_structural(&raw).ok()?;
    let entry = config.plugins.iter().find(|entry| entry.name == name);
    let own_command = entry
        .filter(|entry| entry.enabled != Some(false))
        .and_then(|entry| entry.command.as_deref())
        .filter(|command| !command.trim().is_empty());
    // A command inside the package was deleted with it, so it loads no model.
    let command_is_left = own_command.is_some_and(|command| {
        package_dir.is_none_or(|package_dir| !Path::new(command).starts_with(package_dir))
    });
    let path = path.display();
    let mut notes = Vec::new();
    if own_command.is_some() {
        notes.push(format!(
            "⚠️  {path} still has a [[plugin]] entry for {name} with its own `command`, which the node still tries to start. Remove the entry to stop that."
        ));
    } else if entry.is_some() {
        notes.push(format!(
            "⚠️  {path} still has a [[plugin]] entry for {name}. Remove it unless you plan to install the plugin again."
        ));
    }
    let models: Vec<&str> = config
        .models
        .iter()
        .filter(|model| model.provider.as_deref() == Some(name))
        .map(|model| model.model.as_str())
        .collect();
    if !command_is_left && !models.is_empty() {
        notes.push(format!(
            "⚠️  {path} still has models with `provider = \"{name}\"`: {}. The node does not start until you remove them or install the plugin again.",
            models.join(", ")
        ));
    }
    (!notes.is_empty()).then(|| notes.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_llm_plugin_manager::InstalledPluginMetadata;

    /// A store with a `capsules` record, and a config path beside it.
    struct Fixture {
        temp: tempfile::TempDir,
        store: PluginStore,
    }

    impl Fixture {
        fn new() -> Self {
            let temp = tempfile::tempdir().unwrap();
            let store = PluginStore::new(temp.path().join("plugins"));
            store
                .save(&InstalledPluginMetadata {
                    name: "capsules".into(),
                    source_repository: "https://github.com/Mesh-LLM/capsules".into(),
                    installed_version: "v0.1.3".into(),
                    target_triple: "x86_64-unknown-linux-gnu".into(),
                    downloaded_asset_name: "capsules-0.1.3-x86_64-unknown-linux-gnu.tar.gz".into(),
                    install_path: store.root().join("installed").join("capsules"),
                    enabled: true,
                    default_managed: false,
                    host_compatibility: None,
                    allowed_surfaces: None,
                    manifest: None,
                    last_protocol_version: None,
                    last_status: None,
                    last_error: None,
                    verified_sha256: None,
                })
                .unwrap();
            Self { temp, store }
        }

        /// Deletes `name` with a config file holding `config`; what it printed.
        fn delete(&self, name: &str, config: &str) -> String {
            let path = self.temp.path().join("config.toml");
            std::fs::write(&path, config).unwrap();
            let mut err = Vec::new();
            delete_in(&self.store, name, Some(&path), &mut err).unwrap();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), config);
            String::from_utf8(err).unwrap()
        }
    }

    #[test]
    fn deleting_an_installed_plugin_removes_the_record() {
        let fixture = Fixture::new();
        assert_eq!(
            fixture.delete("capsules", "[[plugin]]\nname = \"blackboard\"\n"),
            "🗑️  Deleted capsules\n"
        );
        assert!(fixture.store.load_optional("capsules").unwrap().is_none());
    }

    #[test]
    fn a_name_that_is_not_installed_is_not_reported_as_deleted() {
        let fixture = Fixture::new();
        let printed = fixture.delete("capsule", "[[plugin]]\nname = \"capsules\"\n");
        assert!(
            printed.starts_with("⚠️  capsule is not installed, so nothing was deleted."),
            "{printed}"
        );
        assert_eq!(printed.lines().count(), 1, "{printed}");
        assert!(fixture.store.load_optional("capsules").unwrap().is_some());
    }

    #[test]
    fn a_plugin_that_only_the_config_names_is_not_reported_as_deleted() {
        let printed = Fixture::new().delete(
            "mine",
            "[[plugin]]\nname = \"mine\"\ncommand = \"/opt/mine\"\n",
        );
        assert!(printed.contains("mine is not installed"), "{printed}");
        assert!(
            printed.contains("which the node still tries to start"),
            "{printed}"
        );
    }

    #[test]
    fn deleting_names_the_config_entry_it_leaves() {
        let printed = Fixture::new().delete(
            "capsules",
            "[[plugin]]\nname = \"capsules\"\n\n[plugin.settings]\nretention_days = 14\n",
        );
        assert!(
            printed.starts_with("🗑️  Deleted capsules\n⚠️  "),
            "{printed}"
        );
        assert!(
            printed.contains("config.toml still has a [[plugin]] entry for capsules. Remove it"),
            "{printed}"
        );
    }

    #[test]
    fn deleting_says_that_an_entry_with_its_own_command_still_starts() {
        let entry = "[[plugin]]\nname = \"capsules\"\ncommand = \"/opt/capsules\"\n";
        let printed = Fixture::new().delete("capsules", entry);
        assert!(
            printed.contains("which the node still tries to start"),
            "{printed}"
        );
        // A disabled entry starts nothing.
        let printed = Fixture::new().delete("capsules", &format!("{entry}enabled = false\n"));
        assert!(!printed.contains("tries to start"), "{printed}");
        assert!(
            printed.contains("still has a [[plugin]] entry"),
            "{printed}"
        );
    }

    #[test]
    fn deleting_names_the_models_that_only_this_plugin_can_load() {
        let model = "[[models]]\nmodel = \"owner/voice\"\nprovider = \"capsules\"\n\n\
                     [[models]]\nmodel = \"owner/other\"\nprovider = \"other\"\n\n";
        let needs_it =
            "still has models with `provider = \"capsules\"`: owner/voice. The node does not start";
        let printed = Fixture::new().delete("capsules", model);
        assert!(printed.contains(needs_it), "{printed}");
        assert!(!printed.contains("[[plugin]] entry"), "{printed}");

        let entry = "[[plugin]]\nname = \"capsules\"\n";
        let printed = Fixture::new().delete("capsules", &format!("{model}{entry}"));
        assert!(printed.contains(needs_it), "{printed}");
        assert!(printed.contains("[[plugin]] entry"), "{printed}");

        // An entry with its own command still loads them.
        let entry = format!("{model}{entry}command = \"/opt/capsules\"\n");
        let printed = Fixture::new().delete("capsules", &entry);
        assert!(!printed.contains("still has models"), "{printed}");

        // Unless the command was in the package that is now deleted.
        let fixture = Fixture::new();
        let command = fixture.store.root().join("installed/capsules/capsules");
        let entry = format!(
            "{model}[[plugin]]\nname = \"capsules\"\ncommand = '{}'\n",
            command.display()
        );
        let printed = fixture.delete("capsules", &entry);
        assert!(printed.contains(needs_it), "{printed}");
        assert!(
            printed.contains("which the node still tries to start"),
            "{printed}"
        );
    }

    #[test]
    fn an_unreadable_config_does_not_fail_the_delete() {
        let fixture = Fixture::new();
        assert_eq!(
            fixture.delete("capsules", "[[plugin"),
            "🗑️  Deleted capsules\n"
        );
        assert!(fixture.store.load_optional("capsules").unwrap().is_none());
    }
}
