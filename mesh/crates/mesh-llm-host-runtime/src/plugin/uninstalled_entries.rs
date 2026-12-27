//! A `[[plugin]]` entry with no `command` of its own names an installed
//! plugin, and outlives `mesh-llm plugins delete`. A node start leaves such a
//! plugin out and says so, instead of refusing the whole config. A save from
//! the console stays strict: it still refuses settings nothing can check.

use super::BLOBSTORE_PLUGIN_ID;
use super::config::{MeshConfig, PluginConfigEntry, RETIRED_PAYMENT_PLUGIN, ResolvedPlugins};
use super::installed::{MISSING_PLUGIN_STATUS, NOT_LOADED_PREFIX};
use super::schema_validation::strict_plugin_schema_availability_for_config;
use mesh_llm_config::PluginSchemaAvailability;

/// `config` as the start check reads it: without the settings of a plugin
/// that is not installed. There is no schema to check them against, and no
/// plugin to hand them to.
pub(super) fn without_uninstalled_plugin_settings(config: &MeshConfig) -> MeshConfig {
    let mut checked = config.clone();
    for entry in &mut checked.plugins {
        if has_unchecked_settings(config, entry) {
            entry.settings.clear();
        }
    }
    checked
}

/// Whether `entry` has settings that nothing can check, because its plugin is
/// not installed. The console can't save the config while it does. A plugin
/// whose program alone is gone still has its recorded schema.
fn has_unchecked_settings(config: &MeshConfig, entry: &PluginConfigEntry) -> bool {
    names_an_installed_plugin(entry)
        && !entry.settings.is_empty()
        && matches!(
            strict_plugin_schema_availability_for_config(config, &entry.name),
            PluginSchemaAvailability::NotInstalled
        )
}

/// Tell the operator, as output events (the default log filter drops
/// host-runtime warnings), which configured plugins this start leaves out.
pub(crate) fn warn_about_missing_plugins(config: &MeshConfig, resolved: &ResolvedPlugins) {
    for message in missing_plugin_warnings(config, resolved) {
        let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Warning {
            message,
            context: Some("plugins".to_string()),
        });
    }
}

/// One line for each entry whose plugin could not be found. A disabled entry,
/// or one with `[plugin.startup] optional = true`, already says that is fine:
/// it only gets a line when its settings keep the console from saving. The
/// retired payment plugin has a warning of its own.
fn missing_plugin_warnings(config: &MeshConfig, resolved: &ResolvedPlugins) -> Vec<String> {
    config
        .plugins
        .iter()
        .filter(|entry| entry.name != RETIRED_PAYMENT_PLUGIN)
        .filter_map(|entry| {
            let blocks_saves = has_unchecked_settings(config, entry);
            if entry.enabled == Some(false) || entry.startup.optional {
                return blocks_saves.then(|| blocked_saves_warning(entry));
            }
            let summary = resolved.inactive.iter().find(|summary| {
                summary.name == entry.name && summary.status == MISSING_PLUGIN_STATUS
            })?;
            let error = summary.error.as_deref().unwrap_or_default();
            let reason = error.strip_prefix(NOT_LOADED_PREFIX).unwrap_or(error);
            Some(missing_plugin_warning(entry, reason, blocks_saves))
        })
        .collect()
}

fn blocked_saves_warning(entry: &PluginConfigEntry) -> String {
    format!(
        "The console can't save any change: the [[plugin]] entry for '{0}' has settings, and nothing can check them because the plugin is not installed. Remove the entry, or run `mesh-llm plugins install {0}`.",
        entry.name,
    )
}

fn missing_plugin_warning(entry: &PluginConfigEntry, reason: &str, blocks_saves: bool) -> String {
    let refused = if entry.approve_operations.is_empty() {
        ""
    } else {
        " The operations it must approve are refused until it runs."
    };
    let unsaved = if blocks_saves {
        " Until then the console can't save any change, because nothing can check the settings of this entry."
    } else {
        ""
    };
    format!(
        "The config has a [[plugin]] entry for '{}', but the node starts without it: {}. Fix that, then restart the node. If you no longer use the plugin, remove the entry.{unsaved}{refused}",
        entry.name,
        reason.trim_end_matches('.'),
    )
}

fn names_an_installed_plugin(entry: &PluginConfigEntry) -> bool {
    entry.name != BLOBSTORE_PLUGIN_ID
        && entry
            .command
            .as_deref()
            .is_none_or(|command| command.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::super::config::{
        PluginHostMode, load_config, resolve_plugins,
        validate_config_diagnostics_with_installed_plugin_schemas,
        validate_config_diagnostics_with_plugin_command_manifests,
    };
    use super::*;
    use mesh_llm_config::{ConfigDiagnosticCode, ConfigDiagnosticSeverity};
    use mesh_llm_plugin::MeshVisibility;
    use mesh_llm_plugin_manager::{InstalledPluginMetadata, PluginStore};
    use std::path::Path;

    const SETTINGS: &str = "[plugin.settings]\nurl = \"http://localhost:8000/v1\"\n";

    /// Runs `test` with an empty plugin store and no config override; callers
    /// are `#[serial_test::serial]`.
    fn with_empty_store<T>(test: impl FnOnce(&Path) -> T) -> T {
        let _overrides = crate::ConfigOverridesCleared::new();
        let store = tempfile::tempdir().expect("plugin store");
        let path = store.path().to_str().expect("UTF-8 temp path").to_string();
        mesh_llm_config::with_env_override_for_test("MESH_LLM_PLUGIN_DIR", &path, || {
            test(store.path())
        })
    }

    /// What a node start does with a config file: read it, then resolve its
    /// plugins.
    fn start(raw: &str) -> anyhow::Result<(MeshConfig, ResolvedPlugins)> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("config.toml");
        std::fs::write(&path, raw)?;
        let config = load_config(Some(&path))?;
        let resolved = resolve_plugins(
            &config,
            PluginHostMode {
                mesh_visibility: MeshVisibility::Private,
            },
        )?;
        Ok((config, resolved))
    }

    fn started(raw: &str) -> (MeshConfig, ResolvedPlugins) {
        start(raw).unwrap_or_else(|error| panic!("the node must start with\n{raw}\n{error:#}"))
    }

    /// What `mesh-llm plugins install` leaves for a package without a schema,
    /// and no program next to it.
    fn save_record(store_root: &Path, name: &str) {
        PluginStore::new(store_root)
            .save(&InstalledPluginMetadata {
                name: name.into(),
                source_repository: "https://github.com/mesh-llm/present".into(),
                installed_version: "v1.0.0".into(),
                target_triple: "test-target".into(),
                downloaded_asset_name: "present.tar.gz".into(),
                install_path: store_root.join("installed").join(name),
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
            .expect("save plugin record");
    }

    fn warnings(raw: &str) -> Vec<String> {
        let (config, resolved) = started(raw);
        missing_plugin_warnings(&config, &resolved)
    }

    #[test]
    #[serial_test::serial]
    fn a_node_starts_with_an_entry_left_by_a_deleted_plugin() {
        let entries = [
            format!("[[plugin]]\nname = \"gone\"\n\n{SETTINGS}"),
            format!("[[plugin]]\nname = \"gone\"\nenabled = false\n\n{SETTINGS}"),
            format!(
                "[[plugin]]\nname = \"gone\"\n\n{SETTINGS}\n[plugin.startup]\noptional = true\n"
            ),
            // The console writes this one when its web UI toggle is used.
            "[[plugin]]\nname = \"gone\"\nweb_ui_enabled = true\n".to_string(),
        ];
        with_empty_store(|_| {
            for raw in &entries {
                let (config, resolved) = started(raw);
                assert_eq!(
                    config.plugins[0].settings.is_empty(),
                    !raw.contains("url"),
                    "the operator's settings are kept:\n{raw}"
                );
                assert!(
                    resolved.externals.iter().all(|spec| spec.name != "gone"),
                    "nothing is launched for\n{raw}"
                );
            }
        });
    }

    #[test]
    #[serial_test::serial]
    fn a_start_names_the_plugin_it_leaves_out_and_what_to_do() {
        with_empty_store(|_| {
            for rest in [SETTINGS, "web_ui_enabled = true\n"] {
                let raw = format!("[[plugin]]\nname = \"gone\"\n{rest}");
                let warnings = warnings(&raw);
                assert_eq!(warnings.len(), 1, "{warnings:?}");
                for expected in [
                    "'gone'",
                    "the node starts without it",
                    "is not installed",
                    "mesh-llm plugins install gone",
                    "Fix that, then restart the node.",
                    "remove the entry",
                ] {
                    assert!(warnings[0].contains(expected), "{expected}: {warnings:?}");
                }
                assert_eq!(
                    warnings[0].contains("the console can't save any change"),
                    rest == SETTINGS,
                    "{warnings:?}"
                );
                assert!(!warnings[0].contains("refused"), "{warnings:?}");
            }
            let approver =
                warnings("[[plugin]]\nname = \"gone\"\napprove_operations = [\"pay\"]\n");
            assert_eq!(approver.len(), 1);
            assert!(
                approver[0].contains("operations it must approve are refused"),
                "{approver:?}"
            );
        });
    }

    #[test]
    #[serial_test::serial]
    fn a_disabled_or_optional_entry_is_left_out_quietly() {
        with_empty_store(|_| {
            for rest in ["enabled = false\n", "[plugin.startup]\noptional = true\n"] {
                let raw = format!("[[plugin]]\nname = \"gone\"\n{rest}");
                assert_eq!(warnings(&raw), Vec::<String>::new(), "{raw}");
            }
        });
    }

    #[test]
    #[serial_test::serial]
    fn a_disabled_or_optional_entry_is_named_when_its_settings_block_saves() {
        with_empty_store(|_| {
            for (before, after) in [
                ("enabled = false\n", ""),
                ("", "[plugin.startup]\noptional = true\n"),
            ] {
                let raw = format!("[[plugin]]\nname = \"gone\"\n{before}{SETTINGS}{after}");
                let warnings = warnings(&raw);
                assert_eq!(warnings.len(), 1, "{raw}\n{warnings:?}");
                for expected in [
                    "The console can't save any change",
                    "'gone'",
                    "Remove the entry",
                    "mesh-llm plugins install gone",
                ] {
                    assert!(warnings[0].contains(expected), "{expected}: {warnings:?}");
                }
            }
        });
    }

    #[test]
    #[serial_test::serial]
    fn only_a_plugin_that_is_not_installed_leaves_settings_unchecked() {
        with_empty_store(|store_root| {
            save_record(store_root, "present");
            let raw = format!(
                "[[plugin]]\nname = \"present\"\n\n{SETTINGS}\n[[plugin]]\nname = \"gone\"\n\n{SETTINGS}"
            );
            let config = mesh_llm_config::parse_config_toml_structural(&raw).unwrap();
            let blocking: Vec<_> = config
                .plugins
                .iter()
                .filter(|entry| has_unchecked_settings(&config, entry))
                .map(|entry| entry.name.as_str())
                .collect();
            assert_eq!(blocking, ["gone"]);

            let entry = &config.plugins[0];
            let warning = missing_plugin_warning(entry, "its executable is missing", false);
            assert!(!warning.contains("can't save"), "{warning}");
        });
    }

    /// `wallet-lexe` cannot be installed, and `resolve_plugins` already tells
    /// the operator what replaced it.
    #[test]
    #[serial_test::serial]
    fn the_retired_payment_plugin_gets_no_advice_to_install_it() {
        with_empty_store(|_| {
            let raw = "[[plugin]]\nname = \"wallet-lexe\"\n\n[[plugin]]\nname = \"gone\"\n";
            let warnings = warnings(raw);
            assert_eq!(warnings.len(), 1, "{warnings:?}");
            assert!(warnings[0].contains("'gone'"), "{warnings:?}");
        });
    }

    #[test]
    #[serial_test::serial]
    fn an_entry_that_grants_access_to_requests_still_stops_a_start() {
        let grant = "[plugin.openai_exchange_grant]\n\
                     endpoints = [\"chat_completions\"]\nphases = [\"request_received\"]\n\
                     deadline_ms = 100\nmax_body_bytes = 4096\n\
                     max_queue_bytes = 8192\nmax_in_flight = 2\n";
        with_empty_store(|_| {
            for settings in ["", SETTINGS] {
                let raw = format!("[[plugin]]\nname = \"gone\"\n\n{settings}{grant}");
                let error = start(&raw).expect_err("the node must not start");
                assert!(
                    format!("{error:#}").contains("mesh-llm plugins install gone"),
                    "{error:#}"
                );
                let (_, resolved) = started(&format!("{raw}[plugin.startup]\noptional = true\n"));
                assert!(resolved.externals.iter().all(|spec| spec.name != "gone"));
            }
        });
    }

    #[test]
    #[serial_test::serial]
    fn a_save_still_refuses_settings_nothing_can_check() {
        let raw = format!("[[plugin]]\nname = \"gone\"\n\n{SETTINGS}");
        with_empty_store(|_| {
            let config = mesh_llm_config::parse_config_toml_structural(&raw).unwrap();
            for diagnostics in [
                validate_config_diagnostics_with_installed_plugin_schemas(&config, Some(&raw)),
                validate_config_diagnostics_with_plugin_command_manifests(&config, Some(&raw)),
            ] {
                assert!(
                    diagnostics.iter().any(|diagnostic| {
                        diagnostic.code == ConfigDiagnosticCode::SchemaUnavailable
                            && diagnostic.severity == ConfigDiagnosticSeverity::Error
                    }),
                    "{diagnostics:?}"
                );
            }
        });
    }

    #[test]
    #[serial_test::serial]
    fn a_start_still_checks_the_settings_of_an_installed_plugin() {
        with_empty_store(|store_root| {
            save_record(store_root, "present");
            let error = start(&format!("[[plugin]]\nname = \"present\"\n\n{SETTINGS}"))
                .expect_err("the installed package declares no settings");
            assert!(
                format!("{error:#}").contains("does not expose install-time config schema"),
                "{error:#}"
            );
        });
    }
}
