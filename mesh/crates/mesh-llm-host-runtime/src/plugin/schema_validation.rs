use mesh_llm_config::{MeshConfig, PluginSchemaAvailability};
use mesh_llm_plugin_manager::{default_store_root, schema_validation};

pub(crate) fn strict_plugin_schema_availability_for_config(
    config: &MeshConfig,
    plugin_name: &str,
) -> PluginSchemaAvailability {
    schema_validation::with_command_probe(default_store_root().ok().as_deref(), config, plugin_name)
}

pub(crate) fn strict_plugin_schema_availability(plugin_name: &str) -> PluginSchemaAvailability {
    let Ok(root) = default_store_root() else {
        return PluginSchemaAvailability::NotInstalled;
    };
    schema_validation::from_store(&root, plugin_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use mesh_llm_plugin_manager::{
        InstalledPluginApplyMode, InstalledPluginConfigSchema, InstalledPluginManifestMetadata,
        InstalledPluginMetadata, InstalledPluginRestartScope, InstalledPluginSettingSchema,
        InstalledPluginValueKind, InstalledPluginValueSchema, InstalledPluginVisibility,
        PluginStore,
    };

    #[test]
    fn failed_command_probe_is_distinct_from_an_absent_plugin() {
        let dir = tempfile::tempdir().unwrap();
        let mut config: MeshConfig =
            toml::from_str("[[plugin]]\nname = 'test-plugin'\n[plugin.settings]\nkey = true")
                .unwrap();
        let check = |config: &MeshConfig| {
            schema_validation::with_command_probe(Some(dir.path()), config, "test-plugin")
        };
        assert_eq!(check(&config), PluginSchemaAvailability::NotInstalled);
        config.plugins[0].command = Some(dir.path().join("missing").display().to_string());
        assert_eq!(check(&config), PluginSchemaAvailability::CommandProbeFailed);
        let diagnostics =
            crate::plugin::config::validate_config_diagnostics_with_plugin_command_manifests(
                &config, None,
            );
        assert!(diagnostics.iter().any(|d| d.code
            == mesh_llm_config::ConfigDiagnosticCode::SchemaUnavailable
            && d.message.contains("--print-package-manifest")));
    }

    #[cfg(unix)]
    #[test]
    fn command_plugin_without_store_install_validates_settings_from_package_manifest() {
        use mesh_llm_config::{ConfigDiagnosticCode, ConfigPath};
        use std::os::unix::fs::PermissionsExt;

        let manifest_json = serde_json::to_string(&InstalledPluginManifestMetadata {
            openai_exchange_hook: None,
            operation_bindings: Vec::new(),
            peer_blocks: false,
            config_schema: Some(InstalledPluginConfigSchema {
                plugin_name: "command-only-test-plugin".to_string(),
                schema_version: 1,
                allow_unvalidated_config: false,
                settings: vec![InstalledPluginSettingSchema {
                    key: "url".to_string(),
                    value_schema: InstalledPluginValueSchema {
                        kind: InstalledPluginValueKind::Url,
                        enum_values: Vec::new(),
                        items: None,
                        object_properties: Vec::new(),
                        allow_additional_properties: false,
                    },
                    required: false,
                    default_json: None,
                    constraints: Vec::new(),
                    apply_mode: InstalledPluginApplyMode::DynamicValidationOnly,
                    restart_scope: InstalledPluginRestartScope::PluginProcess,
                    visibility: InstalledPluginVisibility::User,
                    description: None,
                    presentation: None,
                    control_behavior: None,
                }],
            }),
            web_ui: None,
        })
        .expect("serialize manifest");

        let dir = tempfile::tempdir().expect("tempdir");
        let store_root = dir.path().join("store");
        std::fs::create_dir_all(&store_root).expect("create store root");

        let script = dir.path().join("command-only-test-plugin.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\nif [ \"$1\" = \"--print-package-manifest\" ]; then\n  printf '%s' '{}'\n  exit 0\nfi\nexit 1\n",
                manifest_json.replace('\'', "'\\''")
            ),
        )
        .expect("write plugin script");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod plugin script");

        let raw = format!(
            "[[plugin]]\nname = \"command-only-test-plugin\"\ncommand = {:?}\n\n[plugin.settings]\nurl = \"http://127.0.0.1:8000/v1\"\n",
            script.display().to_string()
        );
        let config: MeshConfig = toml::from_str(&raw).expect("config should parse");
        let availability = schema_validation::with_command_probe(
            Some(&store_root),
            &config,
            "command-only-test-plugin",
        );
        let PluginSchemaAvailability::Available(schema) = availability else {
            panic!("expected schema from command manifest, got {availability:?}");
        };
        assert_eq!(schema.plugin_name, "command-only-test-plugin");

        let diagnostics = mesh_llm_config::validate_config_diagnostics_with_plugin_schemas(
            &config,
            Some(&raw),
            |name| schema_validation::with_command_probe(Some(&store_root), &config, name),
        );
        assert!(
            diagnostics.is_empty(),
            "unexpected diagnostics: {diagnostics:?}"
        );

        let invalid_raw = format!(
            "[[plugin]]\nname = \"command-only-test-plugin\"\ncommand = {:?}\n\n[plugin.settings]\nurl = \"not-a-url\"\n",
            script.display().to_string()
        );
        let invalid_config: MeshConfig =
            toml::from_str(&invalid_raw).expect("invalid config should parse");
        let invalid_diagnostics = mesh_llm_config::validate_config_diagnostics_with_plugin_schemas(
            &invalid_config,
            Some(&invalid_raw),
            |name| schema_validation::with_command_probe(Some(&store_root), &invalid_config, name),
        );
        assert!(
            invalid_diagnostics.iter().any(|d| {
                d.code == ConfigDiagnosticCode::InvalidValue
                    && d.canonical_path.as_ref().map(ConfigPath::render).as_deref()
                        == Some("plugin.command-only-test-plugin.settings.url")
            }),
            "expected url InvalidValue diagnostic, got {invalid_diagnostics:?}"
        );
    }

    #[cfg(windows)]
    #[test]
    #[serial_test::serial]
    fn settings_of_a_plugin_named_without_a_folder_can_come_from_a_batch_file() {
        let folder = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            folder.path().join("mesh-test-npm-plugin.cmd"),
            "@if \"%~1\"==\"--print-package-manifest\" type \"%~dp0manifest.json\"\r\n",
        )
        .expect("write batch file");
        std::fs::write(
            folder.path().join("manifest.json"),
            r#"{"config_schema":{"plugin_name":"demo","schema_version":1,"allow_unvalidated_config":true}}"#,
        )
        .expect("write manifest");
        let raw = "[[plugin]]\nname = \"demo\"\ncommand = \"mesh-test-npm-plugin\"\n\n[plugin.settings]\nurl = \"http://127.0.0.1:8000/v1\"\n";
        let config: MeshConfig = toml::from_str(raw).expect("config should parse");
        let path = format!(
            "{};{}",
            folder.path().display(),
            std::env::var("PATH").unwrap()
        );
        mesh_llm_config::with_env_override_for_test("PATH", &path, || {
            mesh_llm_config::validate_config_with_plugin_schemas(&config, Some(raw), |name| {
                schema_validation::with_command_probe(None, &config, name)
            })
        })
        .expect("the plugin gives its manifest, so its settings are accepted");
    }

    #[cfg(unix)]
    #[test]
    fn command_manifest_probe_respects_store_override_args_empty_settings_and_schema_checks() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let store_root = dir.path().join("store");
        let store = PluginStore::new(&store_root);

        // Same-name store install with a different executable path is overridden by `command`.
        let shadowed_install = dir.path().join("store-install");
        std::fs::create_dir_all(&shadowed_install).expect("create store install dir");
        store
            .save(&InstalledPluginMetadata {
                name: "command-only-test-plugin".to_string(),
                source_repository: "https://github.com/mesh-llm/demo".to_string(),
                installed_version: "0.1.0".to_string(),
                target_triple: "x86_64-unknown-linux-gnu".to_string(),
                downloaded_asset_name: "demo.tar.gz".to_string(),
                install_path: shadowed_install,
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
            .expect("save shadowed store metadata");

        let manifest_json = serde_json::to_string(&InstalledPluginManifestMetadata {
            openai_exchange_hook: None,
            operation_bindings: Vec::new(),
            peer_blocks: false,
            config_schema: Some(InstalledPluginConfigSchema {
                plugin_name: "command-only-test-plugin".to_string(),
                schema_version: 1,
                allow_unvalidated_config: false,
                settings: Vec::new(),
            }),
            web_ui: None,
        })
        .expect("serialize manifest");
        let override_script = dir.path().join("override-command.sh");
        std::fs::write(
            &override_script,
            format!(
                "#!/bin/sh\nprintf '%s' '{}'\n",
                manifest_json.replace('\'', "'\\''")
            ),
        )
        .expect("write override script");
        std::fs::set_permissions(&override_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod override script");

        let override_raw = format!(
            "[[plugin]]\nname = \"command-only-test-plugin\"\ncommand = {:?}\n\n[plugin.settings]\nfoo = \"bar\"\n",
            override_script.display().to_string()
        );
        let override_config: MeshConfig = toml::from_str(&override_raw).expect("parse override");
        assert!(matches!(
            schema_validation::with_command_probe(
                Some(&store_root),
                &override_config,
                "command-only-test-plugin",
            ),
            PluginSchemaAvailability::Available(_)
        ));

        // Empty settings, disabled plugins, and non-empty args must not spawn the command.
        let sentinel = dir.path().join("probe-ran");
        let sentinel_script = dir.path().join("sentinel.sh");
        std::fs::write(
            &sentinel_script,
            format!(
                "#!/bin/sh\n: > {:?}\nexit 0\n",
                sentinel.display().to_string()
            ),
        )
        .expect("write sentinel script");
        std::fs::set_permissions(&sentinel_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod sentinel script");

        let empty_settings_config: MeshConfig = toml::from_str(&format!(
            "[[plugin]]\nname = \"sentinel-plugin\"\ncommand = {:?}\n",
            sentinel_script.display().to_string()
        ))
        .expect("parse empty settings");
        assert_eq!(
            schema_validation::with_command_probe(
                Some(&store_root),
                &empty_settings_config,
                "sentinel-plugin",
            ),
            PluginSchemaAvailability::NotInstalled
        );
        assert!(!sentinel.exists(), "empty settings must not spawn command");

        let with_args_config: MeshConfig = toml::from_str(&format!(
            "[[plugin]]\nname = \"sentinel-plugin\"\ncommand = {:?}\nargs = [\"--serve\"]\n\n[plugin.settings]\nurl = \"http://127.0.0.1:8000/v1\"\n",
            sentinel_script.display().to_string()
        ))
        .expect("parse with args");
        assert_eq!(
            schema_validation::with_command_probe(
                Some(&store_root),
                &with_args_config,
                "sentinel-plugin",
            ),
            PluginSchemaAvailability::NotInstalled
        );
        assert!(!sentinel.exists(), "non-empty args must not spawn command");

        let disabled_config: MeshConfig = toml::from_str(&format!(
            "[[plugin]]\nname = \"sentinel-plugin\"\nenabled = false\ncommand = {:?}\n\n[plugin.settings]\nurl = \"http://127.0.0.1:8000/v1\"\n",
            sentinel_script.display().to_string()
        ))
        .expect("parse disabled plugin");
        assert_eq!(
            schema_validation::with_command_probe(
                Some(&store_root),
                &disabled_config,
                "sentinel-plugin",
            ),
            PluginSchemaAvailability::NotInstalled
        );
        assert!(!sentinel.exists(), "disabled plugin must not spawn command");
    }

    #[cfg(unix)]
    #[test]
    fn store_only_validation_does_not_execute_command_plugin() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let sentinel = dir.path().join("store-only-probe-ran");
        let script = dir.path().join("sentinel-plugin.sh");
        std::fs::write(
            &script,
            format!("#!/bin/sh\n: > {:?}\nexit 0\n", sentinel.display()),
        )
        .expect("write sentinel script");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod sentinel script");

        let raw = format!(
            "[[plugin]]\nname = \"store-only-sentinel-plugin\"\ncommand = {:?}\n\n[plugin.settings]\nurl = \"http://127.0.0.1:8000/v1\"\n",
            script.display()
        );
        let config: MeshConfig = toml::from_str(&raw).expect("config should parse");
        let diagnostics = crate::plugin::validate_config_diagnostics_with_installed_plugin_schemas(
            &config,
            Some(&raw),
        );
        assert!(
            !sentinel.exists(),
            "store-only validation must never execute [[plugin]].command"
        );
        assert!(
            !diagnostics.is_empty(),
            "uninstalled command plugin with settings must fail store-only validation"
        );
    }
}
