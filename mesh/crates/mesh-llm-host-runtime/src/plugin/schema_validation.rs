use mesh_llm_config::{
    MeshConfig, PluginConditionOperator, PluginConditionValue, PluginConditionalDisable,
    PluginConfigSchema, PluginConflictRule, PluginControlAvailability,
    PluginControlAvailabilitySource, PluginControlBehavior, PluginControlCondition,
    PluginDisabledWritePolicy, PluginNumericControl, PluginObjectPropertySchema,
    PluginOptionsSource, PluginSchemaAvailability, PluginSettingConstraint, PluginSettingSchema,
    PluginTextFormat, PluginValueKind, PluginValueSchema,
};
use mesh_llm_plugin_manager::{
    InstalledPluginConditionOperator, InstalledPluginConditionValue,
    InstalledPluginConditionalDisable, InstalledPluginConfigSchema, InstalledPluginConflictRule,
    InstalledPluginConstraint, InstalledPluginControlAvailability,
    InstalledPluginControlAvailabilitySource, InstalledPluginControlBehavior,
    InstalledPluginControlCondition, InstalledPluginDisabledWritePolicy,
    InstalledPluginManifestMetadata, InstalledPluginMetadata, InstalledPluginObjectProperty,
    InstalledPluginOptionsSource, InstalledPluginTextFormat, InstalledPluginValueKind,
    InstalledPluginValueSchema, PluginStore, default_store_root,
    load_package_manifest_from_command,
};
use std::path::Path;

pub(crate) fn strict_plugin_schema_availability_for_config(
    config: &MeshConfig,
    plugin_name: &str,
) -> PluginSchemaAvailability {
    let store_root = default_store_root().ok();
    strict_plugin_schema_availability_for_config_with_store_root(
        store_root.as_deref(),
        config,
        plugin_name,
    )
}

pub(crate) fn strict_plugin_schema_availability_for_config_with_store_root(
    store_root: Option<&Path>,
    config: &MeshConfig,
    plugin_name: &str,
) -> PluginSchemaAvailability {
    if plugin_name == super::PROOF_OF_WORK_PLUGIN_ID {
        return super::proof_of_work::config_schema();
    }
    let entry = config
        .plugins
        .iter()
        .find(|entry| entry.name == plugin_name);
    let command = entry
        .and_then(|entry| entry.command.as_deref())
        .map(str::trim)
        .filter(|command| !command.is_empty());

    // Mirror installed.rs: ignore PluginStore metadata when `command` selects a
    // different executable path than the store's installed copy.
    if let Some(root) = store_root
        && let Ok(Some(metadata)) = PluginStore::new(root).load_optional(plugin_name)
        && command.is_none_or(|command| Path::new(command) == metadata.executable_path())
    {
        return plugin_schema_from_metadata(&metadata);
    }

    let (Some(entry), Some(command)) = (entry, command) else {
        return PluginSchemaAvailability::NotInstalled;
    };
    if entry.enabled == Some(false) || entry.settings.is_empty() || !entry.args.is_empty() {
        return PluginSchemaAvailability::NotInstalled;
    }

    load_package_manifest_from_command(command)
        .map(|manifest| plugin_schema_from_manifest_for_plugin(&manifest, Some(plugin_name)))
        .unwrap_or(PluginSchemaAvailability::CommandProbeFailed)
}

pub(crate) fn strict_plugin_schema_availability(plugin_name: &str) -> PluginSchemaAvailability {
    if plugin_name == super::PROOF_OF_WORK_PLUGIN_ID {
        return super::proof_of_work::config_schema();
    }
    let Ok(root) = default_store_root() else {
        return PluginSchemaAvailability::NotInstalled;
    };
    plugin_schema_availability_from_store_root(&root, plugin_name)
}

pub(crate) fn plugin_schema_availability_from_store_root(
    root: &Path,
    plugin_name: &str,
) -> PluginSchemaAvailability {
    let store = PluginStore::new(root);
    let Ok(metadata) = store.load_optional(plugin_name) else {
        return PluginSchemaAvailability::NotInstalled;
    };
    let Some(metadata) = metadata else {
        return PluginSchemaAvailability::NotInstalled;
    };
    plugin_schema_from_metadata(&metadata)
}

fn plugin_schema_from_metadata(metadata: &InstalledPluginMetadata) -> PluginSchemaAvailability {
    let Some(manifest) = metadata.manifest.as_ref() else {
        return PluginSchemaAvailability::MissingSchema;
    };
    plugin_schema_from_manifest_for_plugin(manifest, None)
}

fn plugin_schema_from_manifest_for_plugin(
    manifest: &InstalledPluginManifestMetadata,
    expected_plugin_name: Option<&str>,
) -> PluginSchemaAvailability {
    let Some(schema) = manifest.config_schema.as_ref() else {
        return PluginSchemaAvailability::MissingSchema;
    };

    if expected_plugin_name.is_some_and(|expected| schema.plugin_name != expected) {
        return PluginSchemaAvailability::MissingSchema;
    }

    if schema.schema_version != mesh_llm_config::SUPPORTED_PLUGIN_CONFIG_SCHEMA_VERSION {
        return PluginSchemaAvailability::UnsupportedVersion {
            version: schema.schema_version,
        };
    }

    PluginSchemaAvailability::Available(plugin_schema_from_installed(schema))
}

fn plugin_schema_from_installed(schema: &InstalledPluginConfigSchema) -> PluginConfigSchema {
    PluginConfigSchema {
        plugin_name: schema.plugin_name.clone(),
        schema_version: schema.schema_version,
        allow_unvalidated_config: schema.allow_unvalidated_config,
        settings: schema
            .settings
            .iter()
            .map(|setting| PluginSettingSchema {
                key: setting.key.clone(),
                value_schema: plugin_value_schema_from_installed(&setting.value_schema),
                required: setting.required,
                default_json: setting.default_json.clone(),
                constraints: setting
                    .constraints
                    .iter()
                    .map(plugin_constraint_from_installed)
                    .collect(),
                description: setting.description.clone(),
                control_behavior: setting
                    .control_behavior
                    .as_ref()
                    .map(plugin_control_behavior_from_installed),
            })
            .collect(),
    }
}

fn plugin_control_behavior_from_installed(
    behavior: &InstalledPluginControlBehavior,
) -> PluginControlBehavior {
    PluginControlBehavior {
        numeric: behavior
            .numeric
            .as_ref()
            .map(|numeric| PluginNumericControl {
                min: numeric.min,
                max: numeric.max,
                step: numeric.step,
                soft_min: numeric.soft_min,
                soft_max: numeric.soft_max,
                unit: numeric.unit.clone(),
            }),
        text_format: behavior.text_format.map(plugin_text_format_from_installed),
        options_source: behavior
            .options_source
            .map(plugin_options_source_from_installed),
        availability: behavior
            .availability
            .as_ref()
            .map(plugin_availability_from_installed),
        enable_when: behavior
            .enable_when
            .iter()
            .map(plugin_condition_from_installed)
            .collect(),
        disable_when: behavior
            .disable_when
            .iter()
            .map(plugin_disable_from_installed)
            .collect(),
        conflicts: behavior
            .conflicts
            .iter()
            .map(plugin_conflict_from_installed)
            .collect(),
        write_policy: behavior
            .write_policy
            .map(plugin_write_policy_from_installed),
    }
}

fn plugin_value_schema_from_installed(schema: &InstalledPluginValueSchema) -> PluginValueSchema {
    PluginValueSchema {
        kind: match schema.kind {
            InstalledPluginValueKind::Boolean => PluginValueKind::Boolean,
            InstalledPluginValueKind::Integer => PluginValueKind::Integer,
            InstalledPluginValueKind::Float => PluginValueKind::Float,
            InstalledPluginValueKind::String => PluginValueKind::String,
            InstalledPluginValueKind::Path => PluginValueKind::Path,
            InstalledPluginValueKind::Url => PluginValueKind::Url,
            InstalledPluginValueKind::Enum => PluginValueKind::Enum,
            InstalledPluginValueKind::Array => PluginValueKind::Array,
            InstalledPluginValueKind::Object => PluginValueKind::Object,
        },
        enum_values: schema.enum_values.clone(),
        items: schema
            .items
            .as_deref()
            .map(plugin_value_schema_from_installed)
            .map(Box::new),
        object_properties: schema
            .object_properties
            .iter()
            .map(plugin_object_property_from_installed)
            .collect(),
        allow_additional_properties: schema.allow_additional_properties,
    }
}

fn plugin_object_property_from_installed(
    property: &InstalledPluginObjectProperty,
) -> PluginObjectPropertySchema {
    PluginObjectPropertySchema {
        key: property.key.clone(),
        value_schema: plugin_value_schema_from_installed(&property.value_schema),
        required: property.required,
        description: property.description.clone(),
    }
}

fn plugin_text_format_from_installed(format: InstalledPluginTextFormat) -> PluginTextFormat {
    match format {
        InstalledPluginTextFormat::Plain => PluginTextFormat::Plain,
        InstalledPluginTextFormat::Path => PluginTextFormat::Path,
        InstalledPluginTextFormat::Url => PluginTextFormat::Url,
        InstalledPluginTextFormat::SocketAddr => PluginTextFormat::SocketAddr,
        InstalledPluginTextFormat::Semver => PluginTextFormat::Semver,
        InstalledPluginTextFormat::Ed25519Key => PluginTextFormat::Ed25519Key,
        InstalledPluginTextFormat::CsvPositiveInts => PluginTextFormat::CsvPositiveInts,
    }
}

fn plugin_options_source_from_installed(
    source: InstalledPluginOptionsSource,
) -> PluginOptionsSource {
    match source {
        InstalledPluginOptionsSource::Static => PluginOptionsSource::Static,
        InstalledPluginOptionsSource::RuntimeGpus => PluginOptionsSource::RuntimeGpus,
        InstalledPluginOptionsSource::RuntimeNativeBackends => {
            PluginOptionsSource::RuntimeNativeBackends
        }
        InstalledPluginOptionsSource::RuntimeLocalModels => PluginOptionsSource::RuntimeLocalModels,
        InstalledPluginOptionsSource::RuntimeInstalledPlugins => {
            PluginOptionsSource::RuntimeInstalledPlugins
        }
        InstalledPluginOptionsSource::RuntimeMeshPeers => PluginOptionsSource::RuntimeMeshPeers,
    }
}

fn plugin_availability_from_installed(
    availability: &InstalledPluginControlAvailability,
) -> PluginControlAvailability {
    PluginControlAvailability {
        enabled: availability.enabled,
        reason: availability.reason.clone(),
        note: availability.note.clone(),
        source: match availability.source {
            InstalledPluginControlAvailabilitySource::Static => {
                PluginControlAvailabilitySource::Static
            }
            InstalledPluginControlAvailabilitySource::Runtime => {
                PluginControlAvailabilitySource::Runtime
            }
            InstalledPluginControlAvailabilitySource::Dependency => {
                PluginControlAvailabilitySource::Dependency
            }
            InstalledPluginControlAvailabilitySource::Conflict => {
                PluginControlAvailabilitySource::Conflict
            }
        },
    }
}

fn plugin_condition_from_installed(
    condition: &InstalledPluginControlCondition,
) -> PluginControlCondition {
    PluginControlCondition {
        key: condition.key.clone(),
        operator: match condition.operator {
            InstalledPluginConditionOperator::Equals => PluginConditionOperator::Equals,
            InstalledPluginConditionOperator::NotEquals => PluginConditionOperator::NotEquals,
            InstalledPluginConditionOperator::In => PluginConditionOperator::In,
            InstalledPluginConditionOperator::NotIn => PluginConditionOperator::NotIn,
            InstalledPluginConditionOperator::Present => PluginConditionOperator::Present,
            InstalledPluginConditionOperator::Absent => PluginConditionOperator::Absent,
            InstalledPluginConditionOperator::Truthy => PluginConditionOperator::Truthy,
            InstalledPluginConditionOperator::Falsy => PluginConditionOperator::Falsy,
            InstalledPluginConditionOperator::Range => PluginConditionOperator::Range,
        },
        values: condition
            .values
            .iter()
            .map(|value| match value {
                InstalledPluginConditionValue::Bool(value) => PluginConditionValue::Bool(*value),
                InstalledPluginConditionValue::Integer(value) => {
                    PluginConditionValue::Integer(*value)
                }
                InstalledPluginConditionValue::Float(value) => PluginConditionValue::Float(*value),
                InstalledPluginConditionValue::String(value) => {
                    PluginConditionValue::String(value.clone())
                }
            })
            .collect(),
    }
}

fn plugin_disable_from_installed(
    disable: &InstalledPluginConditionalDisable,
) -> PluginConditionalDisable {
    PluginConditionalDisable {
        condition: plugin_condition_from_installed(&disable.condition),
        reason: disable.reason.clone(),
        note: disable.note.clone(),
        write_policy: plugin_write_policy_from_installed(disable.write_policy),
    }
}

fn plugin_conflict_from_installed(conflict: &InstalledPluginConflictRule) -> PluginConflictRule {
    PluginConflictRule {
        group: conflict.group.clone(),
        condition: plugin_condition_from_installed(&conflict.condition),
        reason: conflict.reason.clone(),
        preferred_key: conflict.preferred_key.clone(),
    }
}

fn plugin_write_policy_from_installed(
    policy: InstalledPluginDisabledWritePolicy,
) -> PluginDisabledWritePolicy {
    match policy {
        InstalledPluginDisabledWritePolicy::PreserveExisting => {
            PluginDisabledWritePolicy::PreserveExisting
        }
        InstalledPluginDisabledWritePolicy::OmitWhenDisabled => {
            PluginDisabledWritePolicy::OmitWhenDisabled
        }
        InstalledPluginDisabledWritePolicy::RejectWhenDisabled => {
            PluginDisabledWritePolicy::RejectWhenDisabled
        }
    }
}

fn plugin_constraint_from_installed(
    constraint: &InstalledPluginConstraint,
) -> PluginSettingConstraint {
    match constraint {
        InstalledPluginConstraint::NonEmpty => PluginSettingConstraint::NonEmpty,
        InstalledPluginConstraint::Positive => PluginSettingConstraint::Positive,
        InstalledPluginConstraint::Range { min, max } => PluginSettingConstraint::Range {
            min: min.clone(),
            max: max.clone(),
        },
        InstalledPluginConstraint::AllowedValues { values } => {
            PluginSettingConstraint::AllowedValues {
                values: values.clone(),
            }
        }
        InstalledPluginConstraint::Requires { key } => {
            PluginSettingConstraint::Requires { key: key.clone() }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_llm_plugin_manager::{
        InstalledPluginApplyMode, InstalledPluginManifestMetadata, InstalledPluginNumericControl,
        InstalledPluginRestartScope, InstalledPluginSettingSchema, InstalledPluginTextFormat,
        InstalledPluginVisibility,
    };
    use std::path::PathBuf;

    #[test]
    fn installed_schema_conversion_preserves_path_url_and_control_metadata() {
        let metadata = InstalledPluginMetadata {
            name: "blackboard".to_string(),
            source_repository: "https://github.com/mesh-llm/blackboard".to_string(),
            installed_version: "v1.0.0".to_string(),
            target_triple: "aarch64-apple-darwin".to_string(),
            downloaded_asset_name: "blackboard.tar.gz".to_string(),
            install_path: PathBuf::from("/tmp/blackboard"),
            enabled: true,
            default_managed: false,
            host_compatibility: None,
            allowed_surfaces: None,

            manifest: Some(InstalledPluginManifestMetadata {
                openai_exchange_hook: None,
                config_schema: Some(InstalledPluginConfigSchema {
                    plugin_name: "blackboard".to_string(),
                    schema_version: mesh_llm_config::SUPPORTED_PLUGIN_CONFIG_SCHEMA_VERSION,
                    allow_unvalidated_config: true,
                    settings: vec![
                        InstalledPluginSettingSchema {
                            key: "projector_path".to_string(),
                            value_schema: InstalledPluginValueSchema {
                                kind: InstalledPluginValueKind::Path,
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
                            control_behavior: Some(InstalledPluginControlBehavior {
                                numeric: Some(InstalledPluginNumericControl {
                                    min: Some(1.0),
                                    max: Some(2.0),
                                    step: Some(1.0),
                                    soft_min: None,
                                    soft_max: None,
                                    unit: Some("files".to_string()),
                                }),
                                text_format: Some(InstalledPluginTextFormat::Path),
                                options_source: Some(
                                    InstalledPluginOptionsSource::RuntimeInstalledPlugins,
                                ),
                                availability: Some(InstalledPluginControlAvailability {
                                    enabled: false,
                                    reason: Some("Waiting for discovery".to_string()),
                                    note: None,
                                    source: InstalledPluginControlAvailabilitySource::Runtime,
                                }),
                                enable_when: vec![InstalledPluginControlCondition {
                                    key: "mode".to_string(),
                                    operator: InstalledPluginConditionOperator::Present,
                                    values: Vec::new(),
                                }],
                                disable_when: Vec::new(),
                                conflicts: Vec::new(),
                                write_policy: Some(
                                    InstalledPluginDisabledWritePolicy::PreserveExisting,
                                ),
                            }),
                        },
                        InstalledPluginSettingSchema {
                            key: "endpoint_url".to_string(),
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
                        },
                    ],
                }),
                web_ui: None,
                operation_bindings: Vec::new(),
                peer_blocks: false,
            }),
            last_protocol_version: None,
            last_status: None,
            last_error: None,
            verified_sha256: None,
        };

        let PluginSchemaAvailability::Available(schema) = plugin_schema_from_metadata(&metadata)
        else {
            panic!("schema should be available");
        };

        assert!(schema.allow_unvalidated_config);
        assert_eq!(schema.settings[0].value_schema.kind, PluginValueKind::Path);
        assert_eq!(schema.settings[1].value_schema.kind, PluginValueKind::Url);
        let control_behavior = schema.settings[0]
            .control_behavior
            .as_ref()
            .expect("control behavior should be preserved");
        assert_eq!(control_behavior.text_format, Some(PluginTextFormat::Path));
        assert_eq!(
            control_behavior.options_source,
            Some(PluginOptionsSource::RuntimeInstalledPlugins)
        );
        assert_eq!(
            control_behavior
                .availability
                .as_ref()
                .map(|availability| availability.enabled),
            Some(false)
        );
        assert_eq!(control_behavior.enable_when.len(), 1);
        assert_eq!(
            control_behavior.write_policy,
            Some(PluginDisabledWritePolicy::PreserveExisting)
        );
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
        let availability = super::strict_plugin_schema_availability_for_config_with_store_root(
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
            |name| {
                super::strict_plugin_schema_availability_for_config_with_store_root(
                    Some(&store_root),
                    &config,
                    name,
                )
            },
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
            |name| {
                super::strict_plugin_schema_availability_for_config_with_store_root(
                    Some(&store_root),
                    &invalid_config,
                    name,
                )
            },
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
                super::strict_plugin_schema_availability_for_config_with_store_root(
                    None, &config, name,
                )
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
            super::strict_plugin_schema_availability_for_config_with_store_root(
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
            super::strict_plugin_schema_availability_for_config_with_store_root(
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
            super::strict_plugin_schema_availability_for_config_with_store_root(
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
            super::strict_plugin_schema_availability_for_config_with_store_root(
                Some(&store_root),
                &disabled_config,
                "sentinel-plugin",
            ),
            PluginSchemaAvailability::NotInstalled
        );
        assert!(!sentinel.exists(), "disabled plugin must not spawn command");

        // Missing config_schema, mismatched plugin_name, and unsupported schema_version.
        let no_schema_manifest = InstalledPluginManifestMetadata {
            openai_exchange_hook: None,
            operation_bindings: Vec::new(),
            peer_blocks: false,
            config_schema: None,
            web_ui: None,
        };
        assert_eq!(
            super::plugin_schema_from_manifest_for_plugin(&no_schema_manifest, Some("p")),
            PluginSchemaAvailability::MissingSchema
        );

        let wrong_name_manifest = InstalledPluginManifestMetadata {
            openai_exchange_hook: None,
            operation_bindings: Vec::new(),
            peer_blocks: false,
            config_schema: Some(InstalledPluginConfigSchema {
                plugin_name: "other-plugin".to_string(),
                schema_version: 1,
                allow_unvalidated_config: false,
                settings: Vec::new(),
            }),
            web_ui: None,
        };
        assert_eq!(
            super::plugin_schema_from_manifest_for_plugin(&wrong_name_manifest, Some("p")),
            PluginSchemaAvailability::MissingSchema
        );

        let future_version_manifest = InstalledPluginManifestMetadata {
            openai_exchange_hook: None,
            operation_bindings: Vec::new(),
            peer_blocks: false,
            config_schema: Some(InstalledPluginConfigSchema {
                plugin_name: "p".to_string(),
                schema_version: 99,
                allow_unvalidated_config: false,
                settings: Vec::new(),
            }),
            web_ui: None,
        };
        assert_eq!(
            super::plugin_schema_from_manifest_for_plugin(&future_version_manifest, Some("p")),
            PluginSchemaAvailability::UnsupportedVersion { version: 99 }
        );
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
