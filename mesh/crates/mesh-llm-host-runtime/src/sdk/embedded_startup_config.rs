use std::io::Write;

use anyhow::{Context, Result, ensure};
use mesh_llm_config::{ConfigEditor, NativeRuntimeConfig};
use tempfile::NamedTempFile;

use super::{EmbeddedMeshMemoryConfig, EmbeddedMeshNodeConfig, embedded_logging};
use crate::plugin;

const ISOLATED_DISABLED_PLUGINS: [&str; 2] = ["telemetry", plugin::BLOBSTORE_PLUGIN_ID];

pub(super) enum PreparedConfig {
    Snapshot(NamedTempFile),
    InMemory(Box<plugin::MeshConfig>),
}

impl PreparedConfig {
    pub(super) fn new(config: &mut EmbeddedMeshNodeConfig) -> Result<Self> {
        if let Some(memory) = config.storage.mesh_config.take() {
            ensure!(
                config.storage.config_path.is_none(),
                "cannot combine in-memory Mesh configuration with config_path"
            );
            let EmbeddedMeshMemoryConfig { mut mesh, raw_toml } = *memory;
            if config.storage.isolated_config {
                mesh = apply_isolated_plugin_defaults(mesh)?;
            }
            if let Some(state_dir) = config.storage.state_dir.take() {
                mesh.source_directory.get_or_insert(state_dir.clone());
                mesh.logging.application_state_root.get_or_insert(state_dir);
            }
            mesh_llm_config::apply_env_overrides(&mut mesh)?;
            plugin::validate_config_with_plugin_command_manifests(&mesh, raw_toml.as_deref())?;
            return Ok(Self::InMemory(Box::new(mesh)));
        }

        let _isolated = prepare_isolated_config(config)?;
        let snapshot =
            embedded_logging::snapshot_validated_config(config.storage.config_path.as_deref())?;
        config.storage.config_path = Some(snapshot.path().to_path_buf());
        Ok(Self::Snapshot(snapshot))
    }

    pub(super) fn native_runtime_config(&self) -> Result<NativeRuntimeConfig> {
        match self {
            Self::Snapshot(snapshot) => {
                plugin::load_config(Some(snapshot.path())).map(|mesh| mesh.runtime.native_runtime)
            }
            Self::InMemory(config) => Ok(config.runtime.native_runtime.clone()),
        }
    }
}

fn apply_isolated_plugin_defaults(mesh: plugin::MeshConfig) -> Result<plugin::MeshConfig> {
    let mut editor = ConfigEditor::new(mesh);
    for name in ISOLATED_DISABLED_PLUGINS {
        if !editor
            .config()
            .plugins
            .iter()
            .any(|entry| entry.name == name)
        {
            editor.disable_plugin(name)?;
        }
    }
    Ok(editor.into_config())
}

fn prepare_isolated_config(config: &mut EmbeddedMeshNodeConfig) -> Result<Option<NamedTempFile>> {
    if config.storage.config_path.is_some() || !config.storage.isolated_config {
        return Ok(None);
    }
    let mut file = NamedTempFile::new().context("create isolated embedded mesh config")?;
    for name in ISOLATED_DISABLED_PLUGINS {
        writeln!(file, "[[plugin]]\nname = \"{name}\"\nenabled = false\n")
            .context("write isolated embedded mesh config")?;
    }
    config.storage.config_path = Some(file.path().to_path_buf());
    Ok(Some(file))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::EmbeddedMeshConfigDocument;

    fn in_isolated_env(test: &str) -> bool {
        mesh_llm_config::env_override_in_child_for_test(
            test,
            mesh_llm_config::MESH_LLM_NO_UPDATE_CHECK_ENV,
            "1",
        )
    }

    #[test]
    fn in_memory_startup_validates_typed_overrides_before_launch() {
        if !in_isolated_env(concat!(
            module_path!(),
            "::in_memory_startup_validates_typed_overrides_before_launch"
        )) {
            return;
        }
        let mut document = EmbeddedMeshConfigDocument::from_toml("[gpu]\nparallel = 0").unwrap();
        document.mesh_mut().gpu.parallel = Some(2);
        let mut config = document.clone().into_builder().build();
        let Ok(PreparedConfig::InMemory(prepared)) = PreparedConfig::new(&mut config) else {
            panic!("the typed override should validate without creating a snapshot");
        };
        assert!(config.storage.config_path.is_none());
        assert_eq!(prepared.gpu.parallel, Some(2));

        document.mesh_mut().gpu.parallel = Some(0);
        let mut config = document.into_builder().build();
        let error = PreparedConfig::new(&mut config)
            .err()
            .expect("zero parallelism is invalid");
        assert!(error.to_string().contains("gpu.parallel"), "{error}");
    }

    #[test]
    fn sdk_json_config_preserves_plugin_layout_validation() {
        if !in_isolated_env(concat!(
            module_path!(),
            "::sdk_json_config_preserves_plugin_layout_validation"
        )) {
            return;
        }
        let valid = r#"{"mesh":{"plugin":[{"name":"telemetry","enabled":null}]}}"#;
        let mut config = EmbeddedMeshConfigDocument::from_json(valid)
            .unwrap()
            .into_builder()
            .build();
        assert!(matches!(
            PreparedConfig::new(&mut config),
            Ok(PreparedConfig::InMemory(_))
        ));

        let misplaced = r#"{"mesh":{"plugin":[{"name":"telemetry","typo":null}]}}"#;
        let mut config = EmbeddedMeshConfigDocument::from_json(misplaced)
            .unwrap()
            .into_builder()
            .build();
        let error = PreparedConfig::new(&mut config)
            .err()
            .expect("reject misplaced plugin option");
        assert!(error.to_string().contains("plugin[0].typo"), "{error}");
    }

    #[test]
    fn startup_ignores_imported_plugin_keys_after_removing_the_rows() {
        if !in_isolated_env(concat!(
            module_path!(),
            "::startup_ignores_imported_plugin_keys_after_removing_the_rows"
        )) {
            return;
        }
        let toml = "[[plugin]]\nname = 'example'\nlimit = 4";
        let json = r#"{"mesh":{"plugin":[{"name":"example","limit":4}]}}"#;
        for mut document in [
            EmbeddedMeshConfigDocument::from_toml(toml).unwrap(),
            EmbeddedMeshConfigDocument::from_json(json).unwrap(),
        ] {
            document.mesh_mut().plugins.clear();
            let mut config = document.into_builder().isolated_config(false).build();
            let Ok(PreparedConfig::InMemory(prepared)) = PreparedConfig::new(&mut config) else {
                panic!("startup should validate the effective plugin list");
            };
            assert!(prepared.plugins.is_empty());
        }

        let mut document = EmbeddedMeshConfigDocument::from_json(json).unwrap();
        document
            .edit_mesh(|editor| {
                editor.disable_plugin("example")?;
                Ok(())
            })
            .unwrap();
        let mut config = document.into_builder().isolated_config(false).build();
        let Ok(PreparedConfig::InMemory(prepared)) = PreparedConfig::new(&mut config) else {
            panic!("startup should accept the typed plugin edit");
        };
        assert_eq!(prepared.plugins[0].enabled, Some(false));
    }

    #[test]
    fn in_memory_startup_applies_isolation_defaults_to_missing_plugins() {
        if !in_isolated_env(concat!(
            module_path!(),
            "::in_memory_startup_applies_isolation_defaults_to_missing_plugins"
        )) {
            return;
        }
        for (mut document, explicit_enabled, isolated) in [
            (EmbeddedMeshConfigDocument::default(), None, true),
            (
                EmbeddedMeshConfigDocument::from_json("{}").unwrap(),
                Some(true),
                true,
            ),
            (EmbeddedMeshConfigDocument::default(), None, false),
        ] {
            if let Some(enabled) = explicit_enabled {
                document
                    .edit_mesh(|mesh| {
                        mesh.upsert_plugin(plugin::BLOBSTORE_PLUGIN_ID)?
                            .enabled(enabled);
                        Ok(())
                    })
                    .unwrap();
            }
            let mut config = document.into_builder().isolated_config(isolated).build();
            let Ok(PreparedConfig::InMemory(prepared)) = PreparedConfig::new(&mut config) else {
                panic!("prepare an in-memory configuration");
            };
            let enabled = |name| {
                prepared
                    .plugins
                    .iter()
                    .find(|entry| entry.name == name)
                    .and_then(|entry| entry.enabled)
            };
            assert_eq!(enabled("telemetry"), isolated.then_some(false));
            assert_eq!(
                enabled(plugin::BLOBSTORE_PLUGIN_ID),
                explicit_enabled.or(isolated.then_some(false))
            );
        }
    }
}
