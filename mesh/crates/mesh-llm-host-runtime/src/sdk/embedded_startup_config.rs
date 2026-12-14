use std::io::Write;

use anyhow::{Context, Result, ensure};
use mesh_llm_config::NativeRuntimeConfig;
use tempfile::NamedTempFile;

use super::{EmbeddedMeshMemoryConfig, EmbeddedMeshNodeConfig, embedded_logging};
use crate::plugin;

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

fn prepare_isolated_config(config: &mut EmbeddedMeshNodeConfig) -> Result<Option<NamedTempFile>> {
    if config.storage.config_path.is_some() || !config.storage.isolated_config {
        return Ok(None);
    }
    let mut file = NamedTempFile::new().context("create isolated embedded mesh config")?;
    file.write_all(
        b"[[plugin]]\nname = \"telemetry\"\nenabled = false\n\n[[plugin]]\nname = \"blobstore\"\nenabled = false\n",
    )
    .context("write isolated embedded mesh config")?;
    config.storage.config_path = Some(file.path().to_path_buf());
    Ok(Some(file))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::EmbeddedMeshConfigDocument;

    #[test]
    fn in_memory_startup_validates_typed_overrides_before_launch() {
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
}
