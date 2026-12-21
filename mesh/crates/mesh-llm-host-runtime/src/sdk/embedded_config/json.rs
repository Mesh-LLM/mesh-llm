use std::time::Instant;

use anyhow::{Context, Result, ensure};
use mesh_llm_config::{ConfigValueSource, MeshConfig};
use serde_json::{Map, Value};

use super::{
    EmbeddedMeshConfigDocument, EmbeddedMeshMemoryConfig, EmbeddedMeshNodeBuilder,
    EmbeddedMeshNodeConfig,
};

impl EmbeddedMeshConfigDocument {
    /// Reads the complete native startup options and optional `mesh` settings.
    /// Omitted settings use the Rust defaults and an empty in-memory config.
    pub fn from_json(raw: &str) -> Result<Self> {
        let mut input: Map<String, Value> = serde_json::from_str(raw)
            .map_err(|error| anyhow::anyhow!("invalid SDK configuration: {error}"))?;
        let mesh = input.remove("mesh");
        let node: EmbeddedMeshNodeConfig =
            serde_path_to_error::deserialize(Value::Object(input))
                .map_err(|error| anyhow::anyhow!("invalid SDK startup options: {error}"))?;
        validate_startup_options(&node)?;

        let memory = match mesh {
            Some(mesh) => {
                ensure!(
                    node.storage.config_path.is_none(),
                    "cannot combine mesh with storage.config_path"
                );
                Some(parse_mesh(mesh)?)
            }
            None if node.storage.config_path.is_some() || !node.storage.isolated_config => None,
            None => Some(EmbeddedMeshMemoryConfig::default()),
        };
        Ok(Self {
            builder: EmbeddedMeshNodeBuilder::from_config(node),
            memory,
        })
    }
}

fn validate_startup_options(node: &EmbeddedMeshNodeConfig) -> Result<()> {
    ensure!(node.http.api_port != 0, "http.api_port must be nonzero");
    ensure!(
        node.http.console_port != 0,
        "http.console_port must be nonzero"
    );
    ensure!(
        !node.startup_timeout.is_zero()
            && Instant::now().checked_add(node.startup_timeout).is_some(),
        "startup_timeout must be a nonzero, representable timeout"
    );
    Ok(())
}

fn parse_mesh(mesh: Value) -> Result<EmbeddedMeshMemoryConfig> {
    ensure!(mesh.is_object(), "mesh configuration must be an object");
    let raw_toml = mesh
        .get("plugin")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .map(plugin_key_layout)
        .transpose()?;
    let has_lifecycle_log_parser = mesh
        .get("runtime")
        .and_then(|runtime| runtime.get("lifecycle_log_parser"))
        .is_some_and(|value| !value.is_null());
    let mut mesh: MeshConfig = serde_path_to_error::deserialize(mesh)
        .map_err(|error| anyhow::anyhow!("invalid configuration at mesh.{error}"))?;
    if has_lifecycle_log_parser {
        mesh.runtime.lifecycle_log_parser_source = ConfigValueSource::Config;
    }
    Ok(EmbeddedMeshMemoryConfig { mesh, raw_toml })
}

fn plugin_key_layout(entries: &[Value]) -> Result<Box<str>> {
    // The host's misplaced-key diagnostics use names and key positions. Keep
    // those while the typed decoder handles values, including JSON nulls.
    let mut layout = Vec::new();
    for entry in entries.iter().filter_map(Value::as_object) {
        let mut keys = table_keys(entry);
        if let Some(name) = entry.get("name").and_then(Value::as_str) {
            keys.insert("name".into(), toml::Value::from(name));
        }
        if let Some(startup) = entry.get("startup").and_then(Value::as_object) {
            keys.insert("startup".into(), toml::Value::Table(table_keys(startup)));
        }
        layout.push(toml::Value::Table(keys));
    }
    let document = toml::Table::from_iter([("plugin".to_owned(), toml::Value::Array(layout))]);
    Ok(toml::to_string(&document)
        .context("preserving mesh.plugin keys")?
        .into_boxed_str())
}

fn table_keys(object: &Map<String, Value>) -> toml::Table {
    object
        .keys()
        .map(|name| (name.clone(), toml::Value::Boolean(false)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::EmbeddedMeshConfigDocument;

    #[test]
    fn sdk_json_config_reports_fields_with_invalid_types() {
        for (raw, field) in [
            (r#"{"http":{"api_port":"bad"}}"#, "http.api_port"),
            (
                r#"{"mesh":{"gpu":{"parallel":"bad"}}}"#,
                "mesh.gpu.parallel",
            ),
        ] {
            let error = EmbeddedMeshConfigDocument::from_json(raw).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
        }
    }
}
