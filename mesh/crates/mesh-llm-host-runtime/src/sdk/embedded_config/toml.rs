use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use mesh_llm_config::parse_config_toml_structural;
use serde::Deserialize;

use super::{
    EmbeddedMeshConfigDocument, EmbeddedMeshMemoryConfig, EmbeddedMeshNodeBuilder,
    EmbeddedMeshNodeMode,
};

impl EmbeddedMeshConfigDocument {
    /// Parses the SDK options and Mesh tables. Mesh validation runs at startup
    /// after the application has applied its overrides.
    pub fn from_toml(raw: &str) -> Result<Self> {
        let mut mesh = parse_config_toml_structural(raw)?;
        let sdk = match mesh.extra.remove("sdk") {
            Some(value) => value
                .try_into::<SdkOptions>()
                .map_err(|error| anyhow::anyhow!("invalid [sdk] configuration: {error}"))?,
            None => SdkOptions::default(),
        };
        let builder = sdk.into_builder()?;
        Ok(Self {
            builder,
            memory: Some(EmbeddedMeshMemoryConfig {
                mesh,
                raw_toml: Some(raw.into()),
            }),
        })
    }
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct SdkOptions {
    mode: Option<SdkMode>,
    api_port: Option<u16>,
    console_port: Option<u16>,
    startup_timeout_secs: Option<u64>,
    auto_join: Option<bool>,
    publish: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum SdkMode {
    Client,
    ServeOnly,
    Serve,
}

impl SdkOptions {
    fn into_builder(self) -> Result<EmbeddedMeshNodeBuilder> {
        let mut builder = EmbeddedMeshNodeBuilder::default();
        let config = &mut builder.config;
        if let Some(mode) = self.mode {
            config.mode = match mode {
                SdkMode::Client => EmbeddedMeshNodeMode::Client,
                SdkMode::ServeOnly => EmbeddedMeshNodeMode::ServeOnly,
                SdkMode::Serve => EmbeddedMeshNodeMode::Serve,
            };
        }
        if let Some(port) = self.api_port {
            ensure!(port != 0, "sdk.api_port must be nonzero");
            config.http.api_port = port;
        }
        if let Some(port) = self.console_port {
            ensure!(port != 0, "sdk.console_port must be nonzero");
            config.http.console_port = port;
        }
        if let Some(seconds) = self.startup_timeout_secs {
            ensure!(seconds != 0, "sdk.startup_timeout_secs must be nonzero");
            let timeout = Duration::from_secs(seconds);
            ensure!(
                Instant::now().checked_add(timeout).is_some(),
                "sdk.startup_timeout_secs is too large"
            );
            config.startup_timeout = timeout;
        }
        if let Some(auto_join) = self.auto_join {
            config.network.auto_join = auto_join;
        }
        if let Some(publish) = self.publish {
            config.network.publish = publish;
        }
        Ok(builder)
    }
}
