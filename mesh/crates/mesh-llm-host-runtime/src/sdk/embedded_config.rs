use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Duration;

use mesh_llm_config::{ConfigEditor, MeshConfig};

mod json;
mod toml;

/// Smallest mesh protocol generation that makes an originator emit signed bootstrap tokens.
pub const SIGNED_JOIN_TOKEN_MIN_PROTOCOL_VERSION: u32 = 1;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddedMeshNodeMode {
    /// Consume inference without loading or advertising local models.
    Client,
    /// Serve local models without exposing the SDK's client inference handle.
    ServeOnly,
    /// Serve local models and consume inference from the mesh.
    Serve,
}

impl EmbeddedMeshNodeMode {
    pub fn allows_client_inference(&self) -> bool {
        matches!(self, Self::Client | Self::Serve)
    }

    pub fn allows_serving(&self) -> bool {
        matches!(self, Self::ServeOnly | Self::Serve)
    }
}

pub type EmbeddedServeMode = EmbeddedMeshNodeMode;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddedMeshDiscoveryMode {
    #[default]
    Nostr,
    Mdns,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddedMeshLogFormat {
    Pretty,
    #[default]
    Json,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddedTrustPolicy {
    #[default]
    Off,
    PreferOwned,
    RequireOwned,
    Allowlist,
}

impl From<EmbeddedMeshLogFormat> for mesh_llm_events::LogFormat {
    fn from(format: EmbeddedMeshLogFormat) -> Self {
        match format {
            EmbeddedMeshLogFormat::Pretty => Self::Pretty,
            EmbeddedMeshLogFormat::Json => Self::Json,
        }
    }
}

impl From<EmbeddedTrustPolicy> for crate::crypto::TrustPolicy {
    fn from(policy: EmbeddedTrustPolicy) -> Self {
        match policy {
            EmbeddedTrustPolicy::Off => Self::Off,
            EmbeddedTrustPolicy::PreferOwned => Self::PreferOwned,
            EmbeddedTrustPolicy::RequireOwned => Self::RequireOwned,
            EmbeddedTrustPolicy::Allowlist => Self::Allowlist,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddedMeshHttpConfig {
    pub api_port: u16,
    pub console_port: u16,
    pub console_ui: bool,
}

impl Default for EmbeddedMeshHttpConfig {
    fn default() -> Self {
        Self {
            api_port: 9337,
            console_port: 3131,
            console_ui: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddedMeshServingConfig {
    pub models: Vec<String>,
    pub max_vram_gb: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddedMeshNetworkConfig {
    pub join_tokens: Vec<String>,
    pub auto_join: bool,
    pub discovery_mode: EmbeddedMeshDiscoveryMode,
    pub publish: bool,
    pub mesh_name: Option<String>,
    pub region: Option<String>,
    pub node_name: Option<String>,
    pub iroh_relays: Vec<String>,
    pub iroh_relay_auth: BTreeMap<String, String>,
    pub disable_iroh_relays: bool,
    pub nostr_relays: Vec<String>,
    pub bind_ip: Option<IpAddr>,
    pub bind_port: Option<u16>,
    pub listen_all: bool,
    pub enumerate_host: bool,
}

impl Default for EmbeddedMeshNetworkConfig {
    fn default() -> Self {
        Self {
            join_tokens: Vec::new(),
            auto_join: false,
            discovery_mode: EmbeddedMeshDiscoveryMode::Nostr,
            publish: false,
            mesh_name: None,
            region: None,
            node_name: None,
            iroh_relays: Vec::new(),
            iroh_relay_auth: BTreeMap::new(),
            disable_iroh_relays: false,
            nostr_relays: Vec::new(),
            bind_ip: None,
            bind_port: None,
            listen_all: false,
            enumerate_host: true,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddedMeshRequirementsConfig {
    pub require_signed_gossip: bool,
    pub min_node_version: Option<String>,
    pub max_node_version: Option<String>,
    pub min_protocol_version: Option<u32>,
    pub max_protocol_version: Option<u32>,
    pub require_release_attestation: bool,
    pub release_signer_keys: Vec<String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddedMeshAdmissionConfig {
    pub owner_key: Option<PathBuf>,
    pub owner_required: bool,
    pub node_label: Option<String>,
    pub trust_policy: Option<EmbeddedTrustPolicy>,
    pub trusted_owners: Vec<String>,
    pub mesh_requirements: EmbeddedMeshRequirementsConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddedMeshStorageConfig {
    pub config_path: Option<PathBuf>,
    pub isolated_config: bool,
    /// Configuration supplied directly by an embedded application.
    #[serde(skip)]
    pub mesh_config: Option<Box<EmbeddedMeshMemoryConfig>>,
    /// Directory for durable application state when using in-memory configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, Default)]
pub struct EmbeddedMeshMemoryConfig {
    pub(super) mesh: MeshConfig,
    pub(super) raw_toml: Option<Box<str>>,
}

/// Startup options and editable Mesh settings for an embedded node.
#[derive(Clone, Debug)]
pub struct EmbeddedMeshConfigDocument {
    builder: EmbeddedMeshNodeBuilder,
    memory: Option<EmbeddedMeshMemoryConfig>,
}

impl Default for EmbeddedMeshConfigDocument {
    fn default() -> Self {
        Self {
            builder: EmbeddedMeshNodeBuilder::default(),
            memory: Some(EmbeddedMeshMemoryConfig::default()),
        }
    }
}

impl EmbeddedMeshConfigDocument {
    pub fn mesh_mut(&mut self) -> &mut MeshConfig {
        let memory = self.memory.get_or_insert_with(Default::default);
        // The typed configuration becomes authoritative when it can be edited.
        memory.raw_toml = None;
        &mut memory.mesh
    }

    pub fn edit_mesh(
        &mut self,
        edit: impl FnOnce(&mut ConfigEditor) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let mesh = self
            .memory
            .as_ref()
            .map(|memory| memory.mesh.clone())
            .unwrap_or_default();
        let mut editor = ConfigEditor::new(mesh);
        edit(&mut editor)?;
        *self.mesh_mut() = editor.into_config();
        Ok(())
    }

    pub fn into_builder(self) -> EmbeddedMeshNodeBuilder {
        let mut builder = self.builder;
        builder.config.storage.mesh_config = self.memory.map(Box::new);
        builder
    }
}

impl Default for EmbeddedMeshStorageConfig {
    fn default() -> Self {
        Self {
            config_path: None,
            isolated_config: true,
            mesh_config: None,
            state_dir: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddedMeshNodeConfig {
    pub mode: EmbeddedMeshNodeMode,
    pub http: EmbeddedMeshHttpConfig,
    pub serving: EmbeddedMeshServingConfig,
    pub network: EmbeddedMeshNetworkConfig,
    pub admission: EmbeddedMeshAdmissionConfig,
    pub storage: EmbeddedMeshStorageConfig,
    pub log_format: EmbeddedMeshLogFormat,
    pub startup_timeout: Duration,
}

impl Default for EmbeddedMeshNodeConfig {
    fn default() -> Self {
        Self {
            mode: EmbeddedMeshNodeMode::Serve,
            http: EmbeddedMeshHttpConfig::default(),
            serving: EmbeddedMeshServingConfig::default(),
            network: EmbeddedMeshNetworkConfig::default(),
            admission: EmbeddedMeshAdmissionConfig::default(),
            storage: EmbeddedMeshStorageConfig::default(),
            log_format: EmbeddedMeshLogFormat::default(),
            startup_timeout: Duration::from_secs(30),
        }
    }
}

impl EmbeddedMeshNodeConfig {
    pub fn builder() -> EmbeddedMeshNodeBuilder {
        EmbeddedMeshNodeBuilder::default()
    }
}

#[derive(Clone, Debug, Default)]
pub struct EmbeddedMeshNodeBuilder {
    config: EmbeddedMeshNodeConfig,
}

impl EmbeddedMeshNodeBuilder {
    /// Start with the full native configuration without changing its defaults
    /// or the validation performed when the node starts.
    pub fn from_config(config: EmbeddedMeshNodeConfig) -> Self {
        Self { config }
    }

    pub fn node_mode(&self) -> &EmbeddedMeshNodeMode {
        &self.config.mode
    }

    pub fn mode(mut self, mode: EmbeddedMeshNodeMode) -> Self {
        self.config.mode = mode;
        self
    }

    pub fn serve(mut self) -> Self {
        self.config.mode = EmbeddedMeshNodeMode::Serve;
        self
    }

    pub fn serve_only(mut self) -> Self {
        self.config.mode = EmbeddedMeshNodeMode::ServeOnly;
        self
    }

    pub fn client(mut self) -> Self {
        self.config.mode = EmbeddedMeshNodeMode::Client;
        self
    }

    pub fn model(mut self, model_ref: impl Into<String>) -> Self {
        self.config.serving.models.push(model_ref.into());
        self
    }

    pub fn models<I, S>(mut self, model_refs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config.serving.models = model_refs.into_iter().map(Into::into).collect();
        self
    }

    pub fn max_vram_gb(mut self, max_vram_gb: f64) -> Self {
        self.config.serving.max_vram_gb = Some(max_vram_gb);
        self
    }

    pub fn api_port(mut self, port: u16) -> Self {
        self.config.http.api_port = port;
        self
    }

    pub fn console_port(mut self, port: u16) -> Self {
        self.config.http.console_port = port;
        self
    }

    pub fn console_ui(mut self, enabled: bool) -> Self {
        self.config.http.console_ui = enabled;
        self
    }

    pub fn join_token(mut self, token: impl Into<String>) -> Self {
        self.config.network.join_tokens.push(token.into());
        self
    }

    pub fn join_tokens<I, S>(mut self, tokens: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config.network.join_tokens = tokens.into_iter().map(Into::into).collect();
        self
    }

    pub fn auto_join(mut self, enabled: bool) -> Self {
        self.config.network.auto_join = enabled;
        self
    }

    pub fn discovery_mode(mut self, mode: EmbeddedMeshDiscoveryMode) -> Self {
        self.config.network.discovery_mode = mode;
        self
    }

    pub fn publish(mut self, enabled: bool) -> Self {
        self.config.network.publish = enabled;
        self
    }

    pub fn mesh_name(mut self, name: impl Into<String>) -> Self {
        self.config.network.mesh_name = Some(name.into());
        self
    }

    pub fn region(mut self, region: impl Into<String>) -> Self {
        self.config.network.region = Some(region.into());
        self
    }

    pub fn node_name(mut self, name: impl Into<String>) -> Self {
        self.config.network.node_name = Some(name.into());
        self
    }

    pub fn iroh_relay(mut self, url: impl Into<String>) -> Self {
        self.config.network.iroh_relays.push(url.into());
        self
    }

    pub fn iroh_relays<I, S>(mut self, urls: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config.network.iroh_relays = urls.into_iter().map(Into::into).collect();
        self
    }

    pub fn iroh_relay_auth(
        mut self,
        relay_url: impl Into<String>,
        bearer_token: impl Into<String>,
    ) -> Self {
        self.config
            .network
            .iroh_relay_auth
            .insert(relay_url.into(), bearer_token.into());
        self
    }

    pub fn disable_iroh_relays(mut self, disabled: bool) -> Self {
        self.config.network.disable_iroh_relays = disabled;
        self
    }

    pub fn nostr_relay(mut self, url: impl Into<String>) -> Self {
        self.config.network.nostr_relays.push(url.into());
        self
    }

    pub fn nostr_relays<I, S>(mut self, urls: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config.network.nostr_relays = urls.into_iter().map(Into::into).collect();
        self
    }

    pub fn bind_ip(mut self, ip: IpAddr) -> Self {
        self.config.network.bind_ip = Some(ip);
        self
    }

    pub fn bind_port(mut self, port: u16) -> Self {
        self.config.network.bind_port = Some(port);
        self
    }

    pub fn listen_all(mut self, enabled: bool) -> Self {
        self.config.network.listen_all = enabled;
        self
    }

    pub fn enumerate_host(mut self, enabled: bool) -> Self {
        self.config.network.enumerate_host = enabled;
        self
    }

    pub fn owner_key(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.admission.owner_key = Some(path.into());
        self
    }

    pub fn owner_required(mut self, required: bool) -> Self {
        self.config.admission.owner_required = required;
        self
    }

    pub fn node_label(mut self, label: impl Into<String>) -> Self {
        self.config.admission.node_label = Some(label.into());
        self
    }

    pub fn trust_policy(mut self, policy: EmbeddedTrustPolicy) -> Self {
        self.config.admission.trust_policy = Some(policy);
        self
    }

    pub fn trust_owner(mut self, owner_id: impl Into<String>) -> Self {
        self.config.admission.trusted_owners.push(owner_id.into());
        self
    }

    pub fn trust_owners<I, S>(mut self, owner_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config.admission.trusted_owners = owner_ids.into_iter().map(Into::into).collect();
        self
    }

    pub fn min_node_version(mut self, version: impl Into<String>) -> Self {
        self.config.admission.mesh_requirements.min_node_version = Some(version.into());
        self
    }

    pub fn max_node_version(mut self, version: impl Into<String>) -> Self {
        self.config.admission.mesh_requirements.max_node_version = Some(version.into());
        self
    }

    pub fn min_protocol_version(mut self, version: u32) -> Self {
        self.config.admission.mesh_requirements.min_protocol_version = Some(version);
        self
    }

    /// Make mesh originators emit signed bootstrap tokens instead of legacy endpoint tokens.
    pub fn signed_join_tokens(mut self, enabled: bool) -> Self {
        if enabled {
            self.config.admission.mesh_requirements.min_protocol_version = Some(
                self.config
                    .admission
                    .mesh_requirements
                    .min_protocol_version
                    .unwrap_or(SIGNED_JOIN_TOKEN_MIN_PROTOCOL_VERSION)
                    .max(SIGNED_JOIN_TOKEN_MIN_PROTOCOL_VERSION),
            );
        } else if self.config.admission.mesh_requirements.min_protocol_version
            == Some(SIGNED_JOIN_TOKEN_MIN_PROTOCOL_VERSION)
        {
            self.config.admission.mesh_requirements.min_protocol_version = None;
        }
        self
    }

    pub fn max_protocol_version(mut self, version: u32) -> Self {
        self.config.admission.mesh_requirements.max_protocol_version = Some(version);
        self
    }

    pub fn require_release_attestation(mut self, required: bool) -> Self {
        self.config
            .admission
            .mesh_requirements
            .require_release_attestation = required;
        self
    }

    /// Require origin signatures for relayed records in a newly created mesh.
    pub fn require_signed_gossip(mut self, required: bool) -> Self {
        self.config
            .admission
            .mesh_requirements
            .require_signed_gossip = required;
        self
    }

    pub fn release_signer_key(mut self, key: impl Into<String>) -> Self {
        self.config
            .admission
            .mesh_requirements
            .release_signer_keys
            .push(key.into());
        self
    }

    pub fn release_signer_keys<I, S>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config.admission.mesh_requirements.release_signer_keys =
            keys.into_iter().map(Into::into).collect();
        self
    }

    pub fn config_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.storage.config_path = Some(path.into());
        self
    }

    pub fn state_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.storage.state_dir = Some(path.into());
        self
    }

    pub fn isolated_config(mut self, enabled: bool) -> Self {
        self.config.storage.isolated_config = enabled;
        self
    }

    pub fn log_format(mut self, format: EmbeddedMeshLogFormat) -> Self {
        self.config.log_format = format;
        self
    }

    pub fn startup_timeout(mut self, timeout: Duration) -> Self {
        self.config.startup_timeout = timeout;
        self
    }

    pub fn build(self) -> EmbeddedMeshNodeConfig {
        self.config
    }
}

#[derive(Clone, Debug)]
pub struct EmbeddedServeConfig {
    pub mode: EmbeddedMeshNodeMode,
    pub models: Vec<String>,
    pub join: Vec<String>,
    pub auto: bool,
    pub api_port: u16,
    pub console_port: u16,
    pub mesh_name: Option<String>,
    pub max_vram_gb: Option<f64>,
    pub publish: bool,
    pub discovery_mode: EmbeddedMeshDiscoveryMode,
    pub relay: Vec<String>,
    pub relay_auth: BTreeMap<String, String>,
    pub disable_iroh_relays: bool,
    pub nostr_relay: Vec<String>,
    pub region: Option<String>,
    pub node_name: Option<String>,
    pub bind_ip: Option<IpAddr>,
    pub bind_port: Option<u16>,
    pub listen_all: bool,
    pub enumerate_host: bool,
    pub console_ui: bool,
    pub admission: EmbeddedMeshAdmissionConfig,
    pub config_path: Option<PathBuf>,
    pub isolated_config: bool,
    pub log_format: EmbeddedMeshLogFormat,
    pub startup_timeout: Duration,
}

impl Default for EmbeddedServeConfig {
    fn default() -> Self {
        Self {
            mode: EmbeddedMeshNodeMode::Serve,
            models: Vec::new(),
            join: Vec::new(),
            auto: false,
            api_port: 9337,
            console_port: 3131,
            mesh_name: None,
            max_vram_gb: None,
            publish: false,
            discovery_mode: EmbeddedMeshDiscoveryMode::Nostr,
            relay: Vec::new(),
            relay_auth: BTreeMap::new(),
            disable_iroh_relays: false,
            nostr_relay: Vec::new(),
            region: None,
            node_name: None,
            bind_ip: None,
            bind_port: None,
            listen_all: false,
            enumerate_host: true,
            console_ui: false,
            admission: EmbeddedMeshAdmissionConfig::default(),
            config_path: None,
            isolated_config: true,
            log_format: EmbeddedMeshLogFormat::default(),
            startup_timeout: Duration::from_secs(30),
        }
    }
}

impl From<EmbeddedServeConfig> for EmbeddedMeshNodeConfig {
    fn from(config: EmbeddedServeConfig) -> Self {
        Self {
            mode: config.mode,
            http: EmbeddedMeshHttpConfig {
                api_port: config.api_port,
                console_port: config.console_port,
                console_ui: config.console_ui,
            },
            serving: EmbeddedMeshServingConfig {
                models: config.models,
                max_vram_gb: config.max_vram_gb,
            },
            network: EmbeddedMeshNetworkConfig {
                join_tokens: config.join,
                auto_join: config.auto,
                discovery_mode: config.discovery_mode,
                publish: config.publish,
                mesh_name: config.mesh_name,
                region: config.region,
                node_name: config.node_name,
                iroh_relays: config.relay,
                iroh_relay_auth: config.relay_auth,
                disable_iroh_relays: config.disable_iroh_relays,
                nostr_relays: config.nostr_relay,
                bind_ip: config.bind_ip,
                bind_port: config.bind_port,
                listen_all: config.listen_all,
                enumerate_host: config.enumerate_host,
            },
            admission: config.admission,
            storage: EmbeddedMeshStorageConfig {
                config_path: config.config_path,
                isolated_config: config.isolated_config,
                ..EmbeddedMeshStorageConfig::default()
            },
            log_format: config.log_format,
            startup_timeout: config.startup_timeout,
        }
    }
}

impl From<EmbeddedMeshNodeConfig> for EmbeddedServeConfig {
    fn from(config: EmbeddedMeshNodeConfig) -> Self {
        Self {
            mode: config.mode,
            models: config.serving.models,
            join: config.network.join_tokens,
            auto: config.network.auto_join,
            api_port: config.http.api_port,
            console_port: config.http.console_port,
            mesh_name: config.network.mesh_name,
            max_vram_gb: config.serving.max_vram_gb,
            publish: config.network.publish,
            discovery_mode: config.network.discovery_mode,
            relay: config.network.iroh_relays,
            relay_auth: config.network.iroh_relay_auth,
            disable_iroh_relays: config.network.disable_iroh_relays,
            nostr_relay: config.network.nostr_relays,
            region: config.network.region,
            node_name: config.network.node_name,
            bind_ip: config.network.bind_ip,
            bind_port: config.network.bind_port,
            listen_all: config.network.listen_all,
            enumerate_host: config.network.enumerate_host,
            console_ui: config.http.console_ui,
            admission: config.admission,
            config_path: config.storage.config_path,
            isolated_config: config.storage.isolated_config,
            log_format: config.log_format,
            startup_timeout: config.startup_timeout,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_defaults_are_the_existing_native_defaults_including_admission() {
        let decoded: EmbeddedMeshNodeConfig = serde_json::from_str("{}").unwrap();
        let defaults = EmbeddedMeshNodeConfig::default();
        assert_eq!(
            serde_json::to_value(&decoded).unwrap(),
            serde_json::to_value(&defaults).unwrap()
        );
        assert_eq!(decoded.admission, defaults.admission);
        assert!(!decoded.admission.mesh_requirements.require_signed_gossip);
        assert_eq!(decoded.mode, EmbeddedMeshNodeMode::Serve);
        assert_eq!(
            decoded.network.enumerate_host,
            defaults.network.enumerate_host
        );
        assert_eq!(
            decoded.storage.isolated_config,
            defaults.storage.isolated_config
        );
    }

    #[test]
    fn full_json_configuration_round_trips_every_group_through_the_native_builder() {
        let json = serde_json::json!({
            "mode":"client",
            "http":{"api_port":9447,"console_port":3147,"console_ui":true},
            "serving":{"models":["org/model:Q4"],"max_vram_gb":8.5},
            "network":{"join_tokens":["invite"],"auto_join":true,"discovery_mode":"mdns","publish":true,
                "mesh_name":"team","region":"region-a","node_name":"node-a","iroh_relays":["https://relay.example"],
                "iroh_relay_auth":{"https://relay.example":"token"},"disable_iroh_relays":true,
                "nostr_relays":["wss://relay.example"],"bind_ip":"127.0.0.1","bind_port":12222,"listen_all":true,"enumerate_host":false},
            "admission":{"owner_key":"owner.key","owner_required":true,"node_label":"node-label","trust_policy":"allowlist",
                "trusted_owners":["owner-a"],"mesh_requirements":{"min_node_version":"0.78.0","max_node_version":"0.79.0",
                "min_protocol_version":1,"max_protocol_version":2,"require_signed_gossip":true,
                "require_release_attestation":true,"release_signer_keys":["signer-a"]}},
            "storage":{"config_path":"settings.toml","isolated_config":false},
            "log_format":"pretty","startup_timeout":{"secs":12,"nanos":345}
        });
        let config: EmbeddedMeshNodeConfig = serde_json::from_value(json.clone()).unwrap();
        let built = EmbeddedMeshNodeBuilder::from_config(config).build();
        assert_eq!(serde_json::to_value(&built).unwrap(), json);
    }

    #[test]
    fn json_constructor_rejects_typo_fields_and_invalid_native_types() {
        for input in [
            r#"{"typo":true}"#,
            r#"{"network":{"enumerateHost":false}}"#,
            r#"{"admission":{"mesh_requirements":{"typo":true}}}"#,
            r#"{"network":{"bind_ip":"not-an-ip"}}"#,
            r#"{"http":{"api_port":65536}}"#,
            r#"{"admission":{"trust_policy":"unknown"}}"#,
        ] {
            assert!(
                serde_json::from_str::<EmbeddedMeshNodeConfig>(input).is_err(),
                "{input}"
            );
        }
    }
}
