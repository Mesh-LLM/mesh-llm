//! Configuration shared by host-managed inference providers.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// When an inference provider should construct its model sessions.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelLoadPolicy {
    /// Load during normal model startup.
    #[default]
    Startup,
    /// Load when a named inference request needs the model.
    OnDemand,
}

/// Model residency policy. Disk assets remain cached after idle unloading.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct ModelLifecycle {
    /// Defaults to startup loading.
    pub load: ModelLoadPolicy,
    /// Idle interval after the last response; zero keeps weights resident.
    pub idle_timeout_secs: u64,
    /// Resolve disk assets without constructing sessions.
    pub prefetch: bool,
}

impl Default for ModelLifecycle {
    fn default() -> Self {
        Self {
            load: ModelLoadPolicy::Startup,
            idle_timeout_secs: 0,
            prefetch: true,
        }
    }
}

/// Explicit source overrides. A local directory never triggers a download.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct ModelSource {
    pub local_dir: Option<PathBuf>,
    pub repo: Option<String>,
    pub revision: Option<String>,
}

/// A model selection handed to its configured inference plugin.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ManagedModelConfig {
    pub model: String,
    pub provider: String,
    #[serde(default = "default_variant")]
    pub variant: String,
    #[serde(default)]
    pub options: BTreeMap<String, toml::Value>,
    #[serde(default)]
    pub request_defaults: BTreeMap<String, toml::Value>,
    #[serde(default)]
    pub lifecycle: ModelLifecycle,
    #[serde(default)]
    pub source: ModelSource,
}

pub fn default_variant() -> String {
    "fp32".into()
}
