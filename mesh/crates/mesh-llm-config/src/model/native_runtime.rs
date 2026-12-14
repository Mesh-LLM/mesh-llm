use serde::{Deserialize, Serialize};

/// `1` when a package that ships its runtimes built this binary: startup then
/// downloads none unless the setting or its override turns downloads on.
/// `build.rs` rejects any value but `0` and `1`.
const BUILD_NO_RUNTIME_DOWNLOAD: Option<&str> = option_env!("MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD");

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct NativeRuntimeConfig {
    #[serde(default)]
    pub mesh_version: Option<String>,
    #[serde(default)]
    pub skippy_abi: Option<String>,
    #[serde(default)]
    pub selection: Option<String>,
    /// Whether startup may fetch the release catalog and download a runtime.
    /// Unset means yes, or no in a build with
    /// `MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD=1`; off, only bundled and installed
    /// runtimes load. `mesh-llm runtime install` ignores it.
    #[serde(default)]
    pub download: Option<bool>,
    /// Set by `MESH_LLM_NO_RUNTIME_DOWNLOAD` for this process only. Never
    /// saved, so an applied config cannot write the variable into `config.toml`.
    #[serde(skip)]
    pub download_override: Option<bool>,
}

impl NativeRuntimeConfig {
    pub fn download_enabled(&self) -> bool {
        self.download_enabled_or(BUILD_NO_RUNTIME_DOWNLOAD != Some("1"))
    }

    /// The setting, or `build_default` when neither it nor its override is set.
    pub(crate) fn download_enabled_or(&self, build_default: bool) -> bool {
        self.download_override
            .or(self.download)
            .unwrap_or(build_default)
    }

    /// Why startup downloads are off, for the missing-runtime error.
    pub fn download_off_reason() -> &'static str {
        if BUILD_NO_RUNTIME_DOWNLOAD == Some("1") {
            "runtime downloads at startup are off in this build; `runtime.native_runtime.download = true` turns them on"
        } else {
            "runtime downloads at startup are off: `runtime.native_runtime.download` or `MESH_LLM_NO_RUNTIME_DOWNLOAD`"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::NativeRuntimeConfig;

    fn config(download: Option<bool>, download_override: Option<bool>) -> NativeRuntimeConfig {
        NativeRuntimeConfig {
            download,
            download_override,
            ..NativeRuntimeConfig::default()
        }
    }

    #[test]
    fn an_unset_setting_follows_the_build_default() {
        assert!(config(None, None).download_enabled_or(true));
        assert!(!config(None, None).download_enabled_or(false));
    }

    #[test]
    fn the_setting_and_its_override_win_over_the_build_default() {
        assert!(config(Some(true), None).download_enabled_or(false));
        assert!(!config(Some(false), None).download_enabled_or(true));
        assert!(config(Some(false), Some(true)).download_enabled_or(false));
        assert!(!config(Some(true), Some(false)).download_enabled_or(true));
    }
}
