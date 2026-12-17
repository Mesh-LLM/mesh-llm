use serde::{Deserialize, Serialize};

/// Whether a package that ships its runtimes built this binary
/// (`MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD=1`): startup then downloads none
/// unless the setting or its override turns downloads on. Like the override,
/// any value but `0` and `1` is refused, here by failing the build.
const BUILD_NO_RUNTIME_DOWNLOAD: bool =
    build_flag(option_env!("MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD"));

const fn build_flag(value: Option<&str>) -> bool {
    match value {
        None => false,
        Some(value) => match value.as_bytes() {
            [b'0'] => false,
            [b'1'] => true,
            _ => panic!("MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD must be 0 or 1"),
        },
    }
}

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
        self.download_enabled_or(Self::download_by_default())
    }

    /// What an unset setting means in this build.
    pub fn download_by_default() -> bool {
        !BUILD_NO_RUNTIME_DOWNLOAD
    }

    /// The setting, or `build_default` when neither it nor its override is set.
    fn download_enabled_or(&self, build_default: bool) -> bool {
        self.download_override
            .or(self.download)
            .unwrap_or(build_default)
    }
}

#[cfg(test)]
mod tests {
    use super::{NativeRuntimeConfig, build_flag};

    fn config(download: Option<bool>, download_override: Option<bool>) -> NativeRuntimeConfig {
        NativeRuntimeConfig {
            download,
            download_override,
            ..NativeRuntimeConfig::default()
        }
    }

    #[test]
    fn the_build_variable_turns_downloads_off_only_as_1() {
        assert!(!build_flag(None));
        assert!(!build_flag(Some("0")));
        assert!(build_flag(Some("1")));
    }

    #[test]
    #[should_panic(expected = "must be 0 or 1")]
    fn any_other_build_value_is_refused() {
        build_flag(Some("true"));
    }

    #[test]
    fn an_unset_setting_follows_the_build_default() {
        assert!(config(None, None).download_enabled_or(true));
        assert!(!config(None, None).download_enabled_or(false));
    }

    #[test]
    fn this_build_follows_its_build_variable() {
        let off = option_env!("MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD") == Some("1");
        assert_eq!(NativeRuntimeConfig::download_by_default(), !off);
        assert_eq!(config(None, None).download_enabled(), !off);
        assert!(config(Some(true), None).download_enabled());
        assert!(!config(Some(false), None).download_enabled());
    }

    #[test]
    fn the_setting_and_its_override_win_over_the_build_default() {
        assert!(config(Some(true), None).download_enabled_or(false));
        assert!(!config(Some(false), None).download_enabled_or(true));
        assert!(config(Some(false), Some(true)).download_enabled_or(false));
        assert!(!config(Some(true), Some(false)).download_enabled_or(true));
    }
}
