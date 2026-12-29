//! `[downloads]`: host-owned ordering for model acquisition sources.
//!
//! By default only `"huggingface"` is queried. Installing a `model_source.v1`
//! plugin does not activate it until its plugin name is listed in
//! `[downloads].sources`, per-model `[[models]].download_sources`, or
//! `--download-source`.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::diagnostic::ConfigDiagnostic;
use crate::validation_support::validation_diagnostic;

/// Built-in Hugging Face source identifier.
pub const BUILTIN_HUGGINGFACE_SOURCE: &str = "huggingface";

/// `[downloads]`: ordered model acquisition sources for this node.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DownloadsConfig {
    /// Ordered list of model download sources.
    ///
    /// When unset, defaults to `["huggingface"]`. `"huggingface"` selects the
    /// built-in Hugging Face transport; any other entry names an installed
    /// `model_source.v1` plugin (for example `"pirateface"` or `"bittorrent"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sources: Option<Vec<String>>,
    /// Allow receipt audits to perform full model downloads through a
    /// `model_source.v1` plugin when a sparse `read_range` audit or verified
    /// local cache hit is unavailable.
    ///
    /// Defaults to `false` so ordinary cold audits stay on sparse range reads
    /// and never tie up audit workers downloading multi-gigabyte shards unless
    /// explicitly opted in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_full_audit_downloads: Option<bool>,
}

impl DownloadsConfig {
    pub fn is_default(&self) -> bool {
        self.sources.is_none() && self.allow_full_audit_downloads.is_none()
    }

    pub fn allow_full_audit_downloads_enabled(&self) -> bool {
        self.allow_full_audit_downloads == Some(true)
    }

    /// Effective ordered source chain (`["huggingface"]` when unset).
    pub fn effective_sources(&self) -> Vec<String> {
        match &self.sources {
            Some(sources) => sources.iter().map(|s| normalize_source_name(s)).collect(),
            None => vec![BUILTIN_HUGGINGFACE_SOURCE.to_string()],
        }
    }

    pub(crate) fn validate(&self) -> Vec<ConfigDiagnostic> {
        self.sources
            .as_deref()
            .map(|sources| validate_download_sources(sources, "downloads.sources"))
            .unwrap_or_default()
    }
}

/// Normalize a configured source identifier.
pub fn normalize_source_name(name: &str) -> String {
    name.trim().to_ascii_lowercase()
}

/// Validate a configured download source list (`downloads.sources` or
/// `models[i].download_sources`).
pub fn validate_download_sources(sources: &[String], path: &str) -> Vec<ConfigDiagnostic> {
    let mut diagnostics = Vec::new();
    if sources.is_empty() {
        diagnostics.push(validation_diagnostic(
            path,
            format!(
                "{path} must list at least one source (for example [\"{BUILTIN_HUGGINGFACE_SOURCE}\"])"
            ),
        ));
        return diagnostics;
    }

    let mut seen = BTreeSet::new();
    for (index, raw) in sources.iter().enumerate() {
        let trimmed = raw.trim();
        let item_path = format!("{path}[{index}]");
        if trimmed.is_empty() {
            diagnostics.push(validation_diagnostic(
                &item_path,
                format!("{item_path} must not be empty"),
            ));
            continue;
        }
        if !trimmed
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
        {
            diagnostics.push(validation_diagnostic(
                &item_path,
                format!(
                    "{item_path} value {raw:?} must contain only ASCII letters, digits, '-', '_', or '.'"
                ),
            ));
            continue;
        }
        let normalized = trimmed.to_ascii_lowercase();
        if normalized == "auto" {
            diagnostics.push(validation_diagnostic(
                &item_path,
                format!(
                    "{item_path} value {raw:?} is reserved for the CLI --download-source flag; \
                     list explicit source names such as [\"{BUILTIN_HUGGINGFACE_SOURCE}\"]"
                ),
            ));
            continue;
        }
        if !seen.insert(normalized.clone()) {
            diagnostics.push(validation_diagnostic(
                &item_path,
                format!("{path} lists source {normalized:?} more than once"),
            ));
        }
    }
    diagnostics
}

/// Validate a CLI `--download-source` override value (`"auto"`, `"huggingface"`,
/// or a valid plugin name).
pub fn validate_cli_download_source(raw: &str) -> anyhow::Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("--download-source must not be empty");
    }
    if !trimmed
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
    {
        anyhow::bail!(
            "--download-source value {raw:?} must contain only ASCII letters, digits, '-', '_', or '.'"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{config_to_toml, parse_config_toml, validate_config_diagnostics};

    #[test]
    fn downloads_defaults_to_huggingface_only() {
        let config = parse_config_toml("").unwrap();
        assert!(config.downloads.is_default());
        assert_eq!(config.downloads.effective_sources(), vec!["huggingface"]);
    }

    #[test]
    fn downloads_sources_and_per_model_override_round_trip() {
        let raw = r#"
[downloads]
sources = ["huggingface", "pirateface"]

[[models]]
model = "org/repo:Q4_K_M"
download_sources = ["pirateface", "huggingface"]
"#;
        let config = parse_config_toml(raw).unwrap();
        assert_eq!(
            config.downloads.effective_sources(),
            vec!["huggingface", "pirateface"]
        );
        assert_eq!(
            config.models[0].download_sources.as_deref(),
            Some(&["pirateface".to_string(), "huggingface".to_string()][..])
        );
        assert!(validate_config_diagnostics(&config).is_empty());

        let reloaded = parse_config_toml(&config_to_toml(&config).unwrap()).unwrap();
        assert_eq!(reloaded.downloads, config.downloads);
        assert_eq!(
            reloaded.models[0].download_sources,
            config.models[0].download_sources
        );
    }

    #[test]
    fn rejects_empty_duplicate_or_malformed_download_sources() {
        for (raw, expected) in [
            ("[downloads]\nsources = []\n", "at least one source"),
            (
                "[downloads]\nsources = [\"huggingface\", \"HuggingFace\"]\n",
                "more than once",
            ),
            ("[downloads]\nsources = [\"bad/name\"]\n", "ASCII letters"),
            (
                "[[models]]\nmodel = \"org/repo:Q4_K_M\"\ndownload_sources = []\n",
                "at least one source",
            ),
        ] {
            let config: crate::MeshConfig = toml::from_str(raw).unwrap();
            let diags = validate_config_diagnostics(&config);
            assert!(
                diags.iter().any(|d| d.message.contains(expected)),
                "expected {expected:?} in {diags:?}"
            );
        }
    }
}
