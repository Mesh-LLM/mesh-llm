use std::{error::Error, fmt, str::FromStr};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum PluginInstallRef {
    Catalog {
        name: String,
        version: Option<PluginVersion>,
    },
    GitHub {
        source: GitHubPluginSource,
        version: Option<PluginVersion>,
    },
}

impl PluginInstallRef {
    pub fn parse(input: &str) -> Result<Self, PluginInstallRefParseError> {
        parse_install_ref(input)
    }

    pub fn requested_version(&self) -> Option<&PluginVersion> {
        match self {
            Self::Catalog { version, .. } | Self::GitHub { version, .. } => version.as_ref(),
        }
    }

    pub fn install_name(&self) -> &str {
        match self {
            Self::Catalog { name, .. } => name,
            Self::GitHub { source, .. } => &source.repo,
        }
    }
}

impl FromStr for PluginInstallRef {
    type Err = PluginInstallRefParseError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        Self::parse(input)
    }
}

/// Renamed Mesh-LLM plugin repositories, as (former, current) names. GitHub
/// redirects each former name, and the organization keeps it reserved.
// shortcut: a rename is only known once it is listed, add a row with the next one.
const RENAMED_REPOSITORIES: &[(&str, &str)] = &[
    ("agents", "agents-plugin"),
    ("blackboard", "blackboard-plugin"),
    ("capsule-emit-mesh-plugin", "capsules-plugin"),
    ("capsules", "capsules-plugin"),
    ("ds4", "ds4-plugin"),
    ("flash-moe", "flash-moe-plugin"),
    ("ldk-server-wallet", "ldk-server-wallet-plugin"),
    ("lexe-wallet", "lexe-wallet-plugin"),
    ("metrics", "metrics-plugin"),
    ("nwc-wallet", "nwc-wallet-plugin"),
    ("onnx", "onnx-plugin"),
    ("openai-endpoint", "openai-endpoint-plugin"),
    ("openclaw-meshllm", "openclaw-meshllm-plugin"),
    ("operator", "operator-plugin"),
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitHubPluginSource {
    pub owner: String,
    pub repo: String,
}

impl GitHubPluginSource {
    /// The plugin a repository installs: the repo name without the
    /// conventional `-plugin` suffix, so `Owner/blackboard-plugin` installs
    /// `blackboard` from its `blackboard-<tag>-<target>` release asset.
    pub fn plugin_name(&self) -> &str {
        self.repo
            .strip_suffix("-plugin")
            .filter(|name| !name.is_empty())
            .unwrap_or(&self.repo)
    }

    pub fn from_url(url: &str) -> Result<Self, PluginInstallRefParseError> {
        match parse_install_ref(url)? {
            PluginInstallRef::GitHub { source, .. } => Ok(source),
            PluginInstallRef::Catalog { .. } => Err(PluginInstallRefParseError::new(
                url,
                "expected GitHub repository URL",
            )),
        }
    }

    /// Whether both name one repository. GitHub names are case-insensitive,
    /// and a listed rename keeps its identity. A `-plugin` suffix alone does
    /// not make two repositories the same.
    pub(crate) fn is_same_repository(&self, other: &Self) -> bool {
        self.owner.eq_ignore_ascii_case(&other.owner)
            && self
                .current_repo()
                .eq_ignore_ascii_case(other.current_repo())
    }

    fn current_repo(&self) -> &str {
        RENAMED_REPOSITORIES
            .iter()
            .find(|(former, _)| {
                self.owner.eq_ignore_ascii_case("Mesh-LLM")
                    && self.repo.eq_ignore_ascii_case(former)
            })
            .map_or(self.repo.as_str(), |&(_, current)| current)
    }

    pub fn repo_slug(&self) -> String {
        format!("{}/{}", self.owner, self.repo)
    }

    /// Canonical `owner/repo` slug after applying trusted repository renames.
    /// When `self` is a former alias (e.g. `Mesh-LLM/capsules`), this returns
    /// the current repository name (`Mesh-LLM/capsules-plugin`).
    pub(crate) fn canonical_repo_slug(&self) -> String {
        format!("{}/{}", self.owner, self.current_repo())
    }

    pub fn url(&self) -> String {
        format!("https://github.com/{}", self.repo_slug())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginVersion(String);

impl PluginVersion {
    pub fn new(value: impl Into<String>) -> Result<Self, PluginInstallRefParseError> {
        let value = value.into();
        if is_valid_version(&value) {
            Ok(Self(value))
        } else {
            Err(PluginInstallRefParseError::invalid_version(value))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn with_v_prefix(&self) -> String {
        if self.0.starts_with('v') {
            self.0.clone()
        } else {
            format!("v{}", self.0)
        }
    }

    pub fn without_v_prefix(&self) -> &str {
        self.0.strip_prefix('v').unwrap_or(&self.0)
    }

    pub fn matching_segments(&self) -> Vec<String> {
        let mut segments = vec![self.0.clone()];
        let alternate = if self.0.starts_with('v') {
            self.without_v_prefix().to_string()
        } else {
            self.with_v_prefix()
        };
        if alternate != self.0 {
            segments.push(alternate);
        }
        segments
    }
}

impl fmt::Display for PluginVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Whether the release `candidate` is strictly newer than `installed`,
/// comparing dotted numeric segments with an optional `v` prefix on either.
/// A version that cannot be parsed is never newer, so an odd tag never
/// masquerades as an update.
pub fn version_string_newer(candidate: &str, installed: &str) -> bool {
    let (Some(candidate), Some(installed)) =
        (numeric_segments(candidate), numeric_segments(installed))
    else {
        return false;
    };
    candidate > installed
}

fn numeric_segments(version: &str) -> Option<Vec<u64>> {
    let trimmed = version.trim().trim_start_matches('v');
    let segments: Option<Vec<u64>> = trimmed
        .split('.')
        .map(|segment| segment.parse::<u64>().ok())
        .collect();
    segments.filter(|segments| !segments.is_empty())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginInstallRefParseError {
    input: String,
    reason: &'static str,
}

impl PluginInstallRefParseError {
    fn new(input: impl Into<String>, reason: &'static str) -> Self {
        Self {
            input: input.into(),
            reason,
        }
    }

    fn invalid_version(input: impl Into<String>) -> Self {
        Self::new(input, "invalid version segment")
    }
}

impl fmt::Display for PluginInstallRefParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid plugin install reference '{}': {}",
            self.input, self.reason
        )
    }
}

impl Error for PluginInstallRefParseError {}

pub fn parse_install_ref(input: &str) -> Result<PluginInstallRef, PluginInstallRefParseError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(PluginInstallRefParseError::new(
            input,
            "reference cannot be empty",
        ));
    }

    if let Some(tail) = github_url_tail(trimmed) {
        return parse_github_tail(trimmed, tail);
    }

    if trimmed.contains("://") {
        return Err(PluginInstallRefParseError::new(
            input,
            "only GitHub repository URLs are supported",
        ));
    }

    if trimmed.contains('/') {
        return parse_github_tail(trimmed, trimmed);
    }

    parse_catalog_ref(trimmed)
}

fn parse_catalog_ref(input: &str) -> Result<PluginInstallRef, PluginInstallRefParseError> {
    let (name, version) = split_optional_version(input)?;
    if !is_valid_name(name) {
        return Err(PluginInstallRefParseError::new(
            input,
            "catalog name must contain only ASCII letters, digits, '.', '_', or '-', and must not end with '.'",
        ));
    }
    Ok(PluginInstallRef::Catalog {
        name: name.to_string(),
        version,
    })
}

fn parse_github_tail(
    input: &str,
    tail: &str,
) -> Result<PluginInstallRef, PluginInstallRefParseError> {
    let clean = tail
        .split_once('?')
        .map(|(left, _)| left)
        .unwrap_or(tail)
        .split_once('#')
        .map(|(left, _)| left)
        .unwrap_or(tail)
        .trim_matches('/');
    let mut parts = clean.split('/');
    let owner = parts.next().unwrap_or_default();
    let repo_and_version = parts.next().unwrap_or_default();
    if parts.next().is_some() || owner.is_empty() || repo_and_version.is_empty() {
        return Err(PluginInstallRefParseError::new(
            input,
            "expected GitHub repository as owner/repo",
        ));
    }

    let (repo, version) = split_optional_version(repo_and_version)?;
    let repo = repo.strip_suffix(".git").unwrap_or(repo);
    if !is_valid_github_owner(owner) || !is_valid_name(repo) {
        return Err(PluginInstallRefParseError::new(
            input,
            "GitHub owner or repository name contains unsupported characters",
        ));
    }

    Ok(PluginInstallRef::GitHub {
        source: GitHubPluginSource {
            owner: owner.to_string(),
            repo: repo.to_string(),
        },
        version,
    })
}

fn github_url_tail(input: &str) -> Option<&str> {
    input
        .strip_prefix("https://github.com/")
        .or_else(|| input.strip_prefix("http://github.com/"))
}

fn split_optional_version(
    value: &str,
) -> Result<(&str, Option<PluginVersion>), PluginInstallRefParseError> {
    let Some((left, right)) = value.rsplit_once('@') else {
        return Ok((value, None));
    };
    if left.is_empty() {
        return Err(PluginInstallRefParseError::new(
            value,
            "name before version cannot be empty",
        ));
    }
    Ok((left, Some(PluginVersion::new(right.to_string())?)))
}

fn is_valid_version(value: &str) -> bool {
    !value.is_empty()
        && !value.contains('/')
        && !value.contains('\\')
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b'+'))
}

fn is_valid_github_owner(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

/// A plugin name is used as a directory name under the plugin store and the
/// install root, so it must name a directory of its own. It cannot end in
/// `.`: that rules out `.` and `..`, which name the root itself or its
/// parent, and on Windows, which strips trailing periods from the last path
/// component, `...` would also open the parent and `a.` would open `a`.
pub(crate) fn is_valid_name(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        && !value.ends_with('.')
}

#[cfg(test)]
mod tests {
    #[test]
    fn plugin_name_drops_the_plugin_suffix() {
        let source = |repo: &str| super::GitHubPluginSource {
            owner: "Mesh-LLM".into(),
            repo: repo.into(),
        };
        assert_eq!(source("blackboard-plugin").plugin_name(), "blackboard");
        assert_eq!(source("ln-payments-plugin").plugin_name(), "ln-payments");
        assert_eq!(source("capsules").plugin_name(), "capsules");
        assert_eq!(source("plugin").plugin_name(), "plugin");
        assert_eq!(source("-plugin").plugin_name(), "-plugin");
    }

    use super::*;

    #[test]
    fn parses_catalog_ref() {
        let parsed = parse_install_ref("blackboard").unwrap();
        assert_eq!(
            parsed,
            PluginInstallRef::Catalog {
                name: "blackboard".into(),
                version: None
            }
        );
    }

    #[test]
    fn parses_catalog_ref_with_version() {
        let parsed = parse_install_ref("blackboard@1.2.3").unwrap();
        assert_eq!(parsed.install_name(), "blackboard");
        assert_eq!(parsed.requested_version().unwrap().as_str(), "1.2.3");
    }

    #[test]
    fn parses_owner_repo_ref() {
        let parsed = parse_install_ref("mesh-llm/cool-plugin@v1.1.0").unwrap();
        assert_eq!(
            parsed,
            PluginInstallRef::GitHub {
                source: GitHubPluginSource {
                    owner: "mesh-llm".into(),
                    repo: "cool-plugin".into()
                },
                version: Some(PluginVersion("v1.1.0".into()))
            }
        );
    }

    #[test]
    fn parses_github_url_ref() {
        let parsed = parse_install_ref("https://github.com/mesh-llm/cool-plugin@1.1.0").unwrap();
        let PluginInstallRef::GitHub { source, version } = parsed else {
            panic!("expected github ref");
        };
        assert_eq!(source.repo_slug(), "mesh-llm/cool-plugin");
        assert_eq!(source.url(), "https://github.com/mesh-llm/cool-plugin");
        assert_eq!(
            version.unwrap().matching_segments(),
            vec!["1.1.0", "v1.1.0"]
        );
    }

    #[test]
    fn parses_github_source_from_url() {
        let source =
            GitHubPluginSource::from_url("https://github.com/mesh-llm/cool-plugin.git").unwrap();
        assert_eq!(source.repo_slug(), "mesh-llm/cool-plugin");
    }

    #[test]
    fn dot_names_are_not_plugin_names() {
        for name in [".", "..", "...", "a."] {
            assert!(!is_valid_name(name), "{name}");
            assert!(parse_install_ref(name).is_err(), "{name}");
            assert!(
                parse_install_ref(&format!("{name}@1.0.0")).is_err(),
                "{name}"
            );
            assert!(
                parse_install_ref(&format!("mesh-llm/{name}")).is_err(),
                "{name}"
            );
        }
        for name in [".hidden", "a.b", "v1.0", "a..b"] {
            assert!(is_valid_name(name), "{name}");
        }
    }

    #[test]
    fn rejects_non_github_url() {
        let err = parse_install_ref("https://example.com/mesh-llm/cool-plugin").unwrap_err();
        assert!(err.to_string().contains("only GitHub"));
    }
}
