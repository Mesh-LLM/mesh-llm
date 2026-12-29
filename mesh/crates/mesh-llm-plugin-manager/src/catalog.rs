use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::source_ref::{PluginVersion, is_valid_name};
use crate::target::PluginTarget;

/// A named group of catalog plugin names, such as `recommended`.
///
/// The catalog owns set membership; the host keeps no list of its own, so a
/// membership change needs no host rebuild. A set carries no pins of its own:
/// each referenced plugin entry names a repository, a release and the archive
/// digest it installs. A set never grants permissions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogSet {
    pub name: String,
    pub description: String,
    /// The catalog plugin names in this set, each unique.
    pub plugins: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub name: String,
    pub description: String,
    pub github_url: String,
    pub author_email: String,
    pub author_name: String,
    /// The release tag an install takes. A release and its assets are
    /// rewritable by whoever holds the repository, so the catalog names the
    /// release itself rather than accepting whatever is newest.
    pub version: String,
    /// The sha256 of that release's archive for each target triple, lowercase
    /// hex. The catalog is the authority for the bytes an install lands:
    /// whoever controls a plugin's repository can replace both a release and
    /// the digest GitHub reports for it, so an install verifies the archive
    /// against this digest and refuses any other bytes. The pinned triples are
    /// also the platforms the entry publishes for; an entry pins at least one.
    pub sha256: BTreeMap<String, String>,
    /// Which MeshLLM host versions the plugin works with. Absent for legacy
    /// entries: compatibility is then unknown, not excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compatibility: Option<crate::compatibility::HostCompatibility>,
}

impl CatalogEntry {
    /// The archive digest this entry pins for `target`, lowercase hex.
    pub fn archive_sha256(&self, target: &str) -> Option<&str> {
        self.sha256.get(target).map(String::as_str)
    }

    /// Whether the entry pins a build for `target`. It pins nothing for the
    /// platforms it does not name, so an install for one is refused: a
    /// platform with no digest has nothing to verify an archive against.
    pub fn supports_target(&self, target: &str) -> bool {
        self.archive_sha256(target).is_some()
    }

    /// Lowercase the pinned digests, so a publisher's uppercase spelling of
    /// the same digest verifies the same way and recorded digests compare
    /// directly.
    fn normalize(&mut self) {
        for digest in self.sha256.values_mut() {
            digest.make_ascii_lowercase();
        }
    }

    fn validate(&self) -> Result<()> {
        PluginVersion::new(self.version.clone()).with_context(|| {
            format!(
                "catalog entry '{}' has an invalid pinned version {:?}",
                self.name, self.version
            )
        })?;
        if self.sha256.is_empty() {
            bail!(
                "catalog entry '{}' pins no archive digest; an entry must name the sha256 of its \
                 release archive for each platform it publishes for",
                self.name
            );
        }
        for (target, digest) in &self.sha256 {
            if !PluginTarget::is_supported_triple(target) {
                bail!(
                    "catalog entry '{}' pins an archive for unsupported target triple {target}",
                    self.name
                );
            }
            if digest.len() != 64 || !digest.chars().all(|ch| ch.is_ascii_hexdigit()) {
                bail!(
                    "catalog entry '{}' pins an invalid sha256 for {target}: expected 64 hex \
                     characters, found {digest:?}",
                    self.name
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginCatalog {
    entries: Vec<CatalogEntry>,
    sets: Vec<CatalogSet>,
}

impl PluginCatalog {
    /// Parse `plugins.jsonl`: plugin entries only. Set records live under the
    /// catalog's `sets/` directory, so a catalog that publishes sets stays
    /// readable for hosts built before sets existed.
    pub fn parse_jsonl(input: &str) -> Result<Self> {
        let mut entries = Vec::new();
        for (index, line) in input.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let context = format!("plugins.jsonl line {}", index + 1);
            let mut entry: CatalogEntry = serde_json::from_str(line)
                .with_context(|| format!("parse plugin entry in {context}"))?;
            entry.normalize();
            entry.validate().with_context(|| context.clone())?;
            entry
                .compatibility
                .as_ref()
                .map(crate::compatibility::HostCompatibility::validate)
                .transpose()
                .with_context(|| context.clone())?;
            entries.push(entry);
        }
        entries.sort_by(|left, right| left.name.cmp(&right.name));
        ensure_unique_names(&entries)?;
        Ok(Self {
            entries,
            sets: Vec::new(),
        })
    }

    /// Parse one set file, `sets/<name>.json`. The file must declare the same
    /// name as its filename, so a set can never be served under another name.
    /// Membership validation against the plugin entries happens in
    /// [`Self::with_sets`].
    pub fn parse_set_json(input: &str, file_name: &str) -> Result<CatalogSet> {
        let set: CatalogSet = serde_json::from_str(input.trim())
            .with_context(|| format!("parse plugin set in sets/{file_name}.json"))?;
        if set.name != file_name {
            bail!(
                "plugin set file sets/{file_name}.json declares set '{}'; a set file must \
                 declare its own name",
                set.name
            );
        }
        validate_set(&set)?;
        Ok(set)
    }

    /// Parse `sets/index.json`: the names of the sets this catalog publishes.
    pub fn parse_sets_index(input: &str) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Index {
            sets: Vec<String>,
        }
        let index: Index =
            serde_json::from_str(input.trim()).context("parse plugin sets index.json")?;
        let mut names = index.sets;
        for name in &names {
            if !is_valid_name(name) {
                bail!(
                    "plugin sets index lists an invalid set name {:?}; set names use lowercase \
                     ASCII letters, numbers, and single '-' separators",
                    name
                );
            }
        }
        names.sort();
        if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            bail!("plugin sets index lists '{}' more than once", pair[0]);
        }
        Ok(names)
    }

    /// Attach named sets to this catalog, refusing sets that name plugins the
    /// catalog does not carry: an unknown member reference is malformed
    /// membership, not an empty set.
    pub fn with_sets(mut self, mut sets: Vec<CatalogSet>) -> Result<Self> {
        ensure_members_exist(&sets, &self.entries)?;
        sets.sort_by(|left, right| left.name.cmp(&right.name));
        self.sets = sets;
        Ok(self)
    }

    /// Fetch the plugin entries, then the catalog's sets from `sets_index_url`
    /// (`sets/index.json`, with one `sets/<name>.json` per set). Anything wrong
    /// on the sets side — unreachable, unreadable, malformed, or naming unknown
    /// plugins — drops the affected sets and never the plugin catalog: an
    /// absent or broken set file is never an absent plugin catalog, and plugin
    /// install, search, and repair keep working without it.
    pub async fn fetch_with_sets(
        client: &Client,
        plugins_url: &str,
        sets_index_url: Option<&str>,
    ) -> Result<Self> {
        let catalog = Self::fetch(client, plugins_url).await?;
        let Some(index_url) = sets_index_url else {
            return Ok(catalog);
        };
        let sets = Self::fetch_sets(client, index_url, &catalog.entries).await;
        Ok(Self {
            entries: catalog.entries,
            sets,
        })
    }

    async fn fetch_sets(
        client: &Client,
        index_url: &str,
        entries: &[CatalogEntry],
    ) -> Vec<CatalogSet> {
        let Ok(index_body) = fetch_text(client, index_url).await else {
            return Vec::new();
        };
        let Ok(names) = Self::parse_sets_index(&index_body) else {
            return Vec::new();
        };
        let Some(directory) = index_url.strip_suffix("index.json") else {
            return Vec::new();
        };
        let mut sets = Vec::new();
        for name in names {
            let url = format!("{directory}{name}.json");
            let Ok(body) = fetch_text(client, &url).await else {
                continue;
            };
            let Ok(set) = Self::parse_set_json(&body, &name) else {
                continue;
            };
            if ensure_members_exist(std::slice::from_ref(&set), entries).is_err() {
                continue;
            }
            sets.push(set);
        }
        sets.sort_by(|left, right| left.name.cmp(&right.name));
        sets
    }

    pub async fn fetch(client: &Client, url: &str) -> Result<Self> {
        let body = fetch_text(client, url)
            .await
            .with_context(|| format!("fetch plugin catalog {url}"))?;
        Self::parse_jsonl(&body)
    }

    pub fn entries(&self) -> &[CatalogEntry] {
        &self.entries
    }

    pub fn find_exact(&self, name: &str) -> Option<&CatalogEntry> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    /// The catalog's named sets, sorted by name.
    pub fn sets(&self) -> &[CatalogSet] {
        &self.sets
    }

    pub fn find_set(&self, name: &str) -> Option<&CatalogSet> {
        self.sets.iter().find(|set| set.name == name)
    }

    pub fn search(&self, query: Option<&str>) -> Vec<&CatalogEntry> {
        let Some(query) = query.map(str::trim).filter(|query| !query.is_empty()) else {
            return self.entries.iter().collect();
        };
        let query = query.to_ascii_lowercase();
        self.entries
            .iter()
            .filter(|entry| {
                entry.name.to_ascii_lowercase().contains(&query)
                    || entry.description.to_ascii_lowercase().contains(&query)
                    || entry.author_name.to_ascii_lowercase().contains(&query)
            })
            .collect()
    }
}

async fn fetch_text(client: &Client, url: &str) -> Result<String> {
    let response = client
        .get(url)
        .header(reqwest::header::USER_AGENT, crate::github::USER_AGENT)
        .send()
        .await
        .context("send plugin catalog request")?;
    let status = response.status();
    if !status.is_success() {
        bail!("plugin catalog request failed: {status} {url}");
    }
    response.text().await.context("read plugin catalog")
}

fn ensure_unique_names(entries: &[CatalogEntry]) -> Result<()> {
    for pair in entries.windows(2) {
        if pair[0].name == pair[1].name {
            bail!("duplicate plugin catalog entry '{}'", pair[0].name);
        }
    }
    Ok(())
}

/// Where the named sets for the catalog at `catalog_url` live: a `sets/`
/// directory beside `plugins.jsonl`, indexed by `sets/index.json` and holding
/// one `sets/<name>.json` per set. `None` when the plugins URL is not a
/// `plugins.jsonl` file (a test fixture or a custom catalog), where no sets
/// directory can be derived.
pub fn sets_index_url_for(catalog_url: &str) -> Option<String> {
    let file = catalog_url.rsplit('/').next()?;
    (file == "plugins.jsonl").then(|| {
        format!(
            "{}sets/index.json",
            &catalog_url[..catalog_url.len() - file.len()]
        )
    })
}

fn validate_set(set: &CatalogSet) -> Result<()> {
    if !is_valid_name(&set.name) {
        bail!(
            "plugin set name {:?} must use lowercase ASCII letters, numbers, and single '-' separators",
            set.name
        );
    }
    if set.description.trim().is_empty() {
        bail!("plugin set '{}' has an empty description", set.name);
    }
    let mut seen = BTreeSet::new();
    for member in &set.plugins {
        if !is_valid_name(member) {
            bail!(
                "plugin set '{}' names an invalid plugin {:?}; members must be catalog plugin names",
                set.name,
                member
            );
        }
        if !seen.insert(member.as_str()) {
            bail!(
                "plugin set '{}' lists '{}' more than once",
                set.name,
                member
            );
        }
    }
    Ok(())
}

fn ensure_members_exist(sets: &[CatalogSet], entries: &[CatalogEntry]) -> Result<()> {
    let names: BTreeSet<&str> = entries.iter().map(|entry| entry.name.as_str()).collect();
    for set in sets {
        for member in &set.plugins {
            if !names.contains(member.as_str()) {
                bail!(
                    "plugin set '{}' names '{}', which is not a plugin entry in the catalog",
                    set.name,
                    member
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A well-formed pinned digest, and two others, so a fixture reads as data
    /// rather than as an assertion about a specific archive.
    pub(crate) const DIGEST: &str =
        "abababababababababababababababababababababababababababababababab";
    const SECOND_DIGEST: &str = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd";
    const THIRD_DIGEST: &str = "efefefefefefefefefefefefefefefefefefefefefefefefefefefefefefefef";

    #[test]
    fn parses_and_searches_catalog_jsonl() {
        let catalog = PluginCatalog::parse_jsonl(&format!(
            r#"{{"name":"blackboard","description":"Shared notes","github_url":"https://github.com/mesh-llm/blackboard","author_email":"maintainers@meshllm.cloud","author_name":"Mesh LLM","version":"v0.1.0","sha256":{{"aarch64-apple-darwin":"{DIGEST}"}}}}
{{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gnu":"{SECOND_DIGEST}"}}}}
"#
        ))
        .unwrap();
        assert_eq!(catalog.entries().len(), 2);
        assert_eq!(
            catalog.find_exact("blackboard").unwrap().author_name,
            "Mesh LLM"
        );
        assert_eq!(catalog.search(Some("team"))[0].name, "notes");
    }

    #[test]
    fn an_entry_pins_the_archive_it_publishes_for_each_platform() {
        let catalog = PluginCatalog::parse_jsonl(&format!(
            r#"{{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gnu":"{DIGEST}"}}}}
{{"name":"both","description":"Two platforms","github_url":"https://github.com/acme/both","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gnu":"{SECOND_DIGEST}","aarch64-apple-darwin":"{THIRD_DIGEST}"}}}}"#
        ))
        .unwrap();
        let notes = catalog.find_exact("notes").unwrap();
        assert_eq!(
            notes.archive_sha256("x86_64-unknown-linux-gnu"),
            Some(DIGEST)
        );
        assert!(notes.supports_target("x86_64-unknown-linux-gnu"));
        assert!(
            !notes.supports_target("aarch64-apple-darwin"),
            "a platform with no pinned digest is one the entry does not publish for"
        );
        let both = catalog.find_exact("both").unwrap();
        assert_eq!(
            both.archive_sha256("aarch64-apple-darwin"),
            Some(THIRD_DIGEST)
        );
        assert_eq!(both.sha256.len(), 2);
    }

    #[test]
    fn an_entry_without_a_pinned_release_is_refused() {
        let error = PluginCatalog::parse_jsonl(&format!(
            r#"{{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","sha256":{{"x86_64-unknown-linux-gnu":"{DIGEST}"}}}}"#
        ))
        .unwrap_err();
        assert!(format!("{error:#}").contains("version"), "{error:#}");
    }

    #[test]
    fn an_entry_without_a_digest_is_refused() {
        let error = PluginCatalog::parse_jsonl(
            r#"{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0"}"#,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("sha256"), "{error:#}");
    }

    #[test]
    fn an_entry_with_a_malformed_pinned_version_is_refused() {
        let error = PluginCatalog::parse_jsonl(&format!(
            r#"{{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"not a version","sha256":{{"x86_64-unknown-linux-gnu":"{DIGEST}"}}}}"#
        ))
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("invalid pinned version"),
            "{error:#}"
        );
    }

    #[test]
    fn an_entry_must_pin_at_least_one_platform() {
        let error = PluginCatalog::parse_jsonl(
            r#"{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0","sha256":{}}"#,
        )
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("pins no archive digest"),
            "{error:#}"
        );
    }

    #[test]
    fn rejects_an_invalid_digest() {
        let error = PluginCatalog::parse_jsonl(
            r#"{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0","sha256":{"x86_64-unknown-linux-gnu":"abc"}}"#,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("invalid sha256"), "{error:#}");

        let error = PluginCatalog::parse_jsonl(
            r#"{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0","sha256":{"x86_64-unknown-linux-gnu":"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"}}"#,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("invalid sha256"), "{error:#}");
    }

    #[test]
    fn a_pinned_digest_is_recorded_lowercase() {
        let catalog = PluginCatalog::parse_jsonl(&format!(
            r#"{{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gnu":"{}"}}}}"#,
            DIGEST.to_ascii_uppercase()
        ))
        .unwrap();
        assert_eq!(
            catalog
                .find_exact("notes")
                .unwrap()
                .archive_sha256("x86_64-unknown-linux-gnu"),
            Some(DIGEST)
        );
    }

    #[test]
    fn rejects_an_unsupported_target_triple() {
        let error = PluginCatalog::parse_jsonl(&format!(
            r#"{{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gun":"{DIGEST}"}}}}"#
        ))
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("unsupported target triple"),
            "{error:#}"
        );
    }

    #[test]
    fn rejects_duplicate_names() {
        let err = PluginCatalog::parse_jsonl(&format!(
            r#"{{"name":"blackboard","description":"A","github_url":"https://github.com/mesh-llm/blackboard","author_email":"a@example.com","author_name":"A","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gnu":"{DIGEST}"}}}}
{{"name":"blackboard","description":"B","github_url":"https://github.com/mesh-llm/blackboard2","author_email":"b@example.com","author_name":"B","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gnu":"{SECOND_DIGEST}"}}}}
"#
        ))
        .unwrap_err();
        assert!(err.to_string().contains("duplicate"));
    }

    fn set_entries() -> String {
        format!(
            r#"{{"name":"capsules","description":"Audit and provenance records","github_url":"https://github.com/Mesh-LLM/capsules","author_email":"m@meshllm.cloud","author_name":"Mesh LLM","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gnu":"{DIGEST}"}},"compatibility":{{"min":"0.81.0"}}}}
{{"name":"blackboard","description":"Shared notes","github_url":"https://github.com/mesh-llm/blackboard","author_email":"m@meshllm.cloud","author_name":"Mesh LLM","version":"v0.1.0","sha256":{{"x86_64-unknown-linux-gnu":"{SECOND_DIGEST}"}}}}
"#
        )
    }

    const RECOMMENDED_SET: &str = r#"{"name":"recommended","description":"Recommended plugins for MeshLLM","plugins":["capsules"]}"#;

    fn catalog_with_sets(sets: Vec<CatalogSet>) -> PluginCatalog {
        PluginCatalog::parse_jsonl(&set_entries())
            .unwrap()
            .with_sets(sets)
            .unwrap()
    }

    #[test]
    fn a_set_file_parses_and_validates_against_the_entries() {
        let set = PluginCatalog::parse_set_json(RECOMMENDED_SET, "recommended").unwrap();
        let catalog = catalog_with_sets(vec![set]);
        assert_eq!(catalog.entries().len(), 2);
        assert_eq!(catalog.sets().len(), 1);
        let set = catalog.find_set("recommended").unwrap();
        assert_eq!(set.description, "Recommended plugins for MeshLLM");
        assert_eq!(set.plugins, ["capsules"]);
        assert!(catalog.find_set("nope").is_none());
        assert_eq!(
            catalog.find_exact("capsules").unwrap().compatibility,
            Some(crate::compatibility::HostCompatibility {
                min: Some("0.81.0".into()),
                max: None,
            })
        );
    }

    #[test]
    fn a_set_file_must_declare_the_name_it_is_served_under() {
        let error = PluginCatalog::parse_set_json(RECOMMENDED_SET, "essential").unwrap_err();
        assert!(
            format!("{error:#}").contains("must declare its own name"),
            "{error:#}"
        );
    }

    #[test]
    fn a_pre_change_host_still_parses_a_plugins_file_with_sets_published() {
        // Set records never appear in plugins.jsonl; the plugins file keeps
        // parsing with the parser this code replaced, which knew no sets.
        let catalog = PluginCatalog::parse_jsonl(&set_entries()).unwrap();
        assert!(catalog.sets().is_empty());
        assert_eq!(catalog.entries().len(), 2);
    }

    #[test]
    fn sets_index_url_derivation_points_at_the_sets_directory() {
        assert_eq!(
            sets_index_url_for("https://example.com/dir/plugins.jsonl"),
            Some("https://example.com/dir/sets/index.json".to_string())
        );
        assert_eq!(
            sets_index_url_for("https://example.com/plugins.jsonl"),
            Some("https://example.com/sets/index.json".to_string())
        );
        assert_eq!(sets_index_url_for("https://example.com/custom.jsonl"), None);
        assert_eq!(
            sets_index_url_for("plugins.jsonl"),
            Some("sets/index.json".to_string())
        );
    }

    #[test]
    fn the_sets_index_lists_valid_unique_names() {
        assert_eq!(
            PluginCatalog::parse_sets_index(r#"{"sets":["recommended","essential"]}"#).unwrap(),
            ["essential", "recommended"]
        );
        let duplicate =
            PluginCatalog::parse_sets_index(r#"{"sets":["recommended","recommended"]}"#)
                .unwrap_err();
        assert!(
            format!("{duplicate:#}").contains("more than once"),
            "{duplicate:#}"
        );
        let bad = PluginCatalog::parse_sets_index(r#"{"sets":["Not A Set!"]}"#).unwrap_err();
        assert!(format!("{bad:#}").contains("invalid set name"), "{bad:#}");
        let empty = PluginCatalog::parse_sets_index(r#"{"sets":[]}"#).unwrap();
        assert!(empty.is_empty());
        let malformed = PluginCatalog::parse_sets_index(r#"{"other":[]}"#).unwrap_err();
        assert!(
            format!("{malformed:#}").contains("parse plugin sets index"),
            "{malformed:#}"
        );
    }

    #[test]
    fn set_records_validate_their_names_membership_and_references() {
        let unknown_member = RECOMMENDED_SET.replace(r#"["capsules"]"#, r#"["ghost"]"#);
        let error = PluginCatalog::parse_jsonl(&set_entries())
            .unwrap()
            .with_sets(vec![
                PluginCatalog::parse_set_json(&unknown_member, "recommended").unwrap(),
            ])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("set 'recommended' names 'ghost'"),
            "{error:#}"
        );

        let duplicate_member =
            RECOMMENDED_SET.replace(r#"["capsules"]"#, r#"["capsules","capsules"]"#);
        let error = PluginCatalog::parse_set_json(&duplicate_member, "recommended").unwrap_err();
        assert!(format!("{error:#}").contains("more than once"), "{error:#}");

        let bad_name = RECOMMENDED_SET.replace("\"recommended\"", "\"Not-A-Set!\"");
        let error = PluginCatalog::parse_set_json(&bad_name, "Not-A-Set!").unwrap_err();
        assert!(
            format!("{error:#}").contains("plugin set name"),
            "{error:#}"
        );

        let empty_description = RECOMMENDED_SET.replace("Recommended plugins for MeshLLM", "   ");
        let error = PluginCatalog::parse_set_json(&empty_description, "recommended").unwrap_err();
        assert!(
            format!("{error:#}").contains("empty description"),
            "{error:#}"
        );

        let no_members = RECOMMENDED_SET.replace(r#"["capsules"]"#, r#"[]"#);
        let catalog = catalog_with_sets(vec![
            PluginCatalog::parse_set_json(&no_members, "recommended").unwrap(),
        ]);
        assert!(catalog.find_set("recommended").unwrap().plugins.is_empty());

        // A set may not nest another set: members are plugin names only.
        let nested = r#"{"name":"outer","description":"Tries to nest","plugins":["recommended"]}"#;
        let error = PluginCatalog::parse_jsonl(&set_entries())
            .unwrap()
            .with_sets(vec![
                PluginCatalog::parse_set_json(nested, "outer").unwrap(),
            ])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("set 'outer' names 'recommended'"),
            "{error:#}"
        );
    }

    #[test]
    fn a_malformed_set_file_names_the_file_it_came_from() {
        let not_a_set = r#"{"name":"recommended","description":"No members key"}"#;
        let error = PluginCatalog::parse_set_json(not_a_set, "recommended").unwrap_err();
        assert!(
            format!("{error:#}").contains("parse plugin set in sets/recommended.json"),
            "{error:#}"
        );
    }

    #[test]
    fn an_entry_with_malformed_compatibility_is_refused() {
        let bad = set_entries().replace(
            r#""compatibility":{"min":"0.81.0"}"#,
            r#""compatibility":{"min":"soon"}"#,
        );
        let error = PluginCatalog::parse_jsonl(&bad).unwrap_err();
        assert!(
            format!("{error:#}").contains("invalid host compatibility bound"),
            "{error:#}"
        );
    }
}
