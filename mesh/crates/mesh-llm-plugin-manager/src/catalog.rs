use std::collections::BTreeSet;

use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::source_ref::is_valid_name;
use crate::target::PluginTarget;

/// A named group of catalog plugin names, such as `recommended`.
///
/// The catalog owns set membership; the host keeps no list of its own, so a
/// membership change needs no host rebuild. A set carries no release pins:
/// each referenced plugin entry names a repository, and an install takes that
/// repository's newest stable release. A set never grants permissions.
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
    /// The target triples this plugin publishes builds for. An install takes
    /// the repository's newest stable release; this only says which platforms
    /// the publisher claims. Empty means the catalog states nothing, and the
    /// release's own assets decide.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub targets: BTreeSet<String>,
    /// Which MeshLLM host versions the plugin works with. Absent for legacy
    /// entries: compatibility is then unknown, not excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compatibility: Option<crate::compatibility::HostCompatibility>,
}

impl CatalogEntry {
    /// Whether the entry claims a build for `target`. An entry that lists no
    /// targets claims nothing and is never refused here: the release lookup
    /// and asset selection report a genuinely missing build.
    pub fn supports_target(&self, target: &str) -> bool {
        self.targets.is_empty() || self.targets.contains(target)
    }

    fn validate(&self) -> Result<()> {
        for target in &self.targets {
            if !PluginTarget::is_supported_triple(target) {
                bail!(
                    "catalog entry '{}' has an unsupported target triple {target}",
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
            let entry: CatalogEntry = serde_json::from_str(line)
                .with_context(|| format!("parse plugin entry in {context}"))?;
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

    #[test]
    fn parses_and_searches_catalog_jsonl() {
        let catalog = PluginCatalog::parse_jsonl(
            r#"{"name":"blackboard","description":"Shared notes","github_url":"https://github.com/mesh-llm/blackboard","author_email":"maintainers@meshllm.cloud","author_name":"Mesh LLM"}
{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme"}
"#,
        )
        .unwrap();
        assert_eq!(catalog.entries().len(), 2);
        assert_eq!(
            catalog.find_exact("blackboard").unwrap().author_name,
            "Mesh LLM"
        );
        assert_eq!(catalog.search(Some("team"))[0].name, "notes");
    }

    #[test]
    fn an_entry_states_which_platforms_it_publishes_for() {
        let catalog = PluginCatalog::parse_jsonl(
            r#"{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","targets":["x86_64-unknown-linux-gnu"]}
{"name":"plain","description":"Says nothing","github_url":"https://github.com/acme/plain","author_email":"dev@example.com","author_name":"Acme"}"#,
        )
        .unwrap();
        let notes = catalog.find_exact("notes").unwrap();
        assert!(notes.supports_target("x86_64-unknown-linux-gnu"));
        assert!(!notes.supports_target("aarch64-apple-darwin"));
        let plain = catalog.find_exact("plain").unwrap();
        assert!(plain.targets.is_empty());
        assert!(
            plain.supports_target("aarch64-apple-darwin"),
            "an entry that lists no targets claims nothing and is not refused"
        );
    }

    #[test]
    fn rejects_an_unsupported_target_triple() {
        let error = PluginCatalog::parse_jsonl(
            r#"{"name":"notes","description":"Team notes","github_url":"https://github.com/acme/notes","author_email":"dev@example.com","author_name":"Acme","targets":["x86_64-unknown-linux-gun"]}"#,
        )
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("unsupported target triple"),
            "{error:#}"
        );
    }

    #[test]
    fn rejects_duplicate_names() {
        let err = PluginCatalog::parse_jsonl(
            r#"{"name":"blackboard","description":"A","github_url":"https://github.com/mesh-llm/blackboard","author_email":"a@example.com","author_name":"A"}
{"name":"blackboard","description":"B","github_url":"https://github.com/mesh-llm/blackboard2","author_email":"b@example.com","author_name":"B"}
"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("duplicate"));
    }

    const SET_ENTRIES: &str = r#"{"name":"capsules","description":"Audit and provenance records","github_url":"https://github.com/Mesh-LLM/capsules","author_email":"m@meshllm.cloud","author_name":"Mesh LLM","targets":["x86_64-unknown-linux-gnu"],"compatibility":{"min":"0.81.0"}}
{"name":"blackboard","description":"Shared notes","github_url":"https://github.com/mesh-llm/blackboard","author_email":"m@meshllm.cloud","author_name":"Mesh LLM"}
"#;

    const RECOMMENDED_SET: &str = r#"{"name":"recommended","description":"Recommended plugins for MeshLLM","plugins":["capsules"]}"#;

    fn catalog_with_sets(sets: Vec<CatalogSet>) -> PluginCatalog {
        PluginCatalog::parse_jsonl(SET_ENTRIES)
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
        let catalog = PluginCatalog::parse_jsonl(SET_ENTRIES).unwrap();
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
        let error = PluginCatalog::parse_jsonl(SET_ENTRIES)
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
        let error = PluginCatalog::parse_jsonl(SET_ENTRIES)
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
        let bad = SET_ENTRIES.replace(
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
