//! Compile-time parity checks between the built-in config schema and the
//! canonical public website configuration reference.
//!
//! These tests fail the build when the published documentation drifts away
//! from `crate::built_in_config_settings()`: a missing field, a duplicated
//! canonical entry, or a stale navigation link. They read the website
//! Markdown source directly (the same `include_str!` technique used by
//! `documented_matrix_key_paths` in
//! `mesh-llm-host-runtime/src/plugin/config.rs`), so no separate script or
//! CI job is required to catch drift.

#[cfg(test)]
#[path = "website_docs_parity/metadata.rs"]
mod metadata_tests;

#[cfg(test)]
mod tests {
    use crate::{
        CANONICAL_MODEL_REF_SEGMENT, CANONICAL_PLUGIN_NAME_SEGMENT, ConfigValueSchema,
        built_in_config_settings,
    };
    use std::collections::BTreeMap;

    const CONFIG_TOML_MD: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs-site/content/configuration/index.mdx"
    ));
    const CONFIG_DEFAULTS_MD: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs-site/content/configuration/config-defaults.mdx"
    ));
    const CONFIG_MODELS_MD: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs-site/content/configuration/config-models.mdx"
    ));
    const CONFIG_REFERENCE_MD: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs-site/content/configuration/config-reference.mdx"
    ));
    const USAGE_MD: &str =
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/USAGE.md"));
    const CONFIG_SECTION_META: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs-site/content/configuration/_meta.ts"
    ));
    const INSTALL_MD: &str =
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../install.md"));

    const CONFIG_PAGE_KEYS: [&str; 4] = [
        "index",
        "config-defaults",
        "config-models",
        "config-reference",
    ];

    const RUNTIME_LIFECYCLE_ANCHORS: [&str; 2] = [
        "/docs/configuration/runtime-lifecycle/#runtime-modes",
        "/docs/configuration/runtime-lifecycle/#activity-aware-admission",
    ];

    /// Stale published routes observed in the wild. The canonical pages now
    /// live under the `/docs/configuration/` Nextra section; both the
    /// pre-Eleventy `/docs/config-*` routes and the Eleventy
    /// `/docs/pages/config-*` routes redirect but must not be linked.
    const KNOWN_STALE_URL_FRAGMENTS: [&str; 8] = [
        "meshllm.cloud/docs/config-reference/",
        "meshllm.cloud/docs/config-toml/",
        "meshllm.cloud/docs/config-defaults/",
        "meshllm.cloud/docs/config-models/",
        "meshllm.cloud/docs/pages/config-reference/",
        "meshllm.cloud/docs/pages/config-toml/",
        "meshllm.cloud/docs/pages/config-defaults/",
        "meshllm.cloud/docs/pages/config-models/",
    ];

    fn combined_config_pages() -> String {
        format!("{CONFIG_TOML_MD}\n{CONFIG_DEFAULTS_MD}\n{CONFIG_MODELS_MD}\n{CONFIG_REFERENCE_MD}")
    }

    /// The built-in schema includes top-level fields with no dot in
    /// their canonical path: the schema-version field and the required
    /// `[[models]]` entry's model reference and managed-provider controls.
    const DOTLESS_TOP_LEVEL_FIELDS: [&str; 10] = [
        "version",
        "model",
        "provider",
        "variant",
        "options",
        "request_defaults",
        "lifecycle",
        "source",
        "download_sources",
        "specialties",
    ];

    fn looks_like_config_path(candidate: &str) -> bool {
        if DOTLESS_TOP_LEVEL_FIELDS.contains(&candidate) {
            return true;
        }
        !candidate.is_empty()
            && candidate.contains('.')
            && candidate
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && candidate
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '<' | '>' | '-'))
    }

    /// Extract every backtick-quoted, dotted key-path-shaped token from the
    /// *first column* of every Markdown table row across the combined
    /// website configuration pages. Restricting extraction to the first
    /// (canonical "Key path") column, rather than the whole page, means an
    /// incidental prose mention of a field elsewhere in a description column
    /// does not register as a second canonical entry. Cells that pair
    /// multiple paths with `<br>` (either inside or outside the backticks)
    /// are split into their individual paths.
    fn documented_short_paths() -> Vec<String> {
        let mut paths = Vec::new();
        for line in combined_config_pages().lines() {
            let Some(line) = line.strip_prefix('|') else {
                continue;
            };
            let Some(first_column) = line.split('|').next() else {
                continue;
            };
            let mut rest = first_column;
            while let Some(start) = rest.find('`') {
                let after_tick = &rest[start + 1..];
                let Some(end) = after_tick.find('`') else {
                    break;
                };
                let inner = &after_tick[..end];
                if looks_like_config_path(inner) {
                    for part in inner.replace("<br />", "<br>").split("<br>") {
                        paths.push(part.trim().to_string());
                    }
                }
                rest = &after_tick[end + 1..];
            }
        }
        paths
    }

    /// Convert a schema-rendered canonical path (e.g.
    /// `models.<model-ref>.model_fit.ctx_size` or
    /// `defaults.model_fit.ctx_size`) into the short form the website
    /// reference documents once per field (e.g. `model_fit.ctx_size`).
    fn normalize_schema_path(rendered: &str) -> String {
        let model_prefix = format!("models.{CANONICAL_MODEL_REF_SEGMENT}.");
        let plugin_prefix = format!("plugin.{CANONICAL_PLUGIN_NAME_SEGMENT}.");

        if let Some(rest) = rendered.strip_prefix("defaults.") {
            return rest.to_string();
        }
        if let Some(rest) = rendered.strip_prefix(&model_prefix) {
            return rest.to_string();
        }
        if let Some(rest) = rendered.strip_prefix(&plugin_prefix) {
            return format!("plugin.<name>.{rest}");
        }
        rendered.to_string()
    }

    fn schema_short_paths() -> Vec<String> {
        built_in_config_settings()
            .iter()
            .map(|setting| normalize_schema_path(&setting.path.render()))
            .collect()
    }

    #[test]
    fn website_config_reference_covers_every_schema_field() {
        let documented: Vec<String> = documented_short_paths();
        let schema_paths = schema_short_paths();

        let missing: Vec<&String> = schema_paths
            .iter()
            .filter(|path| !documented.contains(path))
            .collect();

        assert!(
            missing.is_empty(),
            "built-in config schema fields missing from the website configuration \
             reference (mesh/docs-site/content/configuration/{{index,config-defaults,config-models,config-reference}}.mdx): \
             {missing:#?}\n\
             Every field returned by mesh_llm_config::built_in_config_settings() must have \
             exactly one canonical, backtick-quoted entry across the four config pages."
        );
    }

    #[test]
    fn website_config_reference_has_no_duplicate_canonical_entries() {
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        for path in documented_short_paths() {
            *counts.entry(path).or_insert(0) += 1;
        }

        let duplicates: Vec<(&String, &u32)> =
            counts.iter().filter(|(_, count)| **count > 1).collect();

        assert!(
            duplicates.is_empty(),
            "the website configuration reference documents these key paths more than once, \
             violating the one-canonical-entry-per-field rule: {duplicates:#?}"
        );
    }

    #[test]
    fn website_split_mode_values_match_the_exported_schema() {
        let settings = built_in_config_settings();
        let setting = settings
            .iter()
            .find(|setting| setting.path.render() == "defaults.hardware.split_mode")
            .expect("split mode schema setting");
        let ConfigValueSchema::Enum { values } = &setting.value_schema else {
            panic!("split mode must remain an enum");
        };

        assert!(values.iter().any(|value| value == "tensor"));
        let row = CONFIG_REFERENCE_MD
            .lines()
            .find(|line| line.starts_with("| `hardware.split_mode` |"))
            .expect("website split mode row");
        for value in values {
            assert!(
                row.contains(&format!("`{value}`")),
                "website split mode row is missing schema value {value:?}: {row}"
            );
        }
    }

    /// The TOML code blocks of a Markdown page, each with its line number.
    fn toml_blocks(page: &str) -> Vec<(usize, String)> {
        let mut blocks = Vec::new();
        let mut lines = page.lines().enumerate();
        while let Some((index, line)) = lines.next() {
            if line.trim_end() != "```toml" {
                continue;
            }
            let block: Vec<&str> = lines
                .by_ref()
                .map(|(_, line)| line)
                .take_while(|line| !line.starts_with("```"))
                .collect();
            blocks.push((index + 1, block.join("\n")));
        }
        blocks
    }

    /// Readers paste these examples into `config.toml`, and a node refuses to
    /// start on a config that does not validate.
    #[test]
    fn documented_config_examples_validate() {
        // Other `USAGE.md` examples are fragments or name Unix-only paths.
        let mut usage = toml_blocks(USAGE_MD);
        usage.retain(|(_, block)| block.contains("Comprehensive configuration reference"));

        let mut refused = Vec::new();
        for (file, blocks) in [
            ("configuration/index.mdx", toml_blocks(CONFIG_TOML_MD)),
            (
                "configuration/config-defaults.mdx",
                toml_blocks(CONFIG_DEFAULTS_MD),
            ),
            (
                "configuration/config-models.mdx",
                toml_blocks(CONFIG_MODELS_MD),
            ),
            ("mesh/docs/USAGE.md", usage),
        ] {
            assert!(!blocks.is_empty(), "no TOML example found in {file}");
            for (line, block) in blocks {
                if let Err(error) = crate::parse_config_toml(&block) {
                    refused.push(format!("{file}:{line}: {error:#}"));
                }
            }
        }

        assert!(
            refused.is_empty(),
            "documented config examples that mesh-llm refuses: {refused:#?}"
        );
    }

    #[test]
    fn config_navigation_covers_all_four_stable_routes() {
        for key in CONFIG_PAGE_KEYS {
            assert!(
                CONFIG_SECTION_META.contains(&format!("{key}:"))
                    || CONFIG_SECTION_META.contains(&format!("\"{key}\":")),
                "mesh/docs-site/content/configuration/_meta.ts is missing a sidebar entry \
                 for stable page `{key}`"
            );
        }
    }

    #[test]
    fn config_navigation_covers_runtime_lifecycle_anchors() {
        let haystack = format!("{CONFIG_SECTION_META}\n{}", combined_config_pages());
        for anchor in RUNTIME_LIFECYCLE_ANCHORS {
            assert!(
                haystack.contains(anchor),
                "no configuration doc or nav entry links to runtime-lifecycle anchor `{anchor}`"
            );
        }
    }

    #[test]
    fn no_stale_meshllm_cloud_config_urls() {
        for source in [
            ("install.md", INSTALL_MD),
            (
                "mesh/docs-site/content/configuration/_meta.ts",
                CONFIG_SECTION_META,
            ),
            (
                "mesh/docs-site/content/configuration/index.mdx",
                CONFIG_TOML_MD,
            ),
            (
                "mesh/docs-site/content/configuration/config-defaults.mdx",
                CONFIG_DEFAULTS_MD,
            ),
            (
                "mesh/docs-site/content/configuration/config-models.mdx",
                CONFIG_MODELS_MD,
            ),
            (
                "mesh/docs-site/content/configuration/config-reference.mdx",
                CONFIG_REFERENCE_MD,
            ),
        ] {
            let (file, content) = source;
            for stale in KNOWN_STALE_URL_FRAGMENTS {
                assert!(
                    !content.contains(stale),
                    "{file} contains a stale published URL `{stale}`; the live route is under \
                     `/docs/configuration/...`"
                );
            }
        }
    }

    /// The `toml` blocks of a page, each with the line its first row is on.
    fn toml_examples(page: &str) -> Vec<(usize, String)> {
        let mut examples = Vec::new();
        let mut open: Option<(usize, String)> = None;
        for (index, line) in page.lines().enumerate() {
            match open.as_mut() {
                Some(_) if line.trim() == "```" => examples.extend(open.take()),
                Some((_, body)) => {
                    body.push_str(line);
                    body.push('\n');
                }
                None if line.trim() == "```toml" => open = Some((index + 2, String::new())),
                None => {}
            }
        }
        examples
    }

    /// Why a node would refuse to start on `raw`. A plugin the example names
    /// is not installed here, so its missing settings schema is left out.
    fn example_errors(raw: &str) -> Vec<String> {
        let config = match crate::parse_config_toml_structural(raw) {
            Ok(config) => config,
            Err(error) => return vec![format!("{error:#}")],
        };
        crate::validate_config_diagnostics_with_plugin_schemas(&config, Some(raw), |_| {
            crate::PluginSchemaAvailability::NotInstalled
        })
        .into_iter()
        .filter(|diagnostic| {
            diagnostic.severity == crate::ConfigDiagnosticSeverity::Error
                && diagnostic.code != crate::ConfigDiagnosticCode::SchemaUnavailable
        })
        .map(|diagnostic| diagnostic.message)
        .collect()
    }

    /// Readers copy these examples into `config.toml`, and a node does not
    /// start on a config that fails validation.
    #[test]
    fn website_config_examples_pass_validation() {
        let mut refused = Vec::new();
        for (page, content) in [
            ("index.mdx", CONFIG_TOML_MD),
            ("config-defaults.mdx", CONFIG_DEFAULTS_MD),
            ("config-models.mdx", CONFIG_MODELS_MD),
            ("config-reference.mdx", CONFIG_REFERENCE_MD),
            ("USAGE.md", USAGE_MD),
        ] {
            for (line, mut raw) in toml_examples(content) {
                // An excerpt goes under the reader's own `[[models]]` entry.
                if raw.starts_with("[models.") {
                    raw.insert_str(0, "[[models]]\nmodel = \"org/model:Q4_K_M\"\n");
                }
                for error in example_errors(&raw) {
                    refused.push(format!("{page}:{line}: {error}"));
                }
            }
        }
        assert!(refused.is_empty(), "examples a node refuses: {refused:#?}");
    }

    #[test]
    fn an_example_with_a_misplaced_plugin_setting_is_refused() {
        let example = |table| {
            format!(
                "[[plugin]]\nname = \"openai-endpoint\"\n{table}url = \"http://127.0.0.1:8000/v1\"\n"
            )
        };

        assert_eq!(
            example_errors(&example("[plugin.settings]\n")),
            Vec::<String>::new()
        );
        for misplaced in ["", "[plugin.startup]\n"] {
            assert_eq!(
                example_errors(&example(misplaced)).len(),
                1,
                "{misplaced:?}"
            );
        }
    }

    /// The commented lines of the defaults page show values to copy, so they
    /// have to be accepted too. `chat_template` and `mmproj` go first when a
    /// key has an alternative it excludes.
    #[test]
    fn website_config_defaults_sample_values_pass_validation() {
        let examples = toml_examples(CONFIG_DEFAULTS_MD);
        let [(_, example)] = examples.as_slice() else {
            panic!("the defaults page has one example");
        };
        let excluded = ["chat_template_file", "json_schema", "mmproj_url"];
        let mut raw = String::from("[gpu]\nassignment = \"pinned\"\n");
        for line in example.lines() {
            let sample = line.strip_prefix("# ").filter(|sample| {
                sample.starts_with('[')
                    || sample
                        .split_once('=')
                        .is_some_and(|(key, _)| !key.trim().contains(' '))
            });
            let line = sample.unwrap_or(line);
            let key = line.split('=').next().unwrap_or_default().trim();
            if !excluded.contains(&key) {
                raw.push_str(line);
                raw.push('\n');
            }
        }
        assert!(raw.contains("\ntemperature "), "no sample was uncommented");
        assert_eq!(example_errors(&raw), Vec::<String>::new());
    }
}
