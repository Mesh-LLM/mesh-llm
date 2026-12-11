//! The `--plugin-disclosure` presentation: what setup will install, shown
//! before anything downloads — one line per plugin with its name, version and
//! description, in the shape of the `npx skills` picker.
//!
//! The block is plain text so it reads the same in a pipe as on a TTY. The
//! version comes from the catalog pin, the description from the compiled-in
//! [`DefaultPlugin`]; nothing about a plugin is fetched to render it.

use super::{SetupEnvironment, SetupOptions};
use crate::default_plugins::DefaultPlugin;
use mesh_llm_plugin_manager::PluginCatalog;

/// Where setup's disclosure sits: one picker in attended setup, a printed
/// note in unattended setup (`--no-interactive`, `--yes`, no terminal).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum PluginDisclosurePlan {
    #[default]
    Off,
    Attended,
    Unattended,
}

/// Whether setup shows the disclosure, and with which follow-up: attended
/// setup picks from one multi-select; `--no-interactive`, `--yes` and piped
/// output install after the printed disclosure.
pub(crate) fn plan(
    options: SetupOptions,
    environment: SetupEnvironment,
    requested: bool,
) -> PluginDisclosurePlan {
    if !requested {
        return PluginDisclosurePlan::Off;
    }
    if environment.prompts_visible(options) {
        PluginDisclosurePlan::Attended
    } else {
        PluginDisclosurePlan::Unattended
    }
}

/// The rows every shape of the disclosure shares: one line per plugin, its
/// name and version padded so the descriptions line up in a column.
pub(crate) fn plugin_rows(pending: &[DefaultPlugin], catalog: &PluginCatalog) -> Vec<String> {
    let versions: Vec<&str> = pending
        .iter()
        .map(|plugin| version_of(plugin, catalog))
        .collect();
    let name_width = pending.iter().map(|p| p.name.len()).max().unwrap_or(0);
    let version_width = versions.iter().map(|v| v.len()).max().unwrap_or(0);
    pending
        .iter()
        .zip(versions)
        .map(|(plugin, version)| {
            format!(
                "{:<name_width$}  {:<version_width$}  {}",
                plugin.name, version, plugin.description
            )
        })
        .collect()
}

/// The pin setup will install, when the catalog lists the plugin at all.
fn version_of<'a>(plugin: &DefaultPlugin, catalog: &'a PluginCatalog) -> &'a str {
    const UNKNOWN: &str = "version unknown (not in the catalog)";
    catalog
        .find_exact(plugin.name)
        .and_then(|entry| entry.version.as_deref())
        .unwrap_or(UNKNOWN)
}

/// What unattended setup prints: the disclosure, then it installs everything
/// listed. The header carries the opt-out so no second note is needed.
pub(crate) fn render(pending: &[DefaultPlugin], catalog: &PluginCatalog) -> String {
    let mut block = vec![format!(
        "◆  Recommended plugins ({}) — skip all: --skip-plugin-install",
        pending.len()
    )];
    for row in plugin_rows(pending, catalog) {
        block.push(format!("│  {row}"));
    }
    block.join("\n")
}

/// What attended setup prints once the picker closes: the same lines with the
/// operator's choice marked, kept on screen and in the log as the record.
pub(crate) fn render_record(
    pending: &[DefaultPlugin],
    catalog: &PluginCatalog,
    checks: &[bool],
) -> String {
    let mut block = vec![format!("◆  Recommended plugins ({})", pending.len())];
    for (row, check) in plugin_rows(pending, catalog).into_iter().zip(checks) {
        let checkbox = if *check { "◉" } else { "◯" };
        block.push(format!("│  {checkbox} {row}"));
    }
    block.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stable three-plugin fixture, independent of the compiled-in
    /// `DEFAULT_PLUGINS` list.
    fn demo_plugins() -> Vec<DefaultPlugin> {
        vec![
            DefaultPlugin {
                name: "capsules",
                github_url: "https://github.com/Mesh-LLM/capsules",
                min_version: "v0.1.26",
                description: "Keeps a signed, digest-only record of each request this node serves.",
            },
            DefaultPlugin {
                name: "flash-moe",
                github_url: "https://github.com/Mesh-LLM/flash-moe-plugin",
                min_version: "v0.1.2",
                description: "Connects mesh-llm to a Flash-MoE endpoint.",
            },
            DefaultPlugin {
                name: "blackboard",
                github_url: "https://github.com/Mesh-LLM/blackboard-plugin",
                min_version: "v0.1.4",
                description: "Shared mesh blackboard for agent coordination.",
            },
        ]
    }

    fn catalog_with(pins: &[(&str, &str)]) -> PluginCatalog {
        let lines: Vec<String> = pins
            .iter()
            .map(|(name, pin)| {
                format!(
                    r#"{{"name":"{name}","description":"","github_url":"https://github.com/Mesh-LLM/{name}","author_email":"","author_name":"","version":"{pin}"}}"#
                )
            })
            .collect();
        PluginCatalog::parse_jsonl(&lines.join("\n")).unwrap()
    }

    fn catalog_all_pinned() -> PluginCatalog {
        catalog_with(&[
            ("capsules", "v0.1.26"),
            ("flash-moe", "v0.1.2"),
            ("blackboard", "v0.1.4"),
        ])
    }

    #[test]
    fn the_disclosure_gives_each_plugin_one_line() {
        let text = render(&demo_plugins(), &catalog_all_pinned());
        let lines: Vec<&str> = text.split('\n').collect();
        assert_eq!(lines.len(), 4, "{text}");
        assert_eq!(
            lines[0],
            "◆  Recommended plugins (3) — skip all: --skip-plugin-install"
        );
        assert_eq!(
            lines[1],
            "│  capsules    v0.1.26  Keeps a signed, digest-only record of each request this node serves."
        );
    }

    #[test]
    fn descriptions_line_up_across_plugins() {
        let rows = plugin_rows(&demo_plugins(), &catalog_all_pinned());
        assert_eq!(
            rows[0],
            "capsules    v0.1.26  Keeps a signed, digest-only record of each request this node serves."
        );
        assert_eq!(
            rows[1],
            "flash-moe   v0.1.2   Connects mesh-llm to a Flash-MoE endpoint."
        );
        assert_eq!(
            rows[2],
            "blackboard  v0.1.4   Shared mesh blackboard for agent coordination."
        );
    }

    #[test]
    fn the_block_stays_simple_and_skips_source_and_privacy_lines() {
        let text = render(&demo_plugins(), &catalog_all_pinned());
        assert!(!text.contains("privacy:"), "{text}");
        assert!(!text.contains("from github.com"), "{text}");
        assert!(!text.contains("pinned release"), "{text}");
        assert!(!text.contains("Install location"), "{text}");
        assert!(!text.contains("Install later with"), "{text}");
    }

    #[test]
    fn a_plugin_the_catalog_does_not_list_shows_version_unknown() {
        let text = render(&demo_plugins(), &catalog_with(&[]));
        assert!(
            text.contains("version unknown (not in the catalog)"),
            "{text}"
        );
    }

    #[test]
    fn the_record_marks_what_the_operator_kept() {
        let catalog = catalog_with(&[("capsules", "v0.1.26")]);
        let text = render_record(&demo_plugins(), &catalog, &[true, false, true]);
        let lines: Vec<&str> = text.split('\n').collect();
        assert_eq!(lines.len(), 4, "{text}");
        assert_eq!(lines[0], "◆  Recommended plugins (3)");
        assert!(lines[1].starts_with("│  ◉ capsules"), "{text}");
        assert!(lines[2].starts_with("│  ◯ flash-moe"), "{text}");
        assert!(lines[3].starts_with("│  ◉ blackboard"), "{text}");
    }

    #[test]
    fn the_disclosure_confirms_only_in_attended_setup() {
        let environment = SetupEnvironment {
            platform: crate::setup::SetupPlatform::MacOs,
            interactive: true,
        };
        let options = SetupOptions {
            verbose: true,
            ..Default::default()
        };
        assert_eq!(
            plan(options, environment, false),
            PluginDisclosurePlan::Off,
            "without the flag nothing changes"
        );
        assert_eq!(
            plan(options, environment, true),
            PluginDisclosurePlan::Attended
        );
        assert_eq!(
            plan(
                SetupOptions {
                    no_interactive: true,
                    ..Default::default()
                },
                environment,
                true
            ),
            PluginDisclosurePlan::Unattended,
            "--no-interactive suppresses prompts like the service prompt"
        );
        assert_eq!(
            plan(
                SetupOptions {
                    yes: true,
                    ..Default::default()
                },
                environment,
                true
            ),
            PluginDisclosurePlan::Unattended,
            "--yes suppresses prompts like the service prompt"
        );
        let piped = SetupEnvironment {
            platform: crate::setup::SetupPlatform::MacOs,
            interactive: false,
        };
        assert_eq!(plan(options, piped, true), PluginDisclosurePlan::Unattended);
    }
}
