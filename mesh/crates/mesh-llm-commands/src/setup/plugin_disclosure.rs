//! The `--plugin-disclosure` presentation: what setup will install, shown
//! before anything downloads, in the style of the `npx skills` picker.
//!
//! The block is plain text so it reads the same in a pipe as on a TTY. Each
//! plugin gets one line pair — name, version, description — kept deliberately
//! simple; the version comes from the catalog pin, the description from the
//! compiled-in [`DefaultPlugin`].

use std::path::Path;

use super::{SetupEnvironment, SetupOptions};
use crate::default_plugins::DefaultPlugin;
use mesh_llm_plugin_manager::{CatalogEntry, PluginCatalog};

/// Where setup's disclosure sits: one confirm per plugin in attended setup, a
/// printed note in unattended setup (`--no-interactive`, `--yes`, no
/// terminal).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum PluginDisclosurePlan {
    #[default]
    Off,
    Attended,
    Unattended,
}

/// Whether setup shows the disclosure, and with which follow-up: attended
/// setup confirms each plugin; `--no-interactive`, `--yes` and piped output
/// install after the printed disclosure.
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

/// One plugin's lines inside the block: name, version, description. `entry`
/// is the catalog pin, when the catalog lists the plugin at all.
fn render_plugin(plugin: &DefaultPlugin, entry: Option<&CatalogEntry>) -> String {
    let version = entry
        .and_then(|entry| entry.version.as_deref())
        .unwrap_or("version unknown (not in the catalog yet)");
    format!(
        "│  ● {}  {version}\n│    {}",
        plugin.name, plugin.description
    )
}

/// The block setup prints before downloading the default plugins: every
/// pending plugin with its name, version and description, and where it will
/// land.
pub(crate) fn render(
    pending: &[DefaultPlugin],
    catalog: &PluginCatalog,
    store_root: &Path,
) -> String {
    let mut block = vec![format!("◆  Plugins setup will install ({})", pending.len())];
    block.push("│".to_string());
    for plugin in pending {
        block.push(render_plugin(plugin, catalog.find_exact(plugin.name)));
        block.push("│".to_string());
    }
    let names: Vec<&str> = pending.iter().map(|plugin| plugin.name).collect();
    block.push(format!(
        "│  Install location: {}",
        store_root.join("installed").display()
    ));
    block.push(format!(
        "│  Install later with `mesh-llm plugins install {}`.",
        names.join(" ")
    ));
    block.push("│".to_string());
    block.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::default_plugins::DEFAULT_PLUGINS;

    fn catalog_with(version: Option<&str>) -> PluginCatalog {
        match version {
            None => PluginCatalog::parse_jsonl("").unwrap(),
            Some(pin) => PluginCatalog::parse_jsonl(&format!(
                r#"{{"name":"capsules","description":"","github_url":"https://github.com/Mesh-LLM/capsules","author_email":"","author_name":"","version":"{pin}"}}"#
            ))
            .unwrap(),
        }
    }

    #[test]
    fn the_block_names_the_plugin_version_and_description_before_downloading() {
        let text = render(
            DEFAULT_PLUGINS,
            &catalog_with(Some("v0.1.26")),
            Path::new("/home/u/.mesh-llm/plugins"),
        );
        assert!(text.contains("Plugins setup will install (1)"), "{text}");
        assert!(text.contains("● capsules  v0.1.26"), "{text}");
        assert!(
            text.contains("Keeps a signed, digest-only record"),
            "{text}"
        );
        assert!(
            text.contains("Install location: /home/u/.mesh-llm/plugins/installed"),
            "{text}"
        );
    }

    #[test]
    fn the_block_stays_simple_and_skips_source_and_privacy_lines() {
        let text = render(
            DEFAULT_PLUGINS,
            &catalog_with(Some("v0.1.26")),
            Path::new("/home/u/.mesh-llm/plugins"),
        );
        assert!(!text.contains("privacy:"), "{text}");
        assert!(!text.contains("from github.com"), "{text}");
        assert!(!text.contains("pinned release"), "{text}");
    }

    #[test]
    fn each_plugin_gets_its_own_lines_in_the_block() {
        let extra = DefaultPlugin {
            name: "flash-moe",
            github_url: "https://github.com/Mesh-LLM/flash-moe",
            min_version: "v0.1.2",
            description: "Spreads a request across mesh peers.",
        };
        let plugins = [DEFAULT_PLUGINS[0], extra];
        let text = render(
            &plugins,
            &catalog_with(Some("v0.1.26")),
            Path::new("/home/u/.mesh-llm/plugins"),
        );
        assert!(text.contains("Plugins setup will install (2)"), "{text}");
        assert_eq!(text.matches("● ").count(), 2, "{text}");
        assert!(text.contains("● capsules  v0.1.26"), "{text}");
        assert!(text.contains("● flash-moe  version unknown"), "{text}");
        assert!(
            text.contains("Install later with `mesh-llm plugins install capsules flash-moe`."),
            "{text}"
        );
    }

    #[test]
    fn a_plugin_the_catalog_does_not_list_shows_version_unknown() {
        let text = render(
            DEFAULT_PLUGINS,
            &catalog_with(None),
            Path::new("/home/u/.mesh-llm/plugins"),
        );
        assert!(
            text.contains("version unknown (not in the catalog yet)"),
            "{text}"
        );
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
            PluginDisclosurePlan::Unattended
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
