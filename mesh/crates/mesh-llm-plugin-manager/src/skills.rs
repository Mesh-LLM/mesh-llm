use std::path::PathBuf;

use anyhow::{Context, Result};
use mesh_llm_skills::{
    SkillAgent, SkillInstallOptions, SkillInstallReport, SkillPackage, SkippedSkill,
    install_skills, is_valid_skill_name,
};

use crate::store::{InstalledPluginMetadata, PluginStore, default_store_root};

/// What `is_valid_skill_name` accepts, for skip reasons.
const SKILL_NAME_RULES: &str = "1 to 64 lowercase letters, digits, and hyphens, with no \
                                hyphen at the start or end and no two in a row";

#[derive(Clone, Debug)]
pub struct PluginSkillInstallOptions {
    pub store_root: PathBuf,
    pub skill_options: SkillInstallOptions,
}

impl PluginSkillInstallOptions {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            store_root: default_store_root()?,
            skill_options: SkillInstallOptions::from_env()?,
        })
    }

    pub fn for_agent(agent: SkillAgent) -> Result<Self> {
        Ok(Self {
            store_root: default_store_root()?,
            skill_options: SkillInstallOptions::for_agent(agent)?,
        })
    }
}

pub fn install_available_skills(options: &PluginSkillInstallOptions) -> Result<SkillInstallReport> {
    let store = PluginStore::new(&options.store_root);
    let discovered = collect_plugin_skills(&store)?;
    let mut report = install_skills(&discovered.skills, &options.skill_options)?;
    report.skipped.extend(discovered.skipped);
    Ok(report)
}

pub fn discover_plugin_skills(store: &PluginStore) -> Result<Vec<SkillPackage>> {
    Ok(collect_plugin_skills(store)?.skills)
}

struct DiscoveredSkills {
    skills: Vec<SkillPackage>,
    skipped: Vec<SkippedSkill>,
}

fn collect_plugin_skills(store: &PluginStore) -> Result<DiscoveredSkills> {
    let mut discovered = DiscoveredSkills {
        skills: Vec::new(),
        skipped: Vec::new(),
    };
    for plugin in store.list()? {
        if !plugin.enabled {
            continue;
        }
        append_plugin_root_skill(&mut discovered, &plugin);
        append_plugin_skills_dir(&mut discovered, &plugin)?;
    }
    discovered.skills.sort_by(|left, right| {
        left.name
            .cmp(&right.name)
            .then(left.provider_name.cmp(&right.provider_name))
    });
    Ok(discovered)
}

/// A root `SKILL.md` is installed under the plugin's name, which becomes a
/// directory in each agent's skills root, so the name has to pass the same
/// check as a `skills/` directory name. A plugin name can be valid without
/// being a valid skill name (`My_Tool`), so that skill is left out and
/// reported, and the other plugins' skills still install.
fn append_plugin_root_skill(discovered: &mut DiscoveredSkills, plugin: &InstalledPluginMetadata) {
    let source_dir = plugin.install_path.clone();
    // Not `exists()`: `install_skills` reports a broken link.
    if source_dir.join("SKILL.md").symlink_metadata().is_err() {
        return;
    }
    if !is_valid_skill_name(&plugin.name) {
        discovered.skipped.push(SkippedSkill {
            provider_name: plugin.name.clone(),
            skill_name: plugin.name.clone(),
            reason: format!(
                "the root SKILL.md is named after the plugin, and the plugin name is not a \
                 valid skill name ({SKILL_NAME_RULES})"
            ),
        });
        return;
    }
    discovered.skills.push(SkillPackage {
        provider_name: plugin.name.clone(),
        provider_version: plugin.installed_version.clone(),
        name: plugin.name.clone(),
        provider_root: source_dir.clone(),
        source_dir,
    });
}

/// Each `skills/<name>/SKILL.md` is installed as skill `<name>`. A directory
/// without a `SKILL.md` is not a skill and is ignored; one whose name is not a
/// valid skill name is left out and reported, like an invalid root skill, so
/// one plugin's bad skill does not stop the others from installing.
fn append_plugin_skills_dir(
    discovered: &mut DiscoveredSkills,
    plugin: &InstalledPluginMetadata,
) -> Result<()> {
    let skills_dir = plugin.install_path.join("skills");
    if !skills_dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(&skills_dir)
        .with_context(|| format!("read plugin skills directory {}", skills_dir.display()))?
    {
        let entry =
            entry.with_context(|| format!("read plugin skill entry {}", skills_dir.display()))?;
        let source_dir = entry.path();
        // `install_skills` reports a broken link, so it isn't ignored here.
        let is_broken_link = source_dir.is_symlink() && !source_dir.exists();
        if !is_broken_link && source_dir.join("SKILL.md").symlink_metadata().is_err() {
            continue;
        }
        // A name that is not UTF-8 is reported in its escaped form, so two
        // such names stay distinguishable.
        let file_name = entry.file_name();
        let name = file_name
            .to_str()
            .map_or_else(|| format!("{file_name:?}"), str::to_string);
        if !is_valid_skill_name(&name) {
            discovered.skipped.push(SkippedSkill {
                provider_name: plugin.name.clone(),
                skill_name: name,
                reason: format!(
                    "the skills/ directory name is not a valid skill name ({SKILL_NAME_RULES})"
                ),
            });
            continue;
        }
        discovered.skills.push(SkillPackage {
            provider_name: plugin.name.clone(),
            provider_version: plugin.installed_version.clone(),
            name,
            source_dir,
            provider_root: plugin.install_path.clone(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use tempfile::TempDir;

    use super::*;

    fn metadata(name: &str, install_path: PathBuf) -> InstalledPluginMetadata {
        InstalledPluginMetadata {
            name: name.to_string(),
            source_repository: format!("https://github.com/mesh-llm/{name}"),
            installed_version: "v1.0.0".to_string(),
            target_triple: "x86_64-unknown-linux-gnu".to_string(),
            downloaded_asset_name: format!("{name}-x86_64-unknown-linux-gnu.tar.gz"),
            install_path,
            enabled: true,
            default_managed: false,
            host_compatibility: None,
            allowed_surfaces: None,
            manifest: None,

            last_protocol_version: None,
            last_status: None,
            last_error: None,
            verified_sha256: None,
        }
    }

    fn write_skill(root: &Path, name: &str) {
        let skill_dir = root.join("skills").join(name);
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: Demo skill\n---\n"),
        )
        .unwrap();
    }

    #[test]
    fn discovers_enabled_plugin_skills() {
        let temp = TempDir::new().unwrap();
        let install_path = temp.path().join("installed").join("demo");
        write_skill(&install_path, "demo-skill");

        let store = PluginStore::new(temp.path().join("store"));
        store.save(&metadata("demo", install_path)).unwrap();

        let skills = discover_plugin_skills(&store).unwrap();
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].provider_name, "demo");
        assert_eq!(skills[0].name, "demo-skill");
    }

    #[test]
    fn root_skill_is_named_after_a_valid_plugin_name() {
        let temp = TempDir::new().unwrap();
        let install_path = temp.path().join("installed").join("demo");
        fs::create_dir_all(&install_path).unwrap();
        fs::write(install_path.join("SKILL.md"), "---\nname: demo\n---\n").unwrap();

        let store = PluginStore::new(temp.path().join("store"));
        store.save(&metadata("demo", install_path)).unwrap();

        let skills = discover_plugin_skills(&store).unwrap();
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].name, "demo");
    }

    #[test]
    fn invalid_skill_names_are_skipped_and_reported_and_others_still_install() {
        let temp = TempDir::new().unwrap();
        // A root skill named after a plugin whose name is not a skill name,
        // a `skills/` directory with such a name, and a directory that holds
        // no skill at all.
        let odd_path = temp.path().join("installed").join("Demo_Plugin");
        fs::create_dir_all(odd_path.join("skills/.cache")).unwrap();
        fs::write(odd_path.join("SKILL.md"), "---\nname: demo\n---\n").unwrap();
        write_skill(&odd_path, "Bad_Name");
        let other_path = temp.path().join("installed").join("other");
        write_skill(&other_path, "other-skill");

        let store_root = temp.path().join("store");
        let store = PluginStore::new(&store_root);
        store.save(&metadata("Demo_Plugin", odd_path)).unwrap();
        store.save(&metadata("other", other_path)).unwrap();

        let report = install_available_skills(&PluginSkillInstallOptions {
            store_root,
            skill_options: SkillInstallOptions {
                home_dir: temp.path().join("home"),
                agents: vec![SkillAgent::Global],
                detected_only: false,
                dry_run: true,
                force: false,
            },
        })
        .unwrap();

        let installed: Vec<_> = report
            .actions
            .iter()
            .map(|action| action.skill_name.as_str())
            .collect();
        assert_eq!(installed, ["other-skill"]);
        let mut skipped: Vec<_> = report
            .skipped
            .iter()
            .map(|skipped| {
                assert!(skipped.reason.contains("not a valid skill name"));
                (skipped.provider_name.as_str(), skipped.skill_name.as_str())
            })
            .collect();
        skipped.sort();
        assert_eq!(
            skipped,
            [("Demo_Plugin", "Bad_Name"), ("Demo_Plugin", "Demo_Plugin")]
        );
    }

    /// Install the skills of a plugin `demo` that lives in `install_path`.
    #[cfg(unix)]
    fn install_demo_skills(temp: &TempDir, install_path: PathBuf) -> (SkillInstallReport, PathBuf) {
        let store_root = temp.path().join("store");
        PluginStore::new(&store_root)
            .save(&metadata("demo", install_path))
            .unwrap();
        let home_dir = temp.path().join("home");
        let report = install_available_skills(&PluginSkillInstallOptions {
            store_root,
            skill_options: SkillInstallOptions {
                home_dir: home_dir.clone(),
                agents: vec![SkillAgent::Global],
                detected_only: false,
                dry_run: false,
                force: false,
            },
        })
        .unwrap();
        (report, home_dir.join(".agents/skills"))
    }

    #[cfg(unix)]
    #[test]
    fn links_that_stay_inside_the_plugin_are_installed_as_what_they_point_to() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        let plugin = temp.path().join("installed/demo");
        fs::create_dir_all(plugin.join("skills/linked-files")).unwrap();
        fs::create_dir_all(plugin.join("shared")).unwrap();
        fs::write(plugin.join("shared/SKILL.md"), "shared skill").unwrap();
        symlink("../shared", plugin.join("skills/linked-skill")).unwrap();
        symlink(
            "../../shared/SKILL.md",
            plugin.join("skills/linked-files/SKILL.md"),
        )
        .unwrap();
        symlink(
            "../../shared",
            plugin.join("skills/linked-files/references"),
        )
        .unwrap();

        let (report, installed) = install_demo_skills(&temp, plugin);

        assert_eq!(report.skipped, []);
        for file in [
            "linked-skill/SKILL.md",
            "linked-files/SKILL.md",
            "linked-files/references/SKILL.md",
        ] {
            let content = fs::read_to_string(installed.join(file));
            assert_eq!(content.ok().as_deref(), Some("shared skill"), "{file}");
        }
        // Copies, not links back into the plugin, which an update replaces.
        for copy in ["linked-skill", "linked-files/SKILL.md"] {
            assert!(!installed.join(copy).is_symlink(), "{copy}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn unusable_links_are_reported_and_only_skip_a_skill_without_its_skill_file() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        let outside = temp.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("SKILL.md"), "not the plugin's").unwrap();
        let plugin = temp.path().join("installed/demo");
        for name in ["good", "escaping-file", "looping", "broken", "broken-entry"] {
            write_skill(&plugin, name);
        }
        let skills = plugin.join("skills");
        symlink(&outside, skills.join("escaping-skill")).unwrap();
        symlink(outside.join("SKILL.md"), skills.join("escaping-file/notes")).unwrap();
        symlink(".", skills.join("looping/self")).unwrap();
        symlink("missing", skills.join("broken/notes")).unwrap();
        symlink("missing", skills.join("broken-skill")).unwrap();
        fs::remove_file(skills.join("broken-entry/SKILL.md")).unwrap();
        symlink("missing", skills.join("broken-entry/SKILL.md")).unwrap();

        let (report, installed) = install_demo_skills(&temp, plugin);

        let assert_reasons = |mut reported: Vec<SkippedSkill>, expected: [(&str, &str); 3]| {
            reported.sort_by(|left, right| left.skill_name.cmp(&right.skill_name));
            assert_eq!(reported.len(), expected.len(), "{reported:?}");
            for (skill, (name, reason)) in reported.iter().zip(expected) {
                assert_eq!(skill.skill_name, name);
                assert!(skill.reason.contains(reason), "{skill:?}");
            }
        };
        assert_reasons(
            report.skipped,
            [
                ("broken-entry", "broken-entry/SKILL.md does not resolve"),
                ("broken-skill", "broken-skill does not resolve"),
                ("escaping-skill", "escaping-skill leads outside"),
            ],
        );
        assert_reasons(
            report.incomplete,
            [
                ("broken", "broken/notes does not resolve"),
                ("escaping-file", "escaping-file/notes leads outside"),
                ("looping", "looping/self leads back"),
            ],
        );
        let mut installed: Vec<_> = fs::read_dir(installed)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        installed.sort();
        assert_eq!(installed, ["broken", "escaping-file", "good", "looping"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_broken_root_skill_link_is_skipped_and_reported() {
        let temp = TempDir::new().unwrap();
        let plugin = temp.path().join("installed/demo");
        fs::create_dir_all(&plugin).unwrap();
        std::os::unix::fs::symlink("missing", plugin.join("SKILL.md")).unwrap();

        let (report, _) = install_demo_skills(&temp, plugin);

        assert_eq!(report.skipped.len(), 1);
        assert_eq!(report.skipped[0].skill_name, "demo");
        assert!(report.skipped[0].reason.contains("does not resolve"));
    }

    #[test]
    fn root_skill_with_a_dot_name_written_into_metadata_is_skipped() {
        let temp = TempDir::new().unwrap();
        let install_path = temp.path().join("installed").join("demo");
        fs::create_dir_all(&install_path).unwrap();
        fs::write(install_path.join("SKILL.md"), "---\nname: demo\n---\n").unwrap();

        // `save` refuses `..`, but the store reads whatever name its metadata
        // file holds, so write that file by hand.
        let store_root = temp.path().join("store");
        let store = PluginStore::new(&store_root);
        store.save(&metadata("demo", install_path.clone())).unwrap();
        let metadata_file = store_root.join("demo").join("plugin-install.json");
        assert!(metadata_file.exists());
        fs::write(
            &metadata_file,
            serde_json::to_vec(&metadata("..", install_path)).unwrap(),
        )
        .unwrap();

        let discovered = collect_plugin_skills(&store).unwrap();
        assert!(discovered.skills.is_empty());
        assert_eq!(discovered.skipped.len(), 1);
        assert_eq!(discovered.skipped[0].skill_name, "..");
    }

    // APFS refuses file names that are not UTF-8, so macOS cannot create the
    // directory this test needs.
    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn a_skill_directory_name_that_is_not_utf8_is_reported_escaped() {
        use std::os::unix::ffi::OsStrExt;
        let temp = TempDir::new().unwrap();
        let install_path = temp.path().join("installed").join("demo");
        let name = std::ffi::OsStr::from_bytes(b"bad\xff");
        let skill_dir = install_path.join("skills").join(name);
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(skill_dir.join("SKILL.md"), "---\n---\n").unwrap();

        let store = PluginStore::new(temp.path().join("store"));
        store.save(&metadata("demo", install_path)).unwrap();

        let discovered = collect_plugin_skills(&store).unwrap();
        assert_eq!(discovered.skipped.len(), 1);
        assert_eq!(discovered.skipped[0].skill_name, r#""bad\xFF""#);
    }
}
