//! When `mesh-llm` runs the proof-of-work built-in, and with which flags.

use anyhow::{Context, Result, ensure};
use mesh_llm_config::{
    PluginConfigSchema, PluginSchemaAvailability, PluginSettingConstraint, PluginSettingSchema,
    PluginValueKind, PluginValueSchema, SUPPORTED_PLUGIN_CONFIG_SCHEMA_VERSION,
};
use mesh_llm_plugin::MeshVisibility;
use mesh_llm_proof_of_work_plugin::{DEFAULT_BITS, MAX_BITS};

use super::config::{
    ExternalPluginSpec, PluginConfigEntry, PluginHostMode, ResolvedPlugins, builtin_plugin_spec,
};

pub const PROOF_OF_WORK_PLUGIN_ID: &str = mesh_llm_proof_of_work_plugin::PLUGIN_ID;

/// The built-in has no installed manifest, so config validation takes its
/// one setting from here.
pub(super) fn config_schema() -> PluginSchemaAvailability {
    PluginSchemaAvailability::Available(PluginConfigSchema {
        plugin_name: PROOF_OF_WORK_PLUGIN_ID.into(),
        schema_version: SUPPORTED_PLUGIN_CONFIG_SCHEMA_VERSION,
        allow_unvalidated_config: false,
        settings: vec![PluginSettingSchema {
            key: "bits".into(),
            value_schema: PluginValueSchema {
                kind: PluginValueKind::Float,
                enum_values: Vec::new(),
                items: None,
                object_properties: Vec::new(),
                allow_additional_properties: false,
            },
            required: false,
            default_json: Some(DEFAULT_BITS.to_string()),
            constraints: vec![PluginSettingConstraint::Range {
                min: Some("0".into()),
                max: Some(MAX_BITS.to_string()),
            }],
            description: Some(
                "Bits of proof of work this node requires of providers and mines to".into(),
            ),
            control_behavior: None,
        }],
    })
}

/// What the operator's `[[plugin]]` entry for the built-in sets.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Configured {
    /// Only an explicit `enabled` decides whether it runs, so an entry that
    /// just sets `bits` keeps the default.
    pub enabled: Option<bool>,
    /// `[plugin.settings] bits`: both what this node requires of providers and
    /// what it mines to, so a mesh can raise its requirement.
    pub bits: Option<f64>,
}

/// Rejects anything else, so a typo fails the start instead of leaving the
/// node without the verifier.
pub(super) fn configured(entry: &PluginConfigEntry) -> Result<Configured> {
    ensure!(
        entry.command.is_none()
            && entry.args.is_empty()
            && entry.models.is_none()
            && entry.startup.is_default()
            && entry.settings.keys().all(|key| key == "bits"),
        "Plugin '{PROOF_OF_WORK_PLUGIN_ID}' is served by mesh-llm itself; only `enabled` and `settings.bits` may be set"
    );
    let bits = entry
        .settings
        .get("bits")
        .map(|value| {
            let bits = value
                .as_float()
                .or_else(|| {
                    value
                        .as_integer()
                        .and_then(|n| u8::try_from(n).ok())
                        .map(f64::from)
                })
                .context("`settings.bits` of 'proof-of-work' must be a number")?;
            ensure!(
                (0.0..=MAX_BITS).contains(&bits),
                "`settings.bits` of 'proof-of-work' must be between 0 and {MAX_BITS}"
            );
            Ok(bits)
        })
        .transpose()?;
    Ok(Configured {
        enabled: entry.enabled,
        bits,
    })
}

/// Runs on the public mesh unless the operator turned it off, and on any
/// mesh where the operator turned it on.
pub(super) fn runs(configured: Option<bool>, host_mode: PluginHostMode) -> bool {
    configured.unwrap_or(host_mode.mesh_visibility == MeshVisibility::Public)
}

pub(super) fn spec(bits: Option<f64>) -> Result<ExternalPluginSpec> {
    let args: Vec<String> = bits
        .map(|bits| format!("--bits={bits}"))
        .into_iter()
        .collect();
    builtin_plugin_spec(PROOF_OF_WORK_PLUGIN_ID, &args)
}

/// A node that may serve models, standby nodes included, mines its own
/// proof; a client only verifies.
pub fn mine_unless_client(resolved: &mut ResolvedPlugins, client: bool) {
    if client {
        return;
    }
    for spec in resolved
        .externals
        .iter_mut()
        .filter(|spec| spec.name == PROOF_OF_WORK_PLUGIN_ID)
    {
        spec.args.push("--plugin-arg=--mine".into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(mesh_visibility: MeshVisibility) -> PluginHostMode {
        PluginHostMode { mesh_visibility }
    }

    #[test]
    fn runs_on_the_public_mesh_unless_turned_off() {
        assert!(runs(None, mode(MeshVisibility::Public)));
        assert!(!runs(None, mode(MeshVisibility::Private)));
        assert!(!runs(Some(false), mode(MeshVisibility::Public)));
        assert!(runs(Some(true), mode(MeshVisibility::Private)));
    }

    fn entry(toml: &str) -> PluginConfigEntry {
        toml::from_str(&format!("name = \"{PROOF_OF_WORK_PLUGIN_ID}\"\n{toml}")).unwrap()
    }

    #[test]
    fn the_entry_sets_whether_it_runs_and_the_bits() {
        assert_eq!(configured(&entry("")).unwrap(), Configured::default());
        let set = configured(&entry("enabled = true\nsettings = { bits = 44 }")).unwrap();
        assert_eq!(
            set,
            Configured {
                enabled: Some(true),
                bits: Some(44.0)
            }
        );
        let fraction = configured(&entry("settings = { bits = 42.5 }")).unwrap();
        assert_eq!(fraction.bits, Some(42.5));
        assert_eq!(fraction.enabled, None);
        assert!(
            spec(Some(44.0))
                .unwrap()
                .args
                .contains(&"--plugin-arg=--bits=44".to_string())
        );
    }

    #[test]
    fn config_validation_checks_bits_against_the_built_in_schema() {
        let validate = |settings: &str| {
            let config: super::super::config::MeshConfig = toml::from_str(&format!(
                "[[plugin]]\nname = \"{PROOF_OF_WORK_PLUGIN_ID}\"\nsettings = {{ {settings} }}"
            ))
            .unwrap();
            super::super::config::validate_config_with_plugin_command_manifests(&config, None)
        };
        validate("bits = 44").unwrap();
        validate("bits = 42.5").unwrap();
        assert!(validate("bits = 65").is_err());
        assert!(validate("bits = \"44\"").is_err());
        assert!(validate("gpu_share = 0.5").is_err());
    }

    #[test]
    fn anything_else_in_the_entry_is_rejected() {
        for bad in [
            "settings = { bits = 65 }",
            "settings = { bits = -1 }",
            "settings = { bits = \"44\" }",
            "settings = { gpu_share = 0.5 }",
            "args = [\"--bits=44\"]",
            "command = \"/bin/miner\"",
        ] {
            assert!(configured(&entry(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn mines_unless_a_client() {
        let mut resolved = ResolvedPlugins {
            externals: vec![spec(None).unwrap()],
            inactive: Vec::new(),
        };
        let args = |resolved: &ResolvedPlugins| resolved.externals[0].args.clone();
        mine_unless_client(&mut resolved, true);
        assert!(!args(&resolved).contains(&"--plugin-arg=--mine".to_string()));
        mine_unless_client(&mut resolved, false);
        assert!(args(&resolved).contains(&"--plugin-arg=--mine".to_string()));
    }
}
