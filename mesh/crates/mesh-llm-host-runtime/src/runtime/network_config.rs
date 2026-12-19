//! `[network]` settings that become runtime options on the mesh path.

use anyhow::Result;

use super::RuntimeOptions;
use crate::plugin::MeshConfig;

/// Load the config the mesh path runs from. A config named with `--config`
/// or `MESH_LLM_CONFIG` must exist: read as the defaults, a typo in its name
/// would start the node on the public relays instead of its
/// `network.iroh_relays` and `network.nostr_relays`.
pub(super) fn load_mesh_config(options: &RuntimeOptions) -> Result<MeshConfig> {
    mesh_llm_config::ensure_explicit_config_exists(options.config.as_deref())?;
    crate::plugin::load_config(options.config.as_deref())
}

/// Fill the relay lists from `network.iroh_relays` and `network.nostr_relays`.
/// A relay list on the command line replaces the configured one.
///
/// Called on the mesh path only. The early `--local-model-only` and
/// `--plugin` paths also apply the config (for audit logging), and
/// local-only validation rejects any relay list.
pub(super) fn apply_configured_relays(options: &mut RuntimeOptions, config: &MeshConfig) {
    if options.relay.is_empty() {
        options.relay = config.network.iroh_relays.clone();
    }
    if options.nostr_relay.is_empty() {
        options.nostr_relay = config.network.nostr_relays.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        initialize_early_topology_audit_logging_with, validate_local_model_only_options,
    };
    use super::*;

    fn config_with_relays() -> MeshConfig {
        let mut config = MeshConfig::default();
        config.network.iroh_relays = vec!["https://config-relay.example/".to_string()];
        config.network.nostr_relays = vec!["wss://config-nostr.example".to_string()];
        config
    }

    #[test]
    fn configured_relays_apply_unless_the_command_line_names_its_own() {
        let config = config_with_relays();

        let mut from_config = RuntimeOptions::default();
        apply_configured_relays(&mut from_config, &config);
        assert_eq!(from_config.relay, config.network.iroh_relays);
        assert_eq!(from_config.nostr_relay, config.network.nostr_relays);

        let mut from_cli = RuntimeOptions {
            relay: vec!["https://cli-relay.example/".to_string()],
            nostr_relay: vec!["wss://cli-nostr.example".to_string()],
            ..RuntimeOptions::default()
        };
        apply_configured_relays(&mut from_cli, &config);
        assert_eq!(
            from_cli.relay,
            vec!["https://cli-relay.example/".to_string()]
        );
        assert_eq!(
            from_cli.nostr_relay,
            vec!["wss://cli-nostr.example".to_string()]
        );
    }

    #[test]
    fn the_mesh_path_refuses_a_named_config_that_does_not_exist() {
        let directory = tempfile::tempdir().unwrap();
        let options = RuntimeOptions {
            config: Some(directory.path().join("privte.toml")),
            ..RuntimeOptions::default()
        };
        let error = format!("{:#}", load_mesh_config(&options).unwrap_err());
        assert!(error.contains("privte.toml does not exist"), "{error}");

        let config = directory.path().join("private.toml");
        std::fs::write(
            &config,
            "[network]\niroh_relays = ['https://relay.private.example/']\n",
        )
        .unwrap();
        let mut options = RuntimeOptions {
            config: Some(config),
            ..RuntimeOptions::default()
        };
        let loaded = load_mesh_config(&options).unwrap();
        apply_configured_relays(&mut options, &loaded);
        assert_eq!(options.relay, ["https://relay.private.example/"]);
    }

    #[test]
    fn configured_relays_do_not_stop_a_local_model_only_start() {
        let config = config_with_relays();
        let mut options = RuntimeOptions {
            local_model_only: true,
            model: vec!["/models/model.gguf".into()],
            ..RuntimeOptions::default()
        };

        // The early audit path applies the config before local-only validation.
        initialize_early_topology_audit_logging_with(
            &mut options,
            || Ok(config.clone()),
            |_| Ok(()),
        )
        .expect("early audit initialization succeeds");
        assert!(options.relay.is_empty());
        assert!(options.nostr_relay.is_empty());
        validate_local_model_only_options(&options).expect("configured relays are not CLI relays");

        let mut from_cli = RuntimeOptions {
            relay: vec!["https://cli-relay.example/".to_string()],
            ..options
        };
        initialize_early_topology_audit_logging_with(
            &mut from_cli,
            || Ok(config.clone()),
            |_| Ok(()),
        )
        .expect("early audit initialization succeeds");
        assert!(validate_local_model_only_options(&from_cli).is_err());
    }
}
