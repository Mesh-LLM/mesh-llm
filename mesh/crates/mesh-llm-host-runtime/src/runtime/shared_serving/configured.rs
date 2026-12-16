//! Adapt local launch configuration to the shared model host behind `serve`.

use anyhow::{Context, Result, ensure};
use mesh_llm_config::memberships::MembershipsConfig;

use super::{ServingMembershipConfig, SharedServingConfig, run_shared_serving};
use crate::runtime::RuntimeOptions;

/// Validate all local launch inputs before native initialization or state writes.
pub(crate) fn load(options: &RuntimeOptions) -> Result<(SharedServingConfig, u16)> {
    let path = options
        .memberships_config
        .as_deref()
        .context("missing memberships config")?;
    ensure!(
        options.gguf.len() == 1,
        "configured memberships require exactly one local GGUF"
    );
    let manifest = MembershipsConfig::load(path)?;
    let relays = membership_relays(options, manifest.lan_only)?;
    let config = SharedServingConfig {
        model_path: options.gguf[0].clone(),
        model_id: manifest.model_id,
        state_dir: manifest.state_dir,
        context_size: options.ctx_size.unwrap_or(manifest.context_size),
        gpu_layers: manifest.gpu_layers,
        concurrency: options.parallel.unwrap_or(manifest.concurrency),
        queue_capacity: manifest.queue_capacity,
        membership_queue_capacity: manifest.membership_queue_capacity,
        lan_only: manifest.lan_only,
        relays,
        bind_ip: manifest.bind_ip,
        memberships: manifest
            .memberships
            .into_iter()
            .map(|member| ServingMembershipConfig {
                name: member.name,
                token_file: member.join_token_file,
                trust_store: member.trust_store,
                owner_key: member.owner_key,
            })
            .collect(),
    };
    config.validate()?;
    Ok((config, manifest.management_port))
}

/// The iroh relays every membership attaches through: `--relay` when given,
/// otherwise `network.iroh_relays` from the mesh config. A LAN-only manifest
/// turns relays off, so naming any there is refused rather than ignored.
fn membership_relays(options: &RuntimeOptions, lan_only: bool) -> Result<Vec<String>> {
    let relays = if options.relay.is_empty() {
        crate::plugin::load_config(options.config.as_deref())?
            .network
            .iroh_relays
    } else {
        options.relay.clone()
    };
    ensure!(
        !lan_only || relays.is_empty(),
        "the memberships config is LAN-only, which turns iroh relays off; \
         remove network.iroh_relays (or --relay), or set lan_only = false"
    );
    Ok(relays)
}

pub(crate) async fn run(options: &RuntimeOptions) -> Result<()> {
    let (config, management_port) = load(options)?;
    run_shared_serving(config, management_port).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_membership_token_fails_before_state_creation() {
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("model.gguf");
        let manifest = directory.path().join("memberships.toml");
        std::fs::write(&model, b"GGUF").unwrap();
        std::fs::write(directory.path().join("work.token"), "SECRET_INVALID_TOKEN").unwrap();
        std::fs::write(&manifest, "version=1\nmodel_id='shared'\nstate_dir='state'\n[[memberships]]\nname='work'\njoin_token_file='work.token'").unwrap();
        let options = RuntimeOptions {
            gguf: vec![model],
            memberships_config: Some(manifest),
            ..RuntimeOptions::default()
        };
        let error = load(&options).unwrap_err().to_string();
        assert!(error.contains("invalid membership join token"));
        assert!(!error.contains("SECRET_INVALID_TOKEN"));
        assert!(!directory.path().join("state").exists());
    }

    fn relay_fixture(lan_only: bool) -> (tempfile::TempDir, RuntimeOptions) {
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("model.gguf");
        let manifest = directory.path().join("memberships.toml");
        let mesh_config = directory.path().join("config.toml");
        std::fs::write(&model, b"GGUF").unwrap();
        std::fs::write(
            &mesh_config,
            "[network]\niroh_relays = ['https://relay.private.example/']\n",
        )
        .unwrap();
        std::fs::write(
            &manifest,
            format!("version=1\nmodel_id='shared'\nstate_dir='state'\nlan_only={lan_only}\n"),
        )
        .unwrap();
        let options = RuntimeOptions {
            gguf: vec![model],
            memberships_config: Some(manifest),
            config: Some(mesh_config),
            ..RuntimeOptions::default()
        };
        (directory, options)
    }

    #[test]
    fn memberships_attach_through_the_configured_relays() {
        let (_directory, options) = relay_fixture(false);
        assert_eq!(
            membership_relays(&options, false).unwrap(),
            ["https://relay.private.example/"]
        );

        let options = RuntimeOptions {
            relay: vec!["https://relay.cli.example/".to_string()],
            ..options
        };
        assert_eq!(
            membership_relays(&options, false).unwrap(),
            ["https://relay.cli.example/"]
        );
    }

    #[test]
    fn a_lan_only_manifest_refuses_configured_relays() {
        let (_directory, options) = relay_fixture(true);
        let error = membership_relays(&options, true).unwrap_err().to_string();
        assert!(error.contains("LAN-only"), "{error}");

        let options = RuntimeOptions {
            config: Some(_directory.path().join("absent.toml")),
            ..options
        };
        assert!(membership_relays(&options, true).unwrap().is_empty());
    }
}
