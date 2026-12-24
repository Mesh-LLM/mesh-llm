use super::{BackgroundNodeOptions, client_args};
use clap::Parser;
use mesh_llm_cli::Cli;

/// The child's arguments for a launcher invoked as `argv`.
fn child_args(argv: &[&str], port: u16, console_port: Option<u16>) -> Vec<String> {
    let cli = Cli::parse_from(argv);
    let options = BackgroundNodeOptions {
        joining: &cli.joining,
        config: cli.config.as_deref(),
    };
    client_args(port, console_port, options)
        .into_iter()
        .map(|arg| arg.into_string().expect("UTF-8 argument"))
        .collect()
}

#[test]
fn child_without_joining_flags_auto_joins_over_nostr() {
    assert_eq!(
        child_args(&["mesh-llm", "goose"], 9337, Some(3131)),
        [
            "client",
            "--auto",
            "--port",
            "9337",
            "--console",
            "3131",
            "--mesh-discovery-mode",
            "nostr",
        ]
    );
}

#[test]
fn child_keeps_the_mdns_discovery_mode() {
    assert_eq!(
        child_args(
            &["mesh-llm", "--mesh-discovery-mode", "mdns", "claude"],
            9337,
            Some(3131),
        ),
        [
            "client",
            "--auto",
            "--port",
            "9337",
            "--console",
            "3131",
            "--mesh-discovery-mode",
            "mdns",
        ]
    );
}

#[test]
fn child_keeps_every_join_token_in_order() {
    assert_eq!(
        child_args(
            &["mesh-llm", "--join", "token-a", "-j", "token-b", "pi"],
            9447,
            None,
        ),
        [
            "client",
            "--auto",
            "--port",
            "9447",
            "--mesh-discovery-mode",
            "nostr",
            "--join",
            "token-a",
            "--join",
            "token-b",
        ]
    );
}

#[test]
fn child_keeps_join_files_and_the_mode_together() {
    assert_eq!(
        child_args(
            &[
                "mesh-llm",
                "--mesh-discovery-mode",
                "mdns",
                "--join-file",
                "invite.token",
                "opencode",
            ],
            9337,
            None,
        ),
        [
            "client",
            "--auto",
            "--port",
            "9337",
            "--mesh-discovery-mode",
            "mdns",
            "--join-file",
            "invite.token",
        ]
    );
}

#[test]
fn child_reads_the_config_named_on_the_command_line() {
    let args = child_args(
        &["mesh-llm", "--config", "my mesh.toml", "claude"],
        9337,
        Some(3131),
    );
    assert!(
        args.windows(2)
            .any(|pair| pair == ["--config", "my mesh.toml"])
    );

    let argv = std::iter::once("mesh-llm".to_string()).chain(args);
    let child = Cli::parse_from(mesh_llm_cli::normalize_runtime_surface_args(argv).normalized);
    assert!(child.node.client);
    assert_eq!(child.config.as_deref(), Some("my mesh.toml".as_ref()));
}
