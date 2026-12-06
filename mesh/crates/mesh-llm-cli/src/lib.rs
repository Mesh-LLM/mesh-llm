#![forbid(unsafe_code)]

pub mod agent_config;
pub mod benchmark;
pub mod inventory;
pub mod memberships;
pub mod models;
pub mod pager;
pub mod parser;
pub mod runtime;
pub mod shell;

pub use mesh_llm_events::LogFormat;

pub use inventory::{
    CLI_INVENTORY_SCHEMA_VERSION, CliInventory, InventoryNode, InventoryNodeKind,
    build_cli_inventory, check_cli_inventory, cli_inventory_json, serialize_cli_inventory,
    write_cli_inventory,
};

pub use parser::{
    AnalyticsCommand, AuthCommand, BinaryFlavor, Cli, Command, ConfigCommand, DiscoverArgs,
    DiscoveryScope, DoctorCommand, GpuCommand, JoiningOptions, KvCacheCommand, KvCacheOptions,
    LoggingOptions, MeshDiscoveryMode, MeshGuardrailCliMode, MeshPolicyOptions, ModelPrepareArgs,
    NetworkOptions, NodeModeOptions, NormalizedRuntimeArgs, OwnerOptions, PlacementOptions,
    PluginCommand, PrivateCommand, RuntimeSurface, ServingOptions, ServingStrategyCli, SetupArgs,
    SkillAgentArg, SkillCommand, SpeculativeOptions, TrustCommand, TrustPolicy, UninstallArgs,
    legacy_runtime_surface_warning, normalize_runtime_surface_args, raw_args_invoke_analytics,
    validate_discovery_mode_args,
};

use clap::CommandFactory;

/// Generate a shell completion script for this CLI. Pure offline reflection of
/// the command tree — no network, no filesystem access beyond stdio.
#[must_use]
pub fn shell_completions(shell: clap_complete::Shell) -> String {
    let mut command = Cli::command();
    command.build();
    let mut script = Vec::new();
    let bin_name = command.get_name().to_owned();
    clap_complete::generate(shell, &mut command, &bin_name, &mut script);
    String::from_utf8_lossy(&script).into_owned()
}

#[cfg(test)]
mod completions_tests {
    use super::{Cli, shell_completions};
    use clap::CommandFactory;

    #[test]
    fn bash_completions_reflect_the_command_tree() {
        let script = shell_completions(clap_complete::Shell::Bash);
        assert!(
            script.contains("compgen"),
            "bash script should contain the compgen helper, got: {} chars",
            script.len()
        );
        assert!(script.contains("mesh-llm"));
        // Every surface command the user can complete must appear in the
        // generated function list.
        for command in ["serve", "client", "models", "plugins", "runtime"] {
            assert!(script.contains(command), "{command} missing from script");
        }
    }

    #[test]
    fn zsh_completions_reflect_the_command_tree() {
        let script = shell_completions(clap_complete::Shell::Zsh);
        assert!(
            script.contains("_mesh-llm"),
            "zsh script should define the completion function, got: {} chars",
            script.len()
        );
        assert!(script.contains("models"));
    }

    /// Every built subcommand must appear in the generated script: generation
    /// reflects the tree automatically, so the realistic regression is a
    /// partial build silently dropping a subtree. Iterating the live command
    /// names keeps this pin current without edits as commands are added.
    #[test]
    fn bash_completions_cover_every_built_subcommand() {
        let script = shell_completions(clap_complete::Shell::Bash);
        let mut command = Cli::command();
        command.build();
        let names: Vec<String> = command
            .get_subcommands()
            .map(|subcommand| subcommand.get_name().to_string())
            .collect();
        assert!(
            names.len() >= 20,
            "the tree this test pins should stay substantial, got: {names:?}"
        );
        for name in &names {
            assert!(
                script.contains(name),
                "subcommand {name} missing from the bash completion script"
            );
        }
    }

    /// All five exposed generators must keep producing output: a clap_complete
    /// upgrade that breaks one shell would otherwise stay green.
    #[test]
    fn every_supported_shell_generator_produces_a_script() {
        let cases = [
            (clap_complete::Shell::Bash, "compgen"),
            (clap_complete::Shell::Zsh, "_mesh-llm"),
            (clap_complete::Shell::Fish, "complete"),
            (
                clap_complete::Shell::PowerShell,
                "Register-ArgumentCompleter",
            ),
            (clap_complete::Shell::Elvish, "edit:completion"),
        ];
        for (shell, marker) in cases {
            let script = shell_completions(shell);
            assert!(
                !script.is_empty() && script.contains(marker),
                "{shell} script should be non-empty and contain {marker:?}, got: {} chars",
                script.len()
            );
        }
    }

    /// Closing the read end early (the `source <(…)` pattern) must not turn
    /// into an error for the user. The tolerance lives in the dispatcher's
    /// writer-injected helper (`print_shell_completions_into` in the
    /// mesh-llm crate), which carries its own test; the generator here only
    /// has to produce the complete script before any write happens.
    #[test]
    fn generation_completes_before_any_write_can_fail() {
        let script = shell_completions(clap_complete::Shell::Bash);
        assert!(
            script.contains("compgen") && script.ends_with('\n'),
            "generation must finish on its own buffer, got: {} chars",
            script.len()
        );
    }
}
