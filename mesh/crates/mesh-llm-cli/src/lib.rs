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
    clap_complete::generate(shell, &mut command, "mesh-llm", &mut script);
    String::from_utf8_lossy(&script).into_owned()
}

#[cfg(test)]
mod completions_tests {
    use super::shell_completions;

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
}
