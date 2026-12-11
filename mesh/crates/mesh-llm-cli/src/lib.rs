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

use crate::inventory::runtime_surface_allows_arg;
use clap::{Arg, CommandFactory};

/// Generate a shell completion script for this CLI. Pure offline reflection of
/// the command tree — no network, no filesystem access beyond stdio.
#[must_use]
pub fn shell_completions(shell: clap_complete::Shell) -> String {
    let mut command = completion_command();
    let mut script = Vec::new();
    let bin_name = command.get_name().to_owned();
    clap_complete::generate(shell, &mut command, &bin_name, &mut script);
    let script = String::from_utf8_lossy(&script).into_owned();
    match shell {
        clap_complete::Shell::Bash => align_bash_subcommand_labels(&script, &bin_name),
        _ => script,
    }
}

/// The command tree completions are generated from: the CLI with the runtime
/// options projected onto `serve` and `client`.
fn completion_command() -> clap::Command {
    let mut command = Cli::command();
    project_runtime_options(&mut command);
    command.build();
    command
}

/// Give `serve` and `client` the root options their runtime surface accepts.
///
/// The parser meets `mesh-llm serve --model …` and `mesh-llm client --auto`
/// through argv normalization, so its own `serve` and `client` variants carry
/// no arguments. Completion cannot normalize what the user is typing, so each
/// surface takes the root options the CLI inventory lets it keep. A root
/// option that is already global reaches every subcommand on its own.
fn project_runtime_options(command: &mut clap::Command) {
    for (name, surface) in [
        ("serve", RuntimeSurface::Serve),
        ("client", RuntimeSurface::Client),
    ] {
        let options: Vec<Arg> = command
            .get_arguments()
            .filter(|option| !option.is_positional() && !option.is_global_set())
            .filter(|option| runtime_surface_allows_arg(surface, option))
            .cloned()
            .collect();
        if let Some(subcommand) = command.find_subcommand_mut(name) {
            *subcommand = std::mem::take(subcommand).args(options);
        }
    }
}

/// `clap_complete` builds a Bash subcommand's dispatch key from the binary
/// name with each `-` doubled, but its `case` label from the command path with
/// each `-` turned into `__subcmd__`. For `mesh-llm` the two never meet
/// (`mesh__llm__subcmd__models` against `mesh__subcmd__llm__subcmd__models`),
/// so no subcommand branch is ever selected. Rewrite each label to the key the
/// dispatch assigns. The test that calls the generated function is what shows
/// when a newer `clap_complete` makes this rewrite unnecessary.
fn align_bash_subcommand_labels(script: &str, bin_name: &str) -> String {
    const SUBCOMMAND: &str = "__subcmd__";
    let label_prefix = bin_name.replace('-', SUBCOMMAND);
    let key_prefix = bin_name.replace('-', "__");
    script
        .split_inclusive('\n')
        .map(|line| {
            let body = line.trim_end_matches('\n');
            let trimmed = body.trim_start();
            if !trimmed.starts_with(&label_prefix) || !trimmed.ends_with(')') {
                return line.to_owned();
            }
            let indent = &body[..body.len() - trimmed.len()];
            let newline = &line[body.len()..];
            format!(
                "{indent}{key_prefix}{}{newline}",
                &trimmed[label_prefix.len()..]
            )
        })
        .collect()
}

#[cfg(test)]
mod completions_tests {
    use super::{Cli, completion_command, shell_completions};
    use clap::CommandFactory;

    /// The candidates the generated Bash function offers for `words`, with the
    /// cursor on the last word. The function runs the way Bash's completion
    /// machinery calls it. `None` where no `bash` is on `PATH`.
    #[cfg(unix)]
    fn bash_candidates(words: &[&str]) -> Option<Vec<String>> {
        use std::io::Write;
        use std::process::{Command, Stdio};
        const HARNESS: &str = r#"eval "$(cat)"
COMP_WORDS=("$@")
COMP_CWORD=$((${#COMP_WORDS[@]} - 1))
cur="${COMP_WORDS[COMP_CWORD]}"
prev=""
[ "$COMP_CWORD" -gt 0 ] && prev="${COMP_WORDS[COMP_CWORD - 1]}"
_mesh__llm "${COMP_WORDS[0]}" "$cur" "$prev"
if [ "${#COMPREPLY[@]}" -gt 0 ]; then printf '%s\n' "${COMPREPLY[@]}"; fi
"#;
        let mut bash = Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-c",
                HARNESS,
                "mesh-llm-completion-test",
            ])
            // A noninteractive Bash reads `BASH_ENV` even with `--noprofile
            // --norc`; a startup message in the inherited file would land in
            // the candidates and fail the exact assertions.
            .env_remove("BASH_ENV")
            .args(words)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .ok()?;
        bash.stdin
            .take()?
            .write_all(shell_completions(clap_complete::Shell::Bash).as_bytes())
            .ok()?;
        let output = bash.wait_with_output().ok()?;
        assert!(
            output.status.success(),
            "the Bash completion harness failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Some(
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .map(str::to_owned)
                .collect(),
        )
    }

    /// `clap_complete` names a subcommand's Bash dispatch key and its `case`
    /// label differently for a binary name with a hyphen, and no substring
    /// check can see that: the script still mentions every command while
    /// nested completion offers nothing.
    #[cfg(unix)]
    #[test]
    fn bash_completion_function_dispatches_into_nested_subcommands() {
        let Some(candidates) = bash_candidates(&["mesh-llm", "models", "se"]) else {
            return;
        };
        assert_eq!(
            candidates,
            ["search"],
            "nested completion must reach the subcommand branch"
        );
        // A hyphenated subcommand name goes through the same rewrite.
        assert_eq!(
            bash_candidates(&["mesh-llm", "kv-cache", "pr"]).expect("bash ran once"),
            ["prune"]
        );
        assert_eq!(
            bash_candidates(&["mesh-llm", "kv-cache", "prune", "--tar"]).expect("bash ran once"),
            ["--target"]
        );
    }

    #[cfg(unix)]
    #[test]
    fn bash_completion_function_offers_the_runtime_surface_options() {
        let Some(serve) = bash_candidates(&["mesh-llm", "serve", "--mod"]) else {
            return;
        };
        assert_eq!(serve, ["--model"]);
        let client =
            |word: &str| bash_candidates(&["mesh-llm", "client", word]).expect("bash ran once");
        assert!(client("--au").contains(&"--auto".to_owned()));
        assert!(
            client("--mod").is_empty(),
            "client mode has no local model to load"
        );
    }

    /// The options come from the same filter the CLI inventory uses, and
    /// unrelated subcommands stay as they are so root options do not become
    /// global.
    #[test]
    fn completion_tree_projects_runtime_options_onto_serve_and_client() {
        let command = completion_command();
        let options = |name: &str| {
            let subcommand = command.find_subcommand(name).expect("subcommand");
            subcommand
                .get_arguments()
                .filter_map(|argument| argument.get_long())
                .collect::<Vec<_>>()
        };
        assert!(options("serve").contains(&"model"));
        assert!(options("client").contains(&"auto"));
        assert!(!options("client").contains(&"model"));
        assert!(!options("models").contains(&"model"));
    }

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
