use clap::Subcommand;
use std::path::PathBuf;

use crate::MeshGuardrailCliMode;

#[derive(Subcommand, Debug)]
pub enum RuntimeCommand {
    /// List available or locally discoverable native runtimes.
    List {
        /// List release-manifest or bundled runtimes instead of installed runtimes.
        #[arg(long, conflicts_with = "installed")]
        available: bool,
        /// List locally discoverable native runtimes. This is the default.
        #[arg(long, conflicts_with = "available")]
        installed: bool,
        /// Release manifest JSON to inspect.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Packaged native runtime directory to inspect. Repeatable.
        #[arg(long = "bundle-dir")]
        bundle_dirs: Vec<PathBuf>,
        /// Override the native runtime cache root.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Install the recommended native runtime, or an explicit flavor/runtime ID.
    Install {
        /// Optional runtime flavor or native runtime ID. Omit to install the recommended runtime.
        runtime: Option<String>,
        /// Release manifest JSON to resolve against.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Packaged native runtime directory to install from. Repeatable.
        #[arg(long = "bundle-dir")]
        bundle_dirs: Vec<PathBuf>,
        /// Override the native runtime cache root.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Remove an installed native runtime.
    Remove {
        /// Native runtime ID to remove.
        native_runtime_id: String,
        /// Runtime release. Defaults to the Skippy release required by this build.
        #[arg(long)]
        mesh_version: Option<String>,
        /// Override the native runtime cache root.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Prune old native runtimes from the cache.
    Prune {
        /// Remove every runtime not matching the active runtime release.
        #[arg(long)]
        active_only: bool,
        /// Override the active runtime release. Defaults to the required Skippy release.
        #[arg(long)]
        mesh_version: Option<String>,
        /// Override the native runtime cache root.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show local model status on a running mesh-llm instance.
    #[command(hide = true)]
    Status {
        /// Console/API port of the running mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
    },
    /// Show the local-only owner-control bootstrap policy for a running mesh-llm instance.
    #[command(hide = true)]
    Bootstrap {
        /// Console/API port of the running mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print the raw JSON payload.
        #[arg(long)]
        json: bool,
    },
    /// Fetch config from a remote owner-control endpoint through the local management API.
    #[command(hide = true)]
    GetConfig {
        /// Explicit owner-control endpoint token for the target node.
        #[arg(long)]
        endpoint: String,
        /// Console/API port of the local mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print the raw JSON payload.
        #[arg(long)]
        json: bool,
    },
    /// Scan and refresh inventory on a remote owner-control endpoint.
    ScanRefresh {
        /// Explicit owner-control endpoint token for the target node.
        #[arg(long)]
        endpoint: String,
        /// Console/API port of the local mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print the raw JSON payload.
        #[arg(long)]
        json: bool,
    },
    /// Load a model on a remote node through owner-control.
    ///
    /// Single-node mode: provide `--endpoint` to target one node directly.
    /// Fleet mode: use `--fleet` to fan out to all admitted mesh peers via
    /// `POST /api/runtime/control/fleet`. Narrow the target set with
    /// `--role Worker|Host` or `--node <id-prefix>`. Use `--dry-run` with
    /// `--fleet` to preview targets without executing.
    LoadModel {
        /// Explicit owner-control endpoint token for the target node.
        /// Mutually exclusive with --fleet.
        #[arg(long, conflicts_with = "fleet", required_unless_present = "fleet")]
        endpoint: Option<String>,
        /// Model canonical reference to load.
        #[arg(long)]
        model: String,
        /// Optional runtime profile to apply.
        #[arg(long)]
        profile: Option<String>,
        /// Fan out to all peers in the mesh (requires owner-control bearer).
        #[arg(long, conflicts_with = "endpoint")]
        fleet: bool,
        /// Filter fleet targets by role (repeatable; Worker|Host). Ignored without --fleet.
        #[arg(long = "role")]
        fleet_role_filter: Vec<String>,
        /// Filter fleet targets by node ID prefix (repeatable). Ignored without --fleet.
        #[arg(long = "node")]
        fleet_node_filter: Vec<String>,
        /// Print targets without executing (dry run). Requires --fleet.
        #[arg(long, requires = "fleet", conflicts_with = "endpoint")]
        dry_run: bool,
        /// Console/API port of the local mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Unload a model on a remote node through owner-control.
    ///
    /// Single-node mode: provide `--endpoint` to target one node directly.
    /// Fleet mode: use `--fleet` to fan out to all admitted mesh peers via
    /// `POST /api/runtime/control/fleet`. Narrow the target set with
    /// `--role Worker|Host` or `--node <id-prefix>`. Use `--dry-run` with
    /// `--fleet` to preview targets without executing.
    UnloadModel {
        /// Explicit owner-control endpoint token for the target node.
        /// Mutually exclusive with --fleet.
        #[arg(long, conflicts_with = "fleet", required_unless_present = "fleet")]
        endpoint: Option<String>,
        /// Model canonical reference to unload.
        #[arg(
            long,
            required_unless_present_any = ["instance_id", "fleet"],
            conflicts_with = "instance_id"
        )]
        model: Option<String>,
        /// Exact instance ID to unload.
        #[arg(long, required_unless_present_any = ["model", "fleet"], conflicts_with = "model")]
        instance_id: Option<String>,
        /// Fan out to all peers in the mesh (requires owner-control bearer).
        #[arg(long, conflicts_with = "endpoint")]
        fleet: bool,
        /// Filter fleet targets by role (repeatable; Worker|Host). Ignored without --fleet.
        #[arg(long = "role")]
        fleet_role_filter: Vec<String>,
        /// Filter fleet targets by node ID prefix (repeatable). Ignored without --fleet.
        #[arg(long = "node")]
        fleet_node_filter: Vec<String>,
        /// Print targets without executing (dry run). Requires --fleet.
        #[arg(long, requires = "fleet", conflicts_with = "endpoint")]
        dry_run: bool,
        /// Console/API port of the local mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Ensure a model is loaded on a remote node through owner-control.
    ///
    /// Single-node mode: provide `--endpoint` to target one node directly.
    /// Fleet mode: use `--fleet` to fan out to all admitted mesh peers via
    /// `POST /api/runtime/control/fleet`. Narrow the target set with
    /// `--role Worker|Host` or `--node <id-prefix>`. Use `--dry-run` with
    /// `--fleet` to preview targets without executing.
    EnsureModel {
        /// Explicit owner-control endpoint token for the target node.
        /// Mutually exclusive with --fleet.
        #[arg(long, conflicts_with = "fleet", required_unless_present = "fleet")]
        endpoint: Option<String>,
        /// Model canonical reference to ensure loaded.
        #[arg(long)]
        model: String,
        /// Optional runtime profile to maintain.
        #[arg(long)]
        profile: Option<String>,
        /// Fan out to all peers in the mesh (requires owner-control bearer).
        #[arg(long, conflicts_with = "endpoint")]
        fleet: bool,
        /// Filter fleet targets by role (repeatable; Worker|Host). Ignored without --fleet.
        #[arg(long = "role")]
        fleet_role_filter: Vec<String>,
        /// Filter fleet targets by node ID prefix (repeatable). Ignored without --fleet.
        #[arg(long = "node")]
        fleet_node_filter: Vec<String>,
        /// Print targets without executing (dry run). Requires --fleet.
        #[arg(long, requires = "fleet", conflicts_with = "endpoint")]
        dry_run: bool,
        /// Console/API port of the local mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Drain and unload a model on a remote node through owner-control.
    ///
    /// Single-node mode: provide `--endpoint` to target one node directly.
    /// Fleet mode: use `--fleet` to fan out to all admitted mesh peers via
    /// `POST /api/runtime/control/fleet`. Narrow the target set with
    /// `--role Worker|Host` or `--node <id-prefix>`. Use `--dry-run` with
    /// `--fleet` to preview targets without executing.
    DrainModel {
        /// Explicit owner-control endpoint token for the target node.
        /// Mutually exclusive with --fleet.
        #[arg(long, conflicts_with = "fleet", required_unless_present = "fleet")]
        endpoint: Option<String>,
        /// Model canonical reference to drain.
        #[arg(
            long,
            required_unless_present_any = ["instance_id", "fleet"],
            conflicts_with = "instance_id"
        )]
        model: Option<String>,
        /// Exact instance ID to drain.
        #[arg(long, required_unless_present_any = ["model", "fleet"], conflicts_with = "model")]
        instance_id: Option<String>,
        /// Fan out to all peers in the mesh (requires owner-control bearer).
        #[arg(long, conflicts_with = "endpoint")]
        fleet: bool,
        /// Filter fleet targets by role (repeatable; Worker|Host). Ignored without --fleet.
        #[arg(long = "role")]
        fleet_role_filter: Vec<String>,
        /// Filter fleet targets by node ID prefix (repeatable). Ignored without --fleet.
        #[arg(long = "node")]
        fleet_node_filter: Vec<String>,
        /// Print targets without executing (dry run). Requires --fleet.
        #[arg(long, requires = "fleet", conflicts_with = "endpoint")]
        dry_run: bool,
        /// Console/API port of the local mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Refresh local inventory on a remote owner-control endpoint through the local management API.
    #[command(hide = true)]
    RefreshInventory {
        /// Explicit owner-control endpoint token for the target node.
        #[arg(long)]
        endpoint: String,
        /// Console/API port of the local mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print the raw JSON payload.
        #[arg(long)]
        json: bool,
    },
    /// Apply config to a remote owner-control endpoint through the local management API.
    #[command(hide = true)]
    ApplyConfig {
        /// Explicit owner-control endpoint token for the target node.
        #[arg(long)]
        endpoint: String,
        /// Expected remote config revision for CAS.
        #[arg(long)]
        expected_revision: u64,
        /// TOML config file to apply remotely.
        #[arg(long)]
        config: PathBuf,
        /// Console/API port of the local mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print the raw JSON payload.
        #[arg(long)]
        json: bool,
    },
    /// Load a local model into a running mesh-llm instance.
    #[command(hide = true)]
    Load {
        /// Model name/path/url to load
        name: String,
        /// Console/API port of the running mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Context size per lane, in tokens. Default: planned for this node.
        #[arg(long)]
        ctx_size: Option<std::num::NonZeroU32>,
        /// Parallel lanes (concurrent sequences). Default: the model's config, else planned.
        #[arg(long)]
        parallel: Option<std::num::NonZeroUsize>,
    },
    /// Unload a local model from a running mesh-llm instance.
    #[command(alias = "drop", hide = true)]
    Unload {
        /// Model name to unload
        name: String,
        /// Console/API port of the running mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
    },
    /// Set mesh guardrail mode on running Skippy-backed models without restart.
    #[command(hide = true)]
    Guardrails {
        /// Guardrail mode to apply to active Skippy-backed OpenAI surfaces.
        #[arg(long, value_enum)]
        mode: MeshGuardrailCliMode,
        /// Console/API port of the running mesh-llm instance (default: 3131)
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print the raw JSON payload.
        #[arg(long)]
        json: bool,
    },
}

#[cfg(test)]
mod fleet_lifecycle_tests {
    use crate::Cli;
    use clap::{Parser, error::ErrorKind};

    #[test]
    fn lifecycle_requires_an_endpoint_or_fleet() {
        for operation in ["load-model", "unload-model", "ensure-model", "drain-model"] {
            let args = ["mesh-llm", "runtime", operation, "--model", "example/model"];
            assert_eq!(
                Cli::try_parse_from(args).unwrap_err().kind(),
                ErrorKind::MissingRequiredArgument,
                "{operation}"
            );
            let mut targeted = args.to_vec();
            targeted.extend(["--endpoint", "node-token"]);
            assert!(Cli::try_parse_from(&targeted).is_ok(), "{operation}");
            targeted.push("--dry-run");
            assert!(Cli::try_parse_from(&targeted).is_err(), "{operation}");
            let mut fleet = args.to_vec();
            fleet.extend(["--fleet", "--dry-run"]);
            assert!(Cli::try_parse_from(fleet).is_ok(), "{operation}");
        }
    }
}
