use clap::{Parser, Subcommand, ValueEnum};
use std::ffi::OsString;
use std::path::PathBuf;

use super::subcommand_options::{DiscoverArgs, ModelPrepareArgs, SetupArgs, UninstallArgs};
use super::top_level_options::{
    JoiningOptions, KvCacheOptions, LoggingOptions, MeshPolicyOptions, NetworkOptions,
    NodeModeOptions, OwnerOptions, PlacementOptions, ServingOptions, SpeculativeOptions,
};
use crate::benchmark::{BenchmarkCommand, GpuBenchmarkBackend};
use crate::models;
use crate::runtime::RuntimeCommand;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum BinaryFlavor {
    #[default]
    Cpu,
    Cuda,
    Rocm,
    Vulkan,
    Metal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum TrustPolicy {
    #[default]
    Off,
    PreferOwned,
    RequireOwned,
    Allowlist,
}

impl TrustPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::PreferOwned => "prefer-owned",
            Self::RequireOwned => "require-owned",
            Self::Allowlist => "allowlist",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum MeshDiscoveryMode {
    #[default]
    Nostr,
    Mdns,
}

impl MeshDiscoveryMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nostr => "nostr",
            Self::Mdns => "mdns",
        }
    }

    pub const fn source(self) -> &'static str {
        match self {
            Self::Nostr => "nostr-relay",
            Self::Mdns => "mdns-sd",
        }
    }

    pub const fn scope(self) -> DiscoveryScope {
        match self {
            Self::Nostr => DiscoveryScope::Public,
            Self::Mdns => DiscoveryScope::Lan,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscoveryScope {
    Public,
    Lan,
}

impl DiscoveryScope {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Lan => "lan",
        }
    }
}

/// Parse a `URL=TOKEN` pair for `--relay-auth`. Splits on the first `=` only,
/// so tokens may contain `=` (base64 padding, JWTs).
///
/// Error messages must never include the token portion of the input —
/// `--relay-auth` carries bearer credentials, and a parse failure could
/// otherwise leak them into terminal output, logs, and bug reports. The URL
/// is safe to echo back (it's the public identity of the relay).
pub(super) fn parse_relay_auth_pair(s: &str) -> Result<(String, String), String> {
    let Some((url, token)) = s.split_once('=') else {
        return Err("expected URL=TOKEN, no '=' separator found (token redacted)".to_string());
    };
    if url.is_empty() {
        return Err("expected URL=TOKEN, got empty URL (token redacted)".to_string());
    }
    if token.is_empty() {
        return Err(format!(
            "expected URL=TOKEN, got empty token for URL {url:?}"
        ));
    }
    Ok((url.to_string(), token.to_string()))
}

#[cfg(test)]
mod relay_auth_parser_tests {
    use super::parse_relay_auth_pair;

    #[test]
    fn parses_simple_pair() {
        let (url, token) = parse_relay_auth_pair("https://r.example/=abc123").unwrap();
        assert_eq!(url, "https://r.example/");
        assert_eq!(token, "abc123");
    }

    #[test]
    fn preserves_equals_in_token() {
        // Base64-padded tokens and NIP-98-style payloads often contain `=`.
        let (_, token) = parse_relay_auth_pair("https://r/=eyJhbGciOiJFZERTQSJ9.payload==")
            .expect("token with '=' must parse");
        assert_eq!(token, "eyJhbGciOiJFZERTQSJ9.payload==");
    }

    #[test]
    fn rejects_missing_separator() {
        assert!(parse_relay_auth_pair("no-separator").is_err());
    }

    #[test]
    fn rejects_empty_url() {
        assert!(parse_relay_auth_pair("=token").is_err());
    }

    #[test]
    fn rejects_empty_token() {
        assert!(parse_relay_auth_pair("https://r/=").is_err());
    }

    #[test]
    fn parser_errors_never_leak_token_portion() {
        // --relay-auth carries bearer credentials; if parsing fails, the
        // token portion of the input must never appear in the error
        // message (which lands in terminal output, logs, and bug reports).
        // The URL is safe to echo back — it's the public identity of the
        // relay — but everything after the first `=` is secret.
        let secret_token = "super-secret-bearer-token-xyz-12345";

        // Case 1: no `=` separator. Whole input is treated as a malformed
        // URL-or-token blob; we cannot tell which it is, so redact both.
        let err = parse_relay_auth_pair(secret_token).expect_err("should fail");
        assert!(
            !err.contains(secret_token),
            "missing-separator error must not echo the input: {err}"
        );

        // Case 2: empty URL (`=token`). URL is empty, the token portion is
        // the secret — must not appear.
        let err = parse_relay_auth_pair(&format!("={secret_token}")).expect_err("should fail");
        assert!(
            !err.contains(secret_token),
            "empty-URL error must not echo the token: {err}"
        );

        // Case 3: empty token (`URL=`). Token is empty, no secret to leak;
        // the URL is fine to include and helps the user diagnose.
        let err = parse_relay_auth_pair("https://r.example/=").expect_err("should fail");
        assert!(
            err.contains("https://r.example/"),
            "empty-token error should name the URL: {err}"
        );
    }
}

#[derive(Subcommand, Debug)]
pub enum TrustCommand {
    /// Add an owner to the local trust store allowlist.
    Add {
        /// Owner ID to trust.
        owner_id: String,
        /// Optional human label for this owner.
        #[arg(long)]
        label: Option<String>,
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
    },
    /// Remove an owner from the local trust store allowlist.
    Remove {
        /// Owner ID to remove.
        owner_id: String,
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
    },
    /// Show the current trust store contents.
    List {
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
    },
    /// Set the trust policy that `serve` uses when `--trust-policy` is not passed.
    Policy {
        /// Trust policy to store.
        #[arg(value_enum)]
        policy: TrustPolicy,
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
pub enum AuthCommand {
    /// Generate a new owner keypair and save to keystore.
    Init {
        /// Path to the owner keystore.
        #[arg(long)]
        owner_key: Option<PathBuf>,
        /// Overwrite an existing keystore.
        #[arg(long)]
        force: bool,
        /// Skip passphrase prompt (store keys unencrypted).
        #[arg(long, conflicts_with = "keychain")]
        no_passphrase: bool,
        /// Store a random unlock passphrase in the OS keychain (macOS Keychain,
        /// Windows Credential Manager, Linux Secret Service). New keystores
        /// already default to this when a backend is available; use this flag
        /// to force it when overwriting an existing keystore.
        #[arg(long)]
        keychain: bool,
    },
    /// Show current owner identity status.
    Status {
        /// Path to the owner keystore.
        #[arg(long)]
        owner_key: Option<PathBuf>,
        /// Path to the node identity file (default: ~/.mesh-llm/key).
        #[arg(long)]
        node_key: Option<PathBuf>,
        /// Path to the node ownership certificate.
        #[arg(long)]
        node_ownership: Option<PathBuf>,
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
    },
    /// Sign the current node identity with the existing owner keystore.
    SignNode {
        /// Path to the owner keystore.
        #[arg(long)]
        owner_key: Option<PathBuf>,
        /// Path to the node identity file (default: ~/.mesh-llm/key).
        #[arg(long)]
        node_key: Option<PathBuf>,
        /// Output path for the signed node certificate.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional hostname hint attached to the certificate.
        #[arg(long)]
        hostname_hint: Option<String>,
        /// Optional human label attached to this node certificate.
        #[arg(long)]
        node_label: Option<String>,
        /// Certificate lifetime in hours.
        #[arg(long, default_value = "168")]
        expires_in_hours: u64,
    },
    /// Renew the local node ownership certificate in place.
    RenewNode {
        /// Path to the owner keystore.
        #[arg(long)]
        owner_key: Option<PathBuf>,
        /// Path to the node identity file (default: ~/.mesh-llm/key).
        #[arg(long)]
        node_key: Option<PathBuf>,
        /// Output path for the signed node certificate.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional hostname hint attached to the certificate.
        #[arg(long)]
        hostname_hint: Option<String>,
        /// Optional human label attached to this node certificate.
        #[arg(long)]
        node_label: Option<String>,
        /// Certificate lifetime in hours.
        #[arg(long, default_value = "168")]
        expires_in_hours: u64,
    },
    /// Verify a node ownership certificate.
    VerifyNode {
        /// Path to the signed node certificate.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Override the node ID to verify against.
        #[arg(long)]
        node_id: Option<String>,
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
        /// Override trust policy used for verification.
        #[arg(long = "verify-trust-policy", value_enum)]
        trust_policy: Option<TrustPolicy>,
    },
    /// Rotate the local node identity key.
    RotateNode {
        /// Path to the owner keystore.
        #[arg(long)]
        owner_key: Option<PathBuf>,
        /// Path to the node identity file (default: ~/.mesh-llm/key).
        #[arg(long)]
        node_key: Option<PathBuf>,
        /// Output path for the signed node certificate.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional hostname hint attached to the certificate.
        #[arg(long)]
        hostname_hint: Option<String>,
        /// Optional human label attached to this node certificate.
        #[arg(long)]
        node_label: Option<String>,
        /// Certificate lifetime in hours.
        #[arg(long, default_value = "168")]
        expires_in_hours: u64,
        /// Revoke the current certificate and node ID in the local trust store first.
        #[arg(long)]
        revoke_current: bool,
        /// Optional revocation reason stored in the trust store.
        #[arg(long)]
        reason: Option<String>,
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
    },
    /// Revoke an owner in the local trust store.
    RevokeOwner {
        /// Owner ID to revoke.
        owner_id: String,
        /// Optional reason stored in the trust store.
        #[arg(long)]
        reason: Option<String>,
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
    },
    /// Revoke a node certificate or node ID in the local trust store.
    RevokeNode {
        /// Certificate ID to revoke.
        #[arg(long)]
        cert_id: Option<String>,
        /// Node endpoint ID to revoke.
        #[arg(long)]
        node_id: Option<String>,
        /// Optional reason stored in the trust store.
        #[arg(long)]
        reason: Option<String>,
        /// Path to the trust store file.
        #[arg(long)]
        trust_store: Option<PathBuf>,
    },
    /// Rotate the existing owner keystore identity.
    RotateOwner {
        /// Path to the owner keystore.
        #[arg(long)]
        owner_key: Option<PathBuf>,
        /// Skip passphrase prompt (store keys unencrypted).
        #[arg(long)]
        no_passphrase: bool,
        /// Overwrite an existing backup file if present.
        #[arg(long)]
        force: bool,
    },
    /// Manage the local trust store.
    Trust {
        #[command(subcommand)]
        command: TrustCommand,
    },
}

#[derive(Subcommand, Debug)]
pub enum GpuCommand {
    /// Detect and benchmark local GPUs, rewriting the cached fingerprint.
    Detect {
        /// Print machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Run one backend benchmark probe and print raw JSON output.
    #[command(name = "run-benchmark", hide = true)]
    RunBenchmark {
        #[arg(long, value_enum)]
        backend: GpuBenchmarkBackend,
    },
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum MeshGuardrailCliMode {
    #[default]
    Disabled,
    Metrics,
    Enforce,
}

impl MeshGuardrailCliMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Metrics => "metrics",
            Self::Enforce => "enforce",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum SpeculativeNgramProposerCli {
    Cache,
    Suffix,
}

impl SpeculativeNgramProposerCli {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cache => "cache",
            Self::Suffix => "suffix",
        }
    }
}

/// Serving intent: what the deployment is optimising for.
///
/// Named for the workload rather than the mechanism, so an operator can pick
/// one without knowing what a verify window is. Each value composes a set of
/// settings that have been measured together; the individual mechanism flags
/// stay available and override whatever the strategy chose.
///
/// Distinct from `--speculative-strategy`, which selects one mechanism *inside*
/// a strategy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum ServingStrategyCli {
    /// Today's defaults. Never worse than not passing the flag.
    Balanced,
    /// Single-stream and agentic work: speculation carries the split hop.
    Interactive,
    /// Fleet tokens per second, accepting higher per-request latency.
    Throughput,
}

impl ServingStrategyCli {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Interactive => "interactive",
            Self::Throughput => "throughput",
        }
    }
}

/// What to propose from when the N-gram proposer has no candidates.
///
/// `none` is spelled out rather than left implicit so a command line can switch
/// the fallback back off when the config file or model defaults turned it on.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum SpeculativeNgramFallbackCli {
    Draft,
    #[value(name = "none")]
    Off,
}

impl SpeculativeNgramFallbackCli {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Off => "none",
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "mesh-llm",
    version = mesh_llm_build_info::BUILD_VERSION,
    about = "Pool GPUs over the internet for LLM inference",
    after_help = "Preferred runtime entrypoints:\n  mesh-llm serve\n  mesh-llm serve --model Qwen3-8B-Q4_K_M\n  mesh-llm client --auto\n  mesh-llm gpus\n\n`mesh-llm serve` loads startup models from ~/.mesh-llm/config.toml.\nRun with --help-advanced for all options.\n\nExternal backends (vLLM, TGI, Ollama):\n  Install the plugin:\n    mesh-llm plugins install openai-endpoint\n  Add to ~/.mesh-llm/config.toml:\n    [[plugin]]\n    name = \"openai-endpoint\"\n    url = \"http://gpu-box:8000/v1\"\n  Then: mesh-llm serve     (or: mesh-llm client  for client-only mode)\n\nFlash-MoE SSD backend:\n  Install the plugin:\n    mesh-llm plugins install flash-moe\n  Add [[plugin]] name = \"flash-moe\" with url or plugin-owned args.\n  Then: mesh-llm serve     (or: mesh-llm client  for client-only mode)"
)]
pub struct Cli {
    /// Print compiled product/runtime compatibility metadata as JSON and exit.
    #[arg(long)]
    pub print_build_contract: bool,

    #[command(subcommand)]
    pub command: Option<Command>,

    #[command(flatten)]
    pub logging: LoggingOptions,

    /// Server-side mesh guardrail mode for hosted Skippy backends.
    #[arg(long = "mesh-guardrails", value_enum, default_value_t = MeshGuardrailCliMode::Disabled)]
    pub mesh_guardrails: MeshGuardrailCliMode,

    /// Show all options (including advanced/niche ones).
    #[arg(long, hide = true)]
    pub help_advanced: bool,

    #[command(flatten)]
    pub joining: JoiningOptions,

    #[command(flatten)]
    pub serving: ServingOptions,

    #[command(flatten)]
    pub node: NodeModeOptions,

    #[command(flatten)]
    pub mesh_policy: MeshPolicyOptions,

    /// Display name for this node.
    #[arg(long)]
    pub name: Option<String>,

    /// Internal plugin service mode.
    #[arg(long, hide = true)]
    pub plugin: Option<String>,

    /// Internal: one argument for the built-in plugin run by `--plugin`,
    /// taken from its `[[plugin]]` stanza's `args`. Repeated in order.
    #[arg(
        long = "plugin-arg",
        hide = true,
        requires = "plugin",
        allow_hyphen_values = true
    )]
    pub plugin_args: Vec<String>,

    /// Update mesh-llm before continuing for release-bundle installs if a newer bundled release is available.
    #[arg(long, global = true)]
    pub auto_update: bool,

    // ── Advanced options (hidden from default --help) ─────────────
    #[command(flatten)]
    pub speculative: SpeculativeOptions,

    #[command(flatten)]
    pub placement: PlacementOptions,

    #[command(flatten)]
    pub network: NetworkOptions,

    /// Optional path to the mesh-llm config file.
    #[arg(long)]
    pub config: Option<PathBuf>,

    #[command(flatten)]
    pub kv_cache: KvCacheOptions,

    /// Refuse peer split-stage requests that need model files not already on
    /// this node. Local and configured models still load and serve. Same as
    /// `runtime.peer_model_downloads = false`.
    #[arg(long)]
    pub no_peer_model_downloads: bool,

    /// Override the model download source for this run ("auto", "huggingface",
    /// or the name of an installed `model_source.v1` plugin).
    #[arg(long, value_name = "SOURCE")]
    pub download_source: Option<String>,

    #[command(flatten)]
    pub owner: OwnerOptions,

    /// Internal: set when this node joined via Nostr discovery (not --join).
    #[arg(skip)]
    pub nostr_discovery: bool,

    /// Deprecated, hidden, and inert: bundled default plugins were replaced
    /// by catalog plugin sets, and a node start installs nothing. Kept so
    /// existing `serve` and `client` invocations still parse.
    #[arg(long, hide = true)]
    pub no_default_plugins: bool,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Serve local models and join or publish a mesh.
    Serve,
    /// Run as a client-only mesh node with no local model required.
    Client,
    /// Manage model storage, migration, and update checks.
    Models {
        #[command(subcommand)]
        command: models::ModelsCommand,
    },
    /// Download a model from the remote catalog, Hugging Face, or a configured
    /// `model_source.v1` plugin
    Download {
        /// Model name, Hugging Face ref, or plugin direct URI
        name: Option<String>,
        /// Also download the recommended draft model for speculative decoding
        #[arg(long)]
        draft: bool,
        /// Override the download source for this command ("auto", "huggingface",
        /// or an installed `model_source.v1` plugin name)
        #[arg(long, value_name = "SOURCE")]
        download_source: Option<String>,
        /// Select a specific file or quant when downloading a multi-file direct URI
        #[arg(long, value_name = "SELECTOR")]
        file: Option<String>,
    },
    /// Update mesh-llm to a bundled release and exit.
    Update {
        /// Install this specific release tag or version (e.g. v0.60.0 or 0.60.0-rc.1).
        #[arg(long)]
        version: Option<String>,
        /// Install this release bundle flavor instead of the default installed flavor.
        #[arg(long, value_enum, conflicts_with = "detect_flavor")]
        flavor: Option<BinaryFlavor>,
        /// Re-detect the best host backend flavor before selecting the release bundle.
        #[arg(long, conflicts_with = "flavor")]
        detect_flavor: bool,
        /// Explicitly install this catalog plugin set after the upgrade.
        /// Suppresses the attended recommendation prompt.
        #[arg(
            long = "plugin-set",
            value_name = "NAME",
            conflicts_with_all = ["skip_plugin_install", "no_default_plugins"]
        )]
        plugin_set: Option<String>,
        /// Skip optional plugin installation and its prompt. Required plugin
        /// repairs still run.
        #[arg(long = "skip-plugin-install")]
        skip_plugin_install: bool,
        /// Never prompt. Installs no optional plugins unless `--plugin-set`
        /// names one. Required plugin repairs still run.
        #[arg(long = "no-interactive")]
        no_interactive: bool,
        /// Deprecated alias for --skip-plugin-install. Bundled default
        /// plugins were replaced by catalog plugin sets.
        #[arg(long, hide = true, conflicts_with = "plugin_set")]
        no_default_plugins: bool,
    },
    /// Inspect local GPUs, stable IDs, and cached bandwidth.
    #[command(alias = "gpu")]
    Gpus {
        /// Print machine-readable JSON output.
        #[arg(long)]
        json: bool,
        #[command(subcommand)]
        command: Option<GpuCommand>,
    },
    /// Inspect and manage native runtimes.
    Runtime {
        #[command(subcommand)]
        command: Option<RuntimeCommand>,
    },
    /// Inspect and validate mesh-llm configuration files.
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
    /// Inspect and manage the node-local durable prompt cache.
    #[command(name = "kv-cache")]
    KvCache {
        #[command(subcommand)]
        command: KvCacheCommand,
    },
    /// Inspect or change anonymous usage reporting.
    Analytics {
        #[command(subcommand)]
        command: AnalyticsCommand,
    },
    /// Choose the other nodes this node's private requests may go to.
    Private {
        #[command(subcommand)]
        command: PrivateCommand,
    },
    /// Diagnose local mesh, runtime, and split-readiness problems.
    Doctor {
        /// Print machine-readable JSON for the default doctor report.
        #[arg(long)]
        json: bool,
        #[command(subcommand)]
        command: Option<DoctorCommand>,
    },
    /// Bootstrap a new installation.
    Setup(SetupArgs),
    /// Remove mesh-llm binaries, service files, and optional caches.
    Uninstall(UninstallArgs),
    /// Load a local model into a running mesh-llm instance.
    Load {
        /// Model name/path/url to load
        name: String,
        /// Console/API port of the running mesh-llm instance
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
    #[command(alias = "drop")]
    Unload {
        /// Model name to unload
        name: String,
        /// Console/API port of the running mesh-llm instance
        #[arg(long, default_value = "3131")]
        port: u16,
    },
    /// Show local model status on a running mesh-llm instance.
    Status {
        /// Console/API port of the running mesh-llm instance
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Discover meshes and optionally auto-join one.
    Discover(DiscoverArgs),
    /// Rotate all identity keys (node + Nostr).
    #[command(hide = true)]
    RotateKey,
    /// Launch Goose with mesh-llm as the inference provider.
    ///
    /// If no mesh is running on --port, this auto-joins the mesh as a client.
    #[command(name = "goose")]
    Goose {
        /// Model id to use from /v1/models (default: auto = mesh picks best)
        #[arg(long)]
        model: Option<String>,
        /// API port for mesh-llm
        #[arg(long, default_value = "9337")]
        port: u16,
        /// Console port of the mesh-llm node, which serves the MCP tools the agent gets
        #[arg(long, default_value = "3131")]
        console: u16,
    },
    /// Launch Claude Code with mesh-llm as the inference provider.
    ///
    /// If no mesh is running on --port, this auto-joins the mesh as a client.
    #[command(name = "claude")]
    Claude {
        /// Model id to use from /v1/models (default: auto = mesh picks best)
        #[arg(long)]
        model: Option<String>,
        /// API port for mesh-llm
        #[arg(long, default_value = "9337")]
        port: u16,
        /// Console port of the mesh-llm node, which serves the MCP tools the agent gets
        #[arg(long, default_value = "3131")]
        console: u16,
    },
    /// Launch pi with mesh-llm as the inference provider.
    ///
    /// If no mesh is running on a loopback/localhost target, this auto-joins the mesh as a client.
    /// Writes a mesh provider into ~/.pi/agent/models.json and launches pi unless --write is set.
    #[command(name = "pi")]
    Pi {
        /// Model id to use from /v1/models (default: auto = mesh picks best)
        #[arg(long)]
        model: Option<String>,
        /// mesh-llm host or URL for Pi
        #[arg(long, default_value = "127.0.0.1:9337")]
        host: String,
        /// Write the mesh provider config to Pi's models.json instead of launching.
        #[arg(long)]
        write: bool,
    },
    /// Launch OpenCode with mesh-llm as the inference provider.
    ///
    /// If no mesh is running on a loopback/localhost target, this auto-joins the mesh as a client.
    #[command(name = "opencode")]
    Opencode {
        /// Model id to use from /v1/models (default: auto = mesh picks best)
        #[arg(long)]
        model: Option<String>,
        /// mesh-llm host or URL for OpenCode
        #[arg(long, default_value = "127.0.0.1:9337")]
        host: String,
        /// Write the mesh provider config to opencode's config file instead of launching.
        #[arg(long)]
        write: bool,
    },
    /// Add a Mesh provider to Hermes config without launching it.
    Hermes(crate::agent_config::AgentConfigArgs),
    /// Add a Mesh provider to OpenClaw config without launching it.
    Openclaw(crate::agent_config::AgentConfigArgs),
    /// Stop running mesh-llm processes.
    Stop,
    /// Run `serve` under the Windows background service: restart it on
    /// failure, log its output, and stop it when the scheduled task ends.
    #[command(name = "service-host", hide = true)]
    ServiceHost,
    /// Plugin management.
    #[command(name = "plugins", alias = "plugin")]
    Plugin {
        #[command(subcommand)]
        command: PluginCommand,
    },
    /// Install agent skills exposed by installed plugins.
    Skills {
        #[command(subcommand)]
        command: SkillCommand,
    },
    /// Benchmark and compare model/runtime strategies.
    Benchmark {
        #[command(subcommand)]
        command: BenchmarkCommand,
    },
    /// Prepare a model for distributed inference by splitting it into
    /// per-layer files on HF compute.
    ///
    /// Submits an HF Job that builds skippy-package-builder from source,
    /// splits the model, publishes the layer package, and updates the
    /// meshllm/catalog.
    #[command(
        name = "model-prepare",
        hide = true,
        aliases = ["model-package", "skippy-model-package"]
    )]
    ModelPrepare(ModelPrepareArgs),
    /// Manage owner identity and keystore.
    Auth {
        #[command(subcommand)]
        command: AuthCommand,
    },
    /// Run a CLI command contributed by a configured plugin.
    #[command(external_subcommand)]
    ExternalPlugin(Vec<OsString>),
    /// Print a shell completion script for this CLI to stdout.
    #[command(hide = true)]
    Completions {
        /// Shell to generate the completion script for.
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
}

/// Anonymous usage reporting controls.
///
/// Separate from `[telemetry]`, which exports OTLP metrics to an endpoint the
/// operator chooses. These subcommands govern the reporting that reaches the
/// mesh-llm maintainers.
#[derive(Subcommand, Debug)]
pub enum AnalyticsCommand {
    /// Show whether usage reporting is on, why, and what is sent.
    Status {
        /// Print machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Turn usage reporting on by writing `[analytics] enabled = true`.
    Enable,
    /// Turn usage reporting off by writing `[analytics] enabled = false`.
    Disable,
}

/// `mesh-llm private`: edit `[private] nodes` in the config file. A running
/// node reads the list again when the file changes.
#[derive(Subcommand, Debug)]
pub enum PrivateCommand {
    /// Let private requests go to a node, by node id or by the label or
    /// hostname of a node this one is connected to.
    Add {
        /// A node id (64 hex characters), or a connected node's label or hostname.
        node: String,
        /// Console/API port of the running mesh-llm instance, for label lookup.
        #[arg(long, default_value = "3131")]
        port: u16,
    },
    /// Stop private requests going to a node.
    Remove {
        /// A node id from `mesh-llm private list`, a unique prefix of one, or a
        /// connected node's label or hostname.
        node: String,
        /// Console/API port of the running mesh-llm instance, for label lookup.
        #[arg(long, default_value = "3131")]
        port: u16,
    },
    /// Show the nodes private requests may go to, and which are connected.
    List {
        /// Console/API port of the running mesh-llm instance.
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum KvCacheCommand {
    /// Show the configured and effective cache state.
    Status {
        /// Authenticated owner-control endpoint; repeat for multiple owned nodes.
        #[arg(long = "endpoint")]
        endpoints: Vec<String>,
        #[arg(long, default_value = "3131")]
        port: u16,
        #[arg(long)]
        json: bool,
    },
    /// Evict least-recently-used inactive entries.
    Prune {
        /// Optional target size with an IEC suffix (for example 16GiB).
        #[arg(long)]
        target: Option<String>,
        /// Exact numerical model identity; display names are not accepted.
        #[arg(long)]
        model_identity: Option<String>,
        #[arg(long)]
        yes: bool,
        /// Authenticated owner-control endpoint; repeat for multiple owned nodes.
        #[arg(long = "endpoint")]
        endpoints: Vec<String>,
        #[arg(long, default_value = "3131")]
        port: u16,
        #[arg(long)]
        json: bool,
    },
    /// Clear inactive entries while inference falls back to cold prefill.
    Clear {
        /// Exact numerical model identity; omit to clear the full root.
        #[arg(long)]
        model_identity: Option<String>,
        #[arg(long)]
        yes: bool,
        /// Authenticated owner-control endpoint; repeat for multiple owned nodes.
        #[arg(long = "endpoint")]
        endpoints: Vec<String>,
        #[arg(long, default_value = "3131")]
        port: u16,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum ConfigCommand {
    /// Validate a config TOML file without starting a node.
    Validate {
        /// Config TOML path to validate. Defaults to --config, MESH_LLM_CONFIG, or ~/.mesh-llm/config.toml.
        #[arg(long = "config-path")]
        config_path: Option<PathBuf>,
        /// Validate a local memberships TOML instead of the synchronized mesh config.
        #[arg(long, conflicts_with = "config_path")]
        memberships_config: Option<PathBuf>,
        /// Print machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum PluginCommand {
    /// Transitional stub: bundled default plugins were replaced by catalog
    /// plugin sets. Prints how to install a set; installs nothing.
    InstallDefaults {
        /// Kept for compatibility; there are no default plugins to turn off.
        #[arg(long)]
        off: bool,
    },
    /// Discover and install catalog-defined plugin sets.
    Sets {
        #[command(subcommand)]
        command: PluginSetsCommand,
    },
    /// Install native plugins in order, or install one local release archive.
    Install {
        /// Plugin catalog names, GitHub owner/repo references, or GitHub URLs.
        /// Stops on the first failure; earlier installs are kept.
        #[arg(num_args = 1.., required_unless_present = "archive", conflicts_with_all = ["archive", "name", "version"])]
        reference: Vec<String>,
        /// Install a local .tar.gz or .zip release archive. Requires --name.
        #[arg(long, value_name = "PATH", requires = "name")]
        archive: Option<PathBuf>,
        /// Plugin name used to validate a local archive. Required with --archive.
        #[arg(long, requires = "archive")]
        name: Option<String>,
        /// Version recorded for a local archive install. Defaults to dev.
        #[arg(long, requires = "archive")]
        version: Option<String>,
    },
    /// Update an installed native plugin.
    Update {
        /// Plugin name.
        name: String,
    },
    /// Enable an installed native plugin.
    Enable {
        /// Plugin name.
        name: String,
    },
    /// Disable an installed native plugin.
    Disable {
        /// Plugin name.
        name: String,
    },
    /// Delete an installed native plugin.
    Delete {
        /// Plugin name.
        name: String,
    },
    /// Show installed plugin details.
    Info {
        /// Plugin name.
        name: String,
    },
    /// Search the plugin catalog.
    Search {
        /// Optional search query.
        query: Option<String>,
    },
    /// List installed, auto-registered, and configured plugins.
    List,
    /// Call an operation a running plugin publishes, through the local node
    /// (`POST /api/plugins/<plugin>/tools/<operation>`), and print its answer.
    Call {
        /// Installed plugin name.
        plugin: String,
        /// Operation name from the plugin's manifest.
        operation: String,
        /// JSON input for the operation; `-` reads it from stdin. Defaults to `{}`.
        #[arg(long, default_value = "{}")]
        input: String,
        /// Local node API port.
        #[arg(long, default_value_t = 3131)]
        port: u16,
    },
}

#[derive(Subcommand, Debug)]
pub enum PluginSetsCommand {
    /// List the catalog's named plugin sets. Read-only; needs no running node.
    List,
    /// Show one set: membership, descriptions, versions, and platform
    /// availability. Read-only; needs no running node.
    Show {
        /// Set name (see `mesh-llm plugins sets list`).
        name: String,
    },
    /// Install the current eligible members of a named set. Idempotent;
    /// never updates or enables an installed plugin.
    Install {
        /// Set name (see `mesh-llm plugins sets list`).
        name: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum SkillCommand {
    /// Install skills exposed by installed plugins into supported agent skill folders.
    Install {
        /// Agent to install for. Repeat to install to several agents.
        #[arg(long, value_enum, conflicts_with = "all")]
        agent: Vec<SkillAgentArg>,
        /// Install to all supported agent locations, even if the agent is not detected.
        #[arg(long)]
        all: bool,
        /// Show what would be installed without writing files.
        #[arg(long)]
        dry_run: bool,
        /// Replace an existing non-mesh-managed skill with the same directory name.
        #[arg(long)]
        force: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum SkillAgentArg {
    Global,
    Goose,
    Pi,
    Codex,
    Opencode,
    Claude,
}

#[derive(Subcommand, Debug)]
pub enum DoctorCommand {
    /// Diagnose split-readiness for a model on a running local mesh node.
    Split {
        /// Model ref, name, or GGUF file to diagnose, as given to `serve --model`.
        #[arg(long, visible_alias = "model")]
        model_ref: String,
        /// Console/API port of the running mesh-llm instance.
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
        /// Write a split and Skippy diagnostic bundle to this directory.
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// Diagnose direct-connect networking on a running local mesh node.
    Network {
        /// Console/API port of the running mesh-llm instance.
        #[arg(long, default_value = "3131")]
        port: u16,
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ModelSearchSort, ModelsCommand};
    use clap::{CommandFactory, Parser, error::ErrorKind};
    use mesh_llm_events::LogFormat;

    #[test]
    fn model_package_spellings_remain_compatible() {
        for spelling in ["model-prepare", "model-package", "skippy-model-package"] {
            let cli = Cli::try_parse_from(["mesh-llm", spelling, "owner/model"])
                .expect("model preparation spelling should parse");
            assert!(matches!(cli.command, Some(Command::ModelPrepare(_))));
        }
    }

    #[test]
    fn model_prepare_mode_matrix_matches_the_declared_relations() {
        let source = "owner/model";
        let modes: &[&[&str]] = &[
            &[source],
            &["--status", "job-1"],
            &["--logs", "job-1"],
            &["--cancel", "job-1"],
            &["--list"],
            &["--update-script"],
            &["--confirm"],
            &["--dry-run"],
            &["--follow"],
        ];
        let command = ["mesh-llm", "model-prepare"];
        for &mode_a in modes {
            Cli::try_parse_from(command.into_iter().chain(mode_a.iter().copied()))
                .unwrap_or_else(|error| panic!("single mode {mode_a:?} must parse, got: {error}"));
            for &mode_b in modes {
                if mode_a == mode_b {
                    continue;
                }
                let result = Cli::try_parse_from(
                    command
                        .into_iter()
                        .chain(mode_a.iter().copied())
                        .chain(mode_b.iter().copied()),
                );
                let planning_flags = ["--confirm", "--dry-run", "--follow"];
                let pair = [mode_a[0], mode_b[0]];
                let allowed = (pair.contains(&"--confirm") && pair.contains(&"--follow"))
                    || (pair.contains(&source)
                        && pair.iter().any(|flag| planning_flags.contains(flag)));
                if allowed {
                    result.unwrap_or_else(|error| {
                        panic!("{mode_a:?} + {mode_b:?} must parse, got: {error}")
                    });
                } else {
                    let error =
                        result.expect_err(&format!("{mode_a:?} + {mode_b:?} must conflict"));
                    assert_eq!(
                        error.kind(),
                        ErrorKind::ArgumentConflict,
                        "{mode_a:?} + {mode_b:?}"
                    );
                }
            }
        }
    }

    /// `--parallel` mirrors `--ctx-size`: a runtime-surface flag that must survive the
    /// serve normalisation and refuse a value the planner could not use.
    #[test]
    fn parallel_lanes_parse_and_reject_zero() {
        let cli = Cli::parse_from(["mesh-llm", "--parallel", "32", "--model", "x.gguf"]);
        assert_eq!(
            cli.placement.parallel.map(std::num::NonZeroUsize::get),
            Some(32)
        );

        let none = Cli::parse_from(["mesh-llm", "--model", "x.gguf"]);
        assert_eq!(none.placement.parallel, None);

        let err = Cli::try_parse_from(["mesh-llm", "--parallel", "0"])
            .expect_err("zero lanes is not a configuration");
        assert!(err.to_string().contains("--parallel"), "{err}");
    }

    #[test]
    fn native_serving_plugin_deadline_rejects_zero() {
        let normalized = crate::parser::normalize_runtime_surface_args([
            "mesh-llm",
            "serve",
            "--local-model-only",
            "--native-serving-plugin",
            "/tmp/plugin.dylib",
            "--native-serving-plugin-config",
            "/tmp/plugin.json",
            "--native-serving-plugin-state",
            "/tmp/plugin-state",
            "--native-serving-plugin-deadline-ms",
            "0",
        ]);
        let error = Cli::try_parse_from(normalized.normalized).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ValueValidation);
    }

    #[test]
    fn serve_parses_speculative_decode_overrides() {
        let normalized = crate::parser::normalize_runtime_surface_args([
            "mesh-llm",
            "serve",
            "--speculative-strategy",
            "mtp-cache",
            "--speculative-ngram-min",
            "2",
            "--speculative-ngram-max",
            "6",
            "--speculative-extension-max-tokens",
            "8",
            "--speculative-native-mtp-allow-cooldown-drafts",
            "--speculative-verify-window-pipeline-depth",
            "3",
        ]);
        let cli = Cli::try_parse_from(normalized.normalized).expect("clap parse");
        assert_eq!(
            cli.speculative.speculative_strategy.as_deref(),
            Some("mtp-cache")
        );
        assert_eq!(cli.speculative.speculative_ngram_min, Some(2));
        assert_eq!(cli.speculative.speculative_ngram_max, Some(6));
        assert_eq!(cli.speculative.speculative_extension_max_tokens, Some(8));
        assert!(cli.speculative.speculative_native_mtp_allow_cooldown_drafts);
        assert_eq!(
            cli.speculative.speculative_verify_window_pipeline_depth,
            Some(3)
        );
    }

    #[test]
    fn serve_parses_standalone_suffix_strategy() {
        let normalized = crate::parser::normalize_runtime_surface_args([
            "mesh-llm",
            "serve",
            "--speculative-strategy",
            "ngram-suffix",
            "--speculative-ngram-proposer",
            "suffix",
            "--speculative-ngram-min",
            "5",
            "--speculative-ngram-max",
            "32",
        ]);
        let cli = Cli::try_parse_from(normalized.normalized).expect("clap parse");
        assert_eq!(
            cli.speculative.speculative_strategy.as_deref(),
            Some("ngram-suffix")
        );
        assert_eq!(
            cli.speculative.speculative_ngram_proposer,
            Some(SpeculativeNgramProposerCli::Suffix)
        );
        assert_eq!(cli.speculative.speculative_ngram_min, Some(5));
        assert_eq!(cli.speculative.speculative_ngram_max, Some(32));
    }

    /// `--strategy` is visible and value-taking, so it has to survive the
    /// pseudo-subcommand normalizer the way `--parallel` does.
    #[test]
    fn serve_parses_strategy_and_survives_the_normalizer() {
        let normalized = crate::parser::normalize_runtime_surface_args([
            "mesh-llm",
            "--strategy",
            "throughput",
            "serve",
            "--auto",
        ]);
        let cli = Cli::try_parse_from(normalized.normalized).expect("clap parse");

        assert_eq!(cli.placement.strategy, Some(ServingStrategyCli::Throughput));
        assert_eq!(
            cli.placement.strategy.map(|strategy| strategy.as_str()),
            Some("throughput")
        );
    }

    #[test]
    fn strategy_accepts_every_documented_value_and_rejects_others() {
        for (value, expected) in [
            ("balanced", ServingStrategyCli::Balanced),
            ("interactive", ServingStrategyCli::Interactive),
            ("throughput", ServingStrategyCli::Throughput),
        ] {
            let cli = Cli::parse_from(["mesh-llm", "--strategy", value, "--model", "x.gguf"]);
            assert_eq!(cli.placement.strategy, Some(expected), "{value}");
        }

        // `latency` was the earlier spelling; a stale script should fail loudly
        // rather than silently serve the default.
        Cli::try_parse_from(["mesh-llm", "--strategy", "latency", "--model", "x.gguf"])
            .expect_err("latency is not a strategy");
    }

    /// Unlike --auto-balance, the intent is not split-only: lanes and
    /// speculation apply to single-node serving too.
    #[test]
    fn strategy_does_not_require_split() {
        let cli = Cli::parse_from(["mesh-llm", "--strategy", "interactive", "--model", "x.gguf"]);
        assert_eq!(
            cli.placement.strategy,
            Some(ServingStrategyCli::Interactive)
        );
        assert!(!cli.placement.split);
    }

    #[test]
    fn auth_status_accepts_owner_key_locally() {
        let cli = Cli::parse_from(["mesh-llm", "auth", "status", "--owner-key", "owner.json"]);

        match cli.command.expect("auth command expected") {
            Command::Auth {
                command: AuthCommand::Status { owner_key, .. },
            } => {
                assert_eq!(owner_key, Some(PathBuf::from("owner.json")));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn auth_trust_policy_parses_each_policy_by_its_name() {
        for policy in TrustPolicy::value_variants() {
            let cli = Cli::parse_from(["mesh-llm", "auth", "trust", "policy", policy.as_str()]);
            match cli.command.expect("auth command expected") {
                Command::Auth {
                    command:
                        AuthCommand::Trust {
                            command:
                                TrustCommand::Policy {
                                    policy: parsed,
                                    trust_store,
                                },
                        },
                } => {
                    assert_eq!(parsed, *policy);
                    assert_eq!(trust_store, None);
                }
                other => panic!("unexpected command: {other:?}"),
            }
        }

        assert!(Cli::try_parse_from(["mesh-llm", "auth", "trust", "policy"]).is_err());
        assert!(Cli::try_parse_from(["mesh-llm", "auth", "trust", "policy", "strict"]).is_err());
    }

    #[test]
    fn auth_status_rejects_runtime_only_owner_required_flag() {
        let err = Cli::try_parse_from(["mesh-llm", "auth", "status", "--owner-required"])
            .expect_err("runtime-only flag should be rejected for auth status");

        let rendered = err.to_string();
        assert!(rendered.contains("--owner-required"));
    }

    #[test]
    fn gpu_and_gpus_spellings_are_synonymous() {
        let cases = [
            (&["gpus"][..], false, None),
            (&["gpu"][..], false, None),
            (&["gpus", "--json"][..], true, None),
            (&["gpu", "--json"][..], true, None),
            (&["gpus", "detect"][..], false, Some(false)),
            (&["gpu", "detect"][..], false, Some(false)),
            (&["gpus", "detect", "--json"][..], false, Some(true)),
            (&["gpu", "detect", "--json"][..], false, Some(true)),
        ];

        for (args, expected_command_json, expected_detect_json) in cases {
            assert_gpu_command_parse(args, expected_command_json, expected_detect_json);
        }
    }

    #[test]
    fn gpu_tune_is_not_a_gpu_subcommand() {
        for spelling in ["gpu", "gpus"] {
            let err = Cli::try_parse_from(["mesh-llm", spelling, "tune"])
                .expect_err("tune should live under benchmark, not gpu/gpus");

            let rendered = err.to_string();
            assert!(rendered.contains("tune"), "unexpected error: {rendered}");
        }
    }

    #[test]
    fn benchmark_tune_parses_model_trial_options() {
        let cli = Cli::parse_from([
            "mesh-llm",
            "benchmark",
            "tune",
            "--model",
            "qwen.gguf",
            "--ctx-sizes",
            "4096,8192",
            "--batch-sizes",
            "1024,2048",
            "--ubatch-sizes",
            "256,512",
            "--mmap-values",
            "auto,true,false",
            "--mlock-values",
            "true,false",
            "--speculative-types",
            "mtp,draft,mtp-ngram,disabled",
            "--spec-draft-models",
            "/models/qwen-draft.gguf",
            "--spec-draft-max-tokens",
            "4,8",
            "--spec-draft-min-tokens",
            "1,2",
            "--spec-ngram-min",
            "2,3",
            "--spec-ngram-max",
            "3,4",
            "--throughput-tolerance-pct",
            "2.5",
            "--max-tokens",
            "64",
            "--startup-timeout-secs",
            "30",
            "--request-timeout-secs",
            "45",
            "--debug-telemetry",
            "--apply",
            "--replace-existing",
            "--prompt",
            "hello",
            "--json",
        ]);

        let Some(Command::Benchmark {
            command: BenchmarkCommand::Tune(tune),
        }) = cli.command
        else {
            panic!("expected benchmark tune command");
        };
        assert_benchmark_tune_core_options(&tune);
        assert_benchmark_tune_speculative_options(&tune);
    }

    fn assert_benchmark_tune_core_options(tune: &crate::benchmark::BenchmarkTuneCommand) {
        assert_eq!(tune.model.as_deref(), Some("qwen.gguf"));
        assert!(tune.models.is_empty());
        assert!(tune.json);
        assert_eq!(tune.ctx_sizes, vec![4096, 8192]);
        assert_eq!(tune.batch_sizes, vec![1024, 2048]);
        assert_eq!(tune.ubatch_sizes, vec![256, 512]);
        assert!(tune.apply);
        assert!(tune.replace_existing);
        assert_eq!(
            tune.mmap_values,
            vec![
                crate::benchmark::BenchmarkBoolOrAuto::Auto,
                crate::benchmark::BenchmarkBoolOrAuto::Enabled,
                crate::benchmark::BenchmarkBoolOrAuto::Disabled,
            ]
        );
        assert_eq!(
            tune.mlock_values,
            vec![
                crate::benchmark::BenchmarkBool::Enabled,
                crate::benchmark::BenchmarkBool::Disabled,
            ]
        );
        assert_eq!(tune.throughput_tolerance_pct, 2.5);
        assert_eq!(tune.max_tokens, 64);
        assert_eq!(tune.startup_timeout_secs, 30);
        assert_eq!(tune.request_timeout_secs, 45);
        assert!(tune.debug_telemetry);
        assert_eq!(tune.prompt, "hello");
    }

    fn assert_benchmark_tune_speculative_options(tune: &crate::benchmark::BenchmarkTuneCommand) {
        assert_eq!(
            tune.speculative_types,
            vec![
                crate::benchmark::BenchmarkSpeculativeType::Mtp,
                crate::benchmark::BenchmarkSpeculativeType::Draft,
                crate::benchmark::BenchmarkSpeculativeType::MtpNgram,
                crate::benchmark::BenchmarkSpeculativeType::Disabled,
            ]
        );
        assert!(!tune.no_speculative_tune);
        assert_eq!(
            tune.spec_draft_models,
            vec![std::path::PathBuf::from("/models/qwen-draft.gguf")]
        );
        assert_eq!(tune.spec_draft_max_tokens, vec![4, 8]);
        assert_eq!(tune.spec_draft_min_tokens, vec![1, 2]);
        assert_eq!(tune.spec_ngram_min, vec![2, 3]);
        assert_eq!(tune.spec_ngram_max, vec![3, 4]);
    }

    #[test]
    fn benchmark_tune_rejects_conflicting_model_selectors() {
        let err = Cli::try_parse_from([
            "mesh-llm",
            "benchmark",
            "tune",
            "--model",
            "one.gguf",
            "--models",
            "two.gguf,three.gguf",
        ])
        .expect_err("conflicting benchmark tune model selectors should be rejected");

        let rendered = err.to_string();
        assert!(rendered.contains("--model"));
        assert!(rendered.contains("--models"));
    }

    #[test]
    fn benchmark_tune_no_speculative_tune_conflicts_with_explicit_speculative_types() {
        for (flag, value) in [
            ("--speculative-types", "draft"),
            ("--spec-draft-models", "/models/draft.gguf"),
            ("--spec-draft-max-tokens", "8"),
            ("--spec-draft-min-tokens", "2"),
            ("--spec-draft-acceptance-threshold", "0.8"),
            ("--spec-draft-split-probability", "0.5"),
            ("--spec-ngram-min", "2"),
            ("--spec-ngram-max", "4"),
        ] {
            let err = Cli::try_parse_from([
                "mesh-llm",
                "benchmark",
                "tune",
                "--model",
                "qwen.gguf",
                "--no-speculative-tune",
                flag,
                value,
            ])
            .expect_err("conflicting speculative tune controls should be rejected");

            let rendered = err.to_string();
            assert!(rendered.contains("--no-speculative-tune"));
            assert!(rendered.contains(flag));
        }
    }

    #[test]
    fn benchmark_tune_defaults_to_broad_throughput_tolerance() {
        let cli = Cli::parse_from(["mesh-llm", "benchmark", "tune", "--model", "qwen.gguf"]);

        let Some(Command::Benchmark {
            command: BenchmarkCommand::Tune(tune),
        }) = cli.command
        else {
            panic!("expected benchmark tune command");
        };
        let throughput_tolerance_pct = tune.throughput_tolerance_pct;
        assert!(!tune.apply, "apply should be off by default");
        assert!(
            !tune.replace_existing,
            "replace-existing should be off by default"
        );
        assert!(!tune.launch_args, "launch-args should be off by default");

        assert_eq!(throughput_tolerance_pct, 10.0);
    }

    #[test]
    fn benchmark_tune_launch_args_does_not_go_with_apply() {
        let args = ["mesh-llm", "benchmark", "tune", "--launch-args"];
        let Some(Command::Benchmark {
            command: BenchmarkCommand::Tune(tune),
        }) = Cli::parse_from(args).command
        else {
            panic!("expected benchmark tune command");
        };
        assert!(tune.launch_args);

        let err = Cli::try_parse_from(args.into_iter().chain(["--apply"]))
            .expect_err("launch-args writes nothing, so apply should be rejected");
        let rendered = err.to_string();
        assert!(rendered.contains("--apply"), "unexpected error: {rendered}");
    }

    #[test]
    fn benchmark_tune_replace_existing_requires_apply() {
        let err = Cli::try_parse_from([
            "mesh-llm",
            "benchmark",
            "tune",
            "--model",
            "qwen.gguf",
            "--replace-existing",
        ])
        .expect_err("replace-existing should require apply");

        let rendered = err.to_string();
        assert!(rendered.contains("--apply"), "unexpected error: {rendered}");
    }

    #[test]
    fn hidden_gpu_run_benchmark_parses_backend() {
        let cli = Cli::parse_from(["mesh-llm", "gpus", "run-benchmark", "--backend", "cuda"]);

        let Some(Command::Gpus {
            command: Some(GpuCommand::RunBenchmark { backend }),
            ..
        }) = cli.command
        else {
            panic!("expected hidden gpu run-benchmark command");
        };

        assert_eq!(backend, GpuBenchmarkBackend::Cuda);
    }

    fn assert_gpu_command_parse(
        args: &[&str],
        expected_command_json: bool,
        expected_detect_json: Option<bool>,
    ) {
        let cli = Cli::parse_from(std::iter::once("mesh-llm").chain(args.iter().copied()));

        match cli.command.expect("gpu command expected") {
            Command::Gpus { json, command } => {
                assert_eq!(json, expected_command_json, "command json for {args:?}");
                match (command, expected_detect_json) {
                    (None, None) => {}
                    (Some(GpuCommand::Detect { json }), Some(expected_json)) => {
                        assert_eq!(json, expected_json, "detect json for {args:?}");
                    }
                    (actual, expected) => {
                        panic!(
                            "unexpected detect command for {args:?}: {actual:?}, expected {expected:?}"
                        );
                    }
                }
            }
            other => panic!("unexpected command for {args:?}: {other:?}"),
        }
    }

    #[test]
    fn config_validate_command_parses_config_path_and_json() {
        let cli = Cli::parse_from([
            "mesh-llm",
            "config",
            "validate",
            "--config-path",
            "mesh.toml",
            "--json",
        ]);

        let Some(Command::Config {
            command: ConfigCommand::Validate {
                config_path, json, ..
            },
        }) = cli.command
        else {
            panic!("expected config validate command");
        };
        assert_eq!(config_path, Some(PathBuf::from("mesh.toml")));
        assert!(json);
    }

    #[test]
    fn help_text_mentions_headless_keeps_management_api() {
        let help = Cli::command().render_help().to_string();
        assert!(
            help.contains("headless") || help.contains("management API"),
            "help text should mention headless or management API"
        );
    }

    #[test]
    fn opencode_command_accepts_host_flag() {
        let cli = Cli::parse_from([
            "mesh-llm",
            "opencode",
            "--host",
            "https://mesh.example.com:9443",
        ]);

        match cli.command.expect("opencode command expected") {
            Command::Opencode { model, host, write } => {
                assert_eq!(model, None);
                assert_eq!(host, "https://mesh.example.com:9443");
                assert!(!write);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn opencode_command_rejects_port_flag() {
        let err = Cli::try_parse_from(["mesh-llm", "opencode", "--port", "9337"])
            .expect_err("opencode should reject --port");

        let rendered = err.to_string();
        assert!(rendered.contains("--port"));
    }

    #[test]
    fn skills_install_accepts_global_agent_target() {
        let cli = Cli::parse_from(["mesh-llm", "skills", "install", "--agent", "global"]);

        match cli.command.expect("skills command expected") {
            Command::Skills {
                command:
                    SkillCommand::Install {
                        agent, all: false, ..
                    },
            } => {
                assert_eq!(agent, vec![SkillAgentArg::Global]);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_rejects_invalid_log_format_values() {
        let err = Cli::try_parse_from(["mesh-llm", "--log-format", "invalid"])
            .expect_err("invalid log format should be rejected");

        assert_eq!(err.kind(), ErrorKind::InvalidValue);
        let rendered = err.to_string();
        assert!(rendered.contains("--log-format <LOG_FORMAT>"));
        assert!(rendered.contains("pretty"));
        assert!(rendered.contains("json"));
    }

    #[test]
    fn cli_help_documents_log_format_flag() {
        let mut command = Cli::command();
        let help = command.render_long_help().to_string();

        assert!(help.contains("--log-format <LOG_FORMAT>"));
        assert!(help.contains("Terminal output format for app-owned runtime events"));
        assert!(help.contains("[default: pretty]"));
        assert!(help.contains("[possible values: pretty, json]"));
    }

    #[test]
    fn load_help_shows_port_default_once() {
        let help = Cli::try_parse_from(["mesh-llm", "load", "--help"])
            .expect_err("help exits through clap")
            .to_string();
        assert_eq!(help.matches("[default: 3131]").count(), 1);
        assert!(!help.contains("(default: 3131)"));
    }

    #[test]
    fn cli_log_format_selection_is_independent_across_runs() {
        let pretty = Cli::parse_from(["mesh-llm", "--log-format", "pretty"]);
        assert_eq!(pretty.logging.log_format, LogFormat::Pretty);

        let json = Cli::parse_from(["mesh-llm", "--log-format", "json"]);
        assert_eq!(json.logging.log_format, LogFormat::Json);

        let pretty_again = Cli::parse_from(["mesh-llm", "--log-format", "pretty"]);
        assert_eq!(pretty_again.logging.log_format, LogFormat::Pretty);

        let json_again = Cli::parse_from(["mesh-llm", "--log-format", "json"]);
        assert_eq!(json_again.logging.log_format, LogFormat::Json);
    }

    #[test]
    fn models_search_accepts_canonical_parameter_sort_names() {
        let cli = Cli::parse_from([
            "mesh-llm",
            "models",
            "search",
            "qwen",
            "--sort",
            "parameters-desc",
        ]);

        match cli.command.expect("models command expected") {
            Command::Models {
                command:
                    ModelsCommand::Search {
                        sort: ModelSearchSort::ParametersDesc,
                        ..
                    },
            } => {}
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn models_search_keeps_legacy_parameter_sort_aliases_parsing() {
        let cli = Cli::parse_from([
            "mesh-llm",
            "models",
            "search",
            "qwen",
            "--sort",
            "most-parameters",
        ]);

        match cli.command.expect("models command expected") {
            Command::Models {
                command:
                    ModelsCommand::Search {
                        sort: ModelSearchSort::ParametersDesc,
                        ..
                    },
            } => {}
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn models_certify_parses_package_gate_options() {
        let cli = Cli::parse_from([
            "mesh-llm",
            "models",
            "certify",
            "hf://meshllm/demo-layers@abc123",
            "--package-only",
            "--report-out",
            "/tmp/cert.json",
            "--json",
            "--prompt",
            "Say ok.",
            "--max-tokens",
            "2",
        ]);

        match cli.command.expect("models command expected") {
            Command::Models {
                command:
                    ModelsCommand::Certify {
                        model,
                        package_only: true,
                        json: true,
                        report_out: Some(report_out),
                        prompt,
                        max_tokens: 2,
                        ..
                    },
            } => {
                assert_eq!(model, "hf://meshllm/demo-layers@abc123");
                assert_eq!(report_out, std::path::PathBuf::from("/tmp/cert.json"));
                assert_eq!(prompt, "Say ok.");
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn status_accepts_the_json_flag() {
        let cli = Cli::parse_from(["mesh-llm", "status", "--json"]);
        assert!(matches!(
            cli.command,
            Some(Command::Status { json: true, .. })
        ));
        let cli = Cli::parse_from(["mesh-llm", "status"]);
        assert!(matches!(
            cli.command,
            Some(Command::Status { json: false, .. })
        ));
    }

    #[test]
    fn cli_help_documents_serve_and_client_commands() {
        let mut help_bytes = Vec::new();
        Cli::command()
            .write_help(&mut help_bytes)
            .expect("render help");
        let help_text = String::from_utf8(help_bytes).expect("utf8 help");

        assert!(help_text.contains("serve"));
        assert!(help_text.contains("Serve local models and join or publish a mesh"));
        assert!(help_text.contains("client"));
        assert!(help_text.contains("Run as a client-only mesh node with no local model required"));
    }
}

#[cfg(test)]
#[path = "plugin_install_tests.rs"]
mod plugin_install_tests;
