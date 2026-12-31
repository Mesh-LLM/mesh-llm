#![recursion_limit = "256"]

use std::io::Write;
use std::sync::Arc;
use std::{ffi::OsString, path::PathBuf};

use clap::{CommandFactory, Parser};

mod commands;
mod help_prescan;
mod runtime_session;

pub use mesh_llm_host_runtime::*;

/// Default MeshLLM application and Tokio worker thread stack size: 8 MB.
///
/// The standard Tokio default is 2 MB, which is too small for several spawned
/// futures in this codebase (startup_local_model_loop, api_proxy,
/// nostr_rediscovery, publish_loop, handle_mesh_request). Box::pin on the
/// largest spawn sites keeps most futures on the heap, but 8 MB provides a
/// safety margin for any remaining large futures or deep call chains. This
/// matches the macOS main-thread default.
///
/// Override with MESH_TOKIO_STACK_SIZE for CI or debugging (e.g. set to
/// 1048576 to catch regressions with a 1 MB clamp).
pub const DEFAULT_THREAD_STACK_SIZE: usize = 8 * 1024 * 1024;

/// Handle immutable build metadata before process-wide cache/TLS setup.
pub fn run_build_contract_if_requested() -> Option<i32> {
    let args: Vec<_> = std::env::args_os().collect();
    if !args.iter().any(|arg| arg == "--print-build-contract") {
        return None;
    }
    Some(match mesh_llm_cli::Cli::try_parse_from(args) {
        Ok(_) => match mesh_llm_commands::runtime_native::print_build_contract() {
            Ok(()) => 0,
            Err(error) => {
                let _ = writeln!(mesh_llm_events::console_err(), "{error:#}");
                1
            }
        },
        Err(error) => {
            let code = error.exit_code();
            let _ = error.print();
            code
        }
    })
}

/// Print a shell completion script and exit, before any process-wide
/// bootstrap.
///
/// A shell profile sources the completion script on every shell startup, so
/// the request must not prepare model download directories, configure the
/// Metal pipeline cache, or set up logging and reporting the way ordinary
/// commands do. `main` calls this before its bootstrap steps; the same
/// dispatch stays in `run_cli_entrypoint` for callers that enter through
/// `run_main` directly.
pub fn run_completions_if_requested() -> Option<i32> {
    let shell = requested_completions(std::env::args_os().collect())?;
    Some(match commands::print_shell_completions(shell) {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(mesh_llm_events::console_err(), "{error:#}");
            1
        }
    })
}

/// The shell whose completion script `args` asks for, when the request is one
/// the normal entrypoint would answer with a script.
///
/// Anything else stays with `run_cli_entrypoint`: a command line clap or the
/// launch surface rejects must keep producing its error, and any command line
/// the help prescan answers (`-h`, `--help`, `--help-advanced`, and the
/// runtime surface help forms) must keep printing help. The checks mirror that
/// entrypoint, so this early return never accepts an argument list it would
/// reject or replaces a template it would print.
fn requested_completions(args: Vec<OsString>) -> Option<clap_complete::Shell> {
    // Every invocation passes through here, so the cheap token check comes
    // first: answering the help question builds the clap command tree.
    if !args.iter().any(|arg| arg == "completions") {
        return None;
    }
    // Whatever the help prescan answers must stay with the normal entrypoint,
    // so ask it instead of repeating part of its rule here. It matches raw
    // tokens: an argument that takes hyphenated values (`--plugin-arg -h`)
    // consumes one as its value, and the normal path still prints help.
    if help_prescan::claims_help_request(&args) {
        return None;
    }
    let normalized = mesh_llm_cli::normalize_runtime_surface_args(args);
    let cli = mesh_llm_cli::Cli::try_parse_from(normalized.normalized.clone()).ok()?;
    if mesh_llm_cli::memberships::validate_launch(&cli, &normalized).is_err() {
        return None;
    }
    match cli.command {
        Some(mesh_llm_cli::Command::Completions { shell }) => Some(shell),
        _ => None,
    }
}

pub async fn run_main() -> i32 {
    match run_cli_entrypoint().await {
        Ok(()) => 0,
        Err(err) => {
            if let Some(exit) = err.downcast_ref::<mesh_llm_events::ReportedExit>() {
                return exit.0;
            }
            report_fatal_error(&err).await;
            1
        }
    }
}

/// Shows the error that ends the process. The output surface writes it in the
/// background, so wait until it has.
async fn report_fatal_error(err: &anyhow::Error) {
    let _ = mesh_llm_tui::emit_fatal_error(err);
    let _ = mesh_llm_events::flush_output().await;
}

async fn run_cli_entrypoint() -> anyhow::Result<()> {
    let raw_args: Vec<_> = std::env::args_os().collect();
    if help_prescan::maybe_print_binary_help(&raw_args) {
        emit_early_cli_process_event(
            &raw_args,
            mesh_llm_events::CliCommandFamily::Process,
            mesh_llm_events::CliCommandOutcome::Completed,
        )
        .await;
        return Ok(());
    }

    let normalized_args = mesh_llm_cli::normalize_runtime_surface_args(raw_args);
    let parsed =
        mesh_llm_cli::Cli::try_parse_from(normalized_args.normalized.clone()).and_then(|cli| {
            mesh_llm_cli::memberships::validate_launch(&cli, &normalized_args)?;
            Ok(cli)
        });
    let cli = match parsed {
        Ok(cli) => cli,
        Err(error) => {
            let outcome = parse_exit_outcome(&error);
            let family = if error.kind() == clap::error::ErrorKind::DisplayVersion {
                mesh_llm_events::CliCommandFamily::Process
            } else {
                parse_failure_family(
                    &normalized_args.normalized,
                    normalized_args.explicit_surface,
                )
            };
            emit_early_cli_process_event(&normalized_args.normalized, family, outcome).await;
            let exit_code = error.exit_code();
            let _ = error.print();
            return Err(anyhow::Error::new(mesh_llm_events::ReportedExit(exit_code)));
        }
    };
    if cli.print_build_contract {
        return mesh_llm_commands::runtime_native::print_build_contract();
    }
    // Sourced from a shell profile on every startup, so it must not set up
    // durable logging or report usage the way the one-shot commands below do.
    // `main` already answered this before the process bootstrap; this arm
    // covers callers that enter through `run_main` without one.
    if let Some(mesh_llm_cli::Command::Completions { shell }) = cli.command.as_ref() {
        return commands::print_shell_completions(*shell);
    }
    mesh_llm_commands::usage_reporting::init_for_cli(&cli);
    let warning = mesh_llm_cli::legacy_runtime_surface_warning(
        &cli,
        &normalized_args.original,
        normalized_args.explicit_surface,
    );
    let explicit_surface = normalized_args
        .explicit_surface
        .or(match cli.command.as_ref() {
            Some(mesh_llm_cli::Command::Serve) => Some(mesh_llm_cli::RuntimeSurface::Serve),
            Some(mesh_llm_cli::Command::Client) => Some(mesh_llm_cli::RuntimeSurface::Client),
            _ => None,
        })
        .map(map_runtime_surface);

    // Command lifecycle events are terminal noise for one-shot commands unless
    // the user asked for verbose output with --debug. The durable audit bridge
    // installed below is unaffected by this toggle.
    mesh_llm_events::set_cli_command_event_verbose(cli.logging.debug);

    if cli.command.as_ref().is_some_and(|c| {
        !matches!(
            c,
            mesh_llm_cli::Command::Serve | mesh_llm_cli::Command::Client
        )
    }) {
        let family = cli
            .command
            .as_ref()
            .map_or(mesh_llm_events::CliCommandFamily::Unknown, |command| {
                mesh_llm_commands::operational_logging::command_family(command)
            });
        // Install the durable audit bridge before command dispatch. This
        // performs only config-backed logging setup; one-shot commands do not
        // need a native runtime, a model, or serving infrastructure.
        let logging_initialized =
            mesh_llm_host_runtime::initialize_logging_for_cli(cli.config.as_deref())
                .await
                .is_ok();
        if logging_initialized {
            install_cli_operational_audit_bridge();
        } else {
            // Logging is fail-open for one-shot commands. A missing or invalid
            // logging config must not turn an otherwise independent command
            // such as `gpus` into a startup failure.
            mesh_llm_commands::operational_logging::clear_cli_operational_audit_bridge();
        }

        // Drain whether the one-shot command succeeds or fails: the
        // dispatcher has already emitted its static terminal audit outcome in
        // either case.
        let command_dispatch = commands::dispatch(&cli).await;
        mesh_llm_commands::usage_reporting::record_cli_command(
            family,
            match &command_dispatch {
                Ok(_) => mesh_llm_events::CliCommandOutcome::Completed,
                Err(_) => mesh_llm_events::CliCommandOutcome::Failed,
            },
            command_dispatch.as_ref().err(),
        );
        if logging_initialized {
            let _ = mesh_llm_host_runtime::shutdown_logging_for_one_shot_cli().await;
        }
        mesh_llm_commands::operational_logging::clear_cli_operational_audit_bridge();
        // Drain before returning: a one-shot command exits immediately after
        // this, and anything still queued would be lost.
        mesh_llm_commands::usage_reporting::shutdown().await;
        if command_dispatch? {
            return Ok(());
        }
    }
    let session = mesh_llm_commands::usage_reporting::ServeSession::start(&cli);
    let options = runtime_options_from_cli(cli);
    runtime_session::run(options, explicit_surface, warning, session).await
}

async fn emit_early_cli_process_event(
    args: &[OsString],
    family: mesh_llm_events::CliCommandFamily,
    outcome: mesh_llm_events::CliCommandOutcome,
) {
    // Parse has not succeeded yet, so read --debug straight from argv to keep
    // early process events consistent with the --debug presentation toggle.
    mesh_llm_events::set_cli_command_event_verbose(args.iter().any(|arg| arg == "--debug"));
    let config_path = config_path_from_args(args);
    mesh_llm_commands::usage_reporting::init_for_unparsed(args, config_path.as_deref());
    let logging_initialized =
        mesh_llm_host_runtime::initialize_logging_for_cli(config_path.as_deref())
            .await
            .is_ok();
    if logging_initialized {
        install_cli_operational_audit_bridge();
    }
    mesh_llm_commands::operational_logging::emit_cli_process_event(family, outcome);
    // A parse failure carries no error chain to classify.
    mesh_llm_commands::usage_reporting::record_cli_command(family, outcome, None);
    if logging_initialized {
        let _ = mesh_llm_host_runtime::shutdown_logging_for_one_shot_cli().await;
    }
    mesh_llm_commands::operational_logging::clear_cli_operational_audit_bridge();
    // This path returns straight to `main`, so drain here too.
    mesh_llm_commands::usage_reporting::shutdown().await;
}

fn parse_exit_outcome(error: &clap::Error) -> mesh_llm_events::CliCommandOutcome {
    match error.kind() {
        clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion => {
            mesh_llm_events::CliCommandOutcome::Completed
        }
        _ => mesh_llm_events::CliCommandOutcome::ParseFailed,
    }
}

/// Bridge command boundary emissions to the installed logging runtime so the
/// static command outcome codes become durable audit records. Callers install
/// it after either logging-only one-shot initialization or normal host/client
/// initialization, before any command/runtime surface can emit boundaries.
fn install_cli_operational_audit_bridge() {
    use mesh_llm_host_runtime::{
        OperationalAuditContext, OperationalAuditRecord, OperationalAuditSeverity,
        OperationalAuditSubjectKind,
    };

    let bridge: mesh_llm_commands::operational_logging::CliOperationalAuditBridge = Arc::new(
        |family: mesh_llm_events::CliCommandFamily,
         outcome: mesh_llm_events::CliCommandOutcome,
         summary: Option<mesh_llm_events::CliCommandSummary>| {
            let Some(state) = mesh_llm_host_runtime::logging_runtime_state() else {
                return;
            };
            let severity = match outcome {
                mesh_llm_events::CliCommandOutcome::Started
                | mesh_llm_events::CliCommandOutcome::Completed => OperationalAuditSeverity::Info,
                mesh_llm_events::CliCommandOutcome::Failed
                | mesh_llm_events::CliCommandOutcome::Rejected
                | mesh_llm_events::CliCommandOutcome::ParseFailed => {
                    OperationalAuditSeverity::Warning
                }
            };
            let record = OperationalAuditRecord::builder("cli", outcome.code())
                .severity(severity)
                .build()
                .with_context(
                    OperationalAuditContext::new()
                        .subject(OperationalAuditSubjectKind::CliCommand, family.as_str())
                        .outcome(outcome.as_str())
                        .command_summary(summary.as_ref().map_or("", |summary| summary.as_str())),
                );
            let _ = state.write_operational_audit(record);
        },
    );
    mesh_llm_commands::operational_logging::install_cli_operational_audit_bridge(bridge);
}

fn config_path_from_args(args: &[OsString]) -> Option<PathBuf> {
    for (index, argument) in args.iter().enumerate().skip(1) {
        if argument == "--config" {
            return args.get(index + 1).cloned().map(PathBuf::from);
        }
        if let Some(value) = argument
            .to_str()
            .and_then(|value| value.strip_prefix("--config="))
            && !value.is_empty()
        {
            return Some(PathBuf::from(value));
        }
    }
    None
}

fn parse_failure_family(
    args: &[OsString],
    explicit_surface: Option<mesh_llm_cli::RuntimeSurface>,
) -> mesh_llm_events::CliCommandFamily {
    use mesh_llm_events::CliCommandFamily;

    if explicit_surface.is_some() {
        return CliCommandFamily::Runtime;
    }
    let value_taking_options = mesh_llm_cli::parser::value_taking_option_names();
    let is_value_taking_option =
        |argument: &str| value_taking_options.iter().any(|option| option == argument);
    let mut skip_next = false;
    for argument in args.iter().skip(1).filter_map(|argument| argument.to_str()) {
        if skip_next {
            skip_next = false;
            continue;
        }
        if let Some((option, _value)) = argument.split_once('=')
            && is_value_taking_option(option)
        {
            continue;
        }
        if is_value_taking_option(argument) {
            skip_next = true;
            continue;
        }
        if argument.starts_with('-') {
            continue;
        }
        let family = match argument {
            "serve" | "client" => Some(CliCommandFamily::Runtime),
            "models" | "download" | "model-prepare" | "skippy-model-package" => {
                Some(CliCommandFamily::Models)
            }
            "update" | "setup" | "uninstall" => Some(CliCommandFamily::Installation),
            "gpus" | "gpu" => Some(CliCommandFamily::Hardware),
            "runtime" | "load" | "unload" | "drop" | "status" | "stop" => {
                Some(CliCommandFamily::Runtime)
            }
            "config" => Some(CliCommandFamily::Configuration),
            "doctor" => Some(CliCommandFamily::Diagnostics),
            "discover" => Some(CliCommandFamily::Discovery),
            "rotate-key" | "auth" => Some(CliCommandFamily::Identity),
            "goose" | "claude" | "pi" | "opencode" => Some(CliCommandFamily::Agent),
            "plugins" | "plugin" => Some(CliCommandFamily::Plugin),
            "skills" => Some(CliCommandFamily::Skills),
            "benchmark" => Some(CliCommandFamily::Benchmark),
            _ => None,
        };
        if let Some(family) = family {
            return family;
        }
    }
    CliCommandFamily::Unknown
}

fn runtime_help_text() -> Option<String> {
    let mut bytes = Vec::new();
    mesh_llm_cli::Cli::command()
        .write_help(&mut bytes)
        .ok()
        .and_then(|()| String::from_utf8(bytes).ok())
}

fn runtime_options_from_cli(cli: mesh_llm_cli::Cli) -> mesh_llm_host_runtime::RuntimeOptions {
    let speculative_overrides = speculative_overrides_from_cli(&cli);
    let local_stream_mode = if cli.serving.local_chat_http
        || cli.serving.local_model_only
        || cli.serving.memberships_config.is_some()
        || cli.node.client
    {
        mesh_llm_host_runtime::LocalStreamMode::Legacy
    } else {
        mesh_llm_host_runtime::RuntimeOptions::DEFAULT_LOCAL_STREAM_MODE
    };
    mesh_llm_host_runtime::RuntimeOptions {
        log_format: cli.logging.log_format,
        debug: cli.logging.debug,
        skippy_metrics_otlp_grpc: cli.logging.skippy_metrics_otlp_grpc,
        mesh_guardrails: map_mesh_guardrail_mode(cli.mesh_guardrails),
        help_text: runtime_help_text(),
        join: cli.joining.join,
        join_files: cli.joining.join_file,
        discover: cli.joining.discover,
        auto: cli.joining.auto,
        mesh_discovery_mode: map_mesh_discovery_mode(cli.joining.mesh_discovery_mode),
        model: cli.serving.model,
        gguf: cli.serving.gguf,
        memberships_config: cli.serving.memberships_config,
        mmproj: cli.serving.mmproj,
        port: cli.serving.port,
        local_model_only: cli.serving.local_model_only,
        local_stream_mode,
        native_serving_plugin: cli.serving.native_serving_plugin,
        native_serving_plugin_config: cli.serving.native_serving_plugin_config,
        native_serving_plugin_state: cli.serving.native_serving_plugin_state,
        native_serving_plugin_deadline_ms: cli.serving.native_serving_plugin_deadline_ms,
        client: cli.node.client,
        console: cli.node.console,
        headless: cli.node.headless,
        swarm_capture: cli.node.swarm_capture,
        publish: cli.mesh_policy.publish,
        mesh_name: cli.mesh_policy.mesh_name,
        region: cli.mesh_policy.region,
        min_node_version: cli.mesh_policy.min_node_version,
        max_node_version: cli.mesh_policy.max_node_version,
        min_protocol_version: cli.mesh_policy.min_protocol_version,
        max_protocol_version: cli.mesh_policy.max_protocol_version,
        require_release_attestation: cli.mesh_policy.require_release_attestation,
        require_signed_gossip: cli.mesh_policy.require_signed_gossip,
        release_signer_key: cli.mesh_policy.release_signer_key,
        name: cli.name,
        plugin: cli.plugin,
        plugin_args: cli.plugin_args,
        auto_update: cli.auto_update,
        command_is_update: matches!(cli.command, Some(mesh_llm_cli::Command::Update { .. })),
        command_uses_machine_output: command_uses_machine_output(cli.command.as_ref()),
        draft: cli.speculative.draft,
        no_draft: cli.speculative.no_draft,
        speculative_overrides,
        strategy: cli.placement.strategy.map(map_serving_strategy),
        split: cli.placement.split,
        split_topology_lock: cli.placement.split_topology_lock,
        auto_balance: cli.placement.auto_balance,
        ctx_size: cli.placement.ctx_size,
        parallel: cli.placement.parallel.map(std::num::NonZeroUsize::get),
        max_vram: cli.placement.max_vram,
        no_enumerate_host: cli.placement.no_enumerate_host,
        bin_dir: cli.placement.bin_dir,
        llama_flavor: cli.placement.llama_flavor.map(map_binary_flavor),
        device: cli.placement.device,
        tensor_split: cli.placement.tensor_split,
        relay: cli.network.relay,
        relay_auth: cli.network.relay_auth,
        disable_iroh_relays: cli.network.disable_iroh_relays,
        bind_port: cli.network.bind_port,
        bind_ip: cli.network.bind_ip,
        listen_all: cli.network.listen_all,
        max_clients: cli.network.max_clients,
        nostr_relay: cli.network.nostr_relay,
        no_console: cli.network.no_console,
        config: cli.config,
        use_default_join_token_file: true,
        kv_cache_disk: cli.kv_cache.kv_cache_disk,
        kv_cache_disk_dir: cli.kv_cache.kv_cache_disk_dir,
        kv_cache_min_free: cli.kv_cache.kv_cache_min_free,
        no_peer_model_downloads: cli.no_peer_model_downloads,
        download_source: cli.download_source,
        owner_key: cli.owner.owner_key,
        control_bind: cli.owner.control_bind,
        control_advertise_addr: cli.owner.control_advertise_addr,
        owner_required: cli.owner.owner_required,
        node_label: cli.owner.node_label,
        trust_policy: cli.owner.trust_policy.map(map_trust_policy),
        trust_owner: cli.owner.trust_owner,
        nostr_discovery: cli.nostr_discovery,
        audit_log_path: cli.logging.audit_log_path,
        audit_log_format: cli.logging.audit_log_format,
        audit_log_level: cli.logging.audit_log_level,
        audit_max_file_size: 100 * 1024 * 1024,
        audit_max_files: 10,
    }
}

fn speculative_overrides_from_cli(
    cli: &mesh_llm_cli::Cli,
) -> Option<mesh_llm_host_runtime::plugin::SpeculativeConfig> {
    let suppress_cooldown_drafts = if cli.speculative.speculative_native_mtp_allow_cooldown_drafts {
        Some(false)
    } else {
        cli.speculative
            .speculative_native_mtp_suppress_cooldown_drafts
            .then_some(true)
    };
    let mut overrides = mesh_llm_host_runtime::plugin::SpeculativeConfig::default();
    overrides.strategy = cli.speculative.speculative_strategy.clone();
    overrides.ngram_min = cli.speculative.speculative_ngram_min;
    overrides.ngram_max = cli.speculative.speculative_ngram_max;
    overrides.ngram_max_proposal_tokens = cli.speculative.speculative_ngram_max_proposal_tokens;
    overrides.ngram_proposer = cli
        .speculative
        .speculative_ngram_proposer
        .map(|proposer| proposer.as_str().to_string());
    overrides.extension_max_tokens = cli.speculative.speculative_extension_max_tokens;
    overrides.native_mtp_reject_cooldown_tokens = cli
        .speculative
        .speculative_native_mtp_reject_cooldown_tokens;
    overrides.native_mtp_suppress_cooldown_drafts = suppress_cooldown_drafts;
    overrides.native_mtp_suppress_cooldown_draft_limit = cli
        .speculative
        .speculative_native_mtp_suppress_cooldown_draft_limit;
    overrides.verify_window_min_tokens = cli.speculative.speculative_verify_window_min_tokens;
    overrides.verify_window_max_tokens = cli.speculative.speculative_verify_window_max_tokens;
    overrides.verify_window_pipeline_depth =
        cli.speculative.speculative_verify_window_pipeline_depth;
    // The flag stays a number. It is a mechanism override — "use exactly this
    // budget" — and the whole point of an override is to assert a value. `auto`
    // is the absence of an assertion, so it is reachable through the config file
    // and through `--strategy interactive`, which is what composes it.
    overrides.verify_window_runahead_tokens = cli
        .speculative
        .speculative_verify_window_runahead_tokens
        .map(|tokens| {
            mesh_llm_host_runtime::sdk::config::IntegerOrString::Integer(i64::from(tokens))
        });
    overrides.ngram_fallback = cli
        .speculative
        .speculative_ngram_fallback
        .map(|fallback| fallback.as_str().to_string());
    // `--draft` and `--draft-max` set `draft_model` and `draft_max_tokens`,
    // as the config file would. A relative draft path is anchored to the
    // directory the command ran from.
    overrides.draft_model = cli.speculative.draft.as_deref().map(|path| {
        std::path::absolute(path)
            .unwrap_or_else(|_| path.to_path_buf())
            .display()
            .to_string()
    });
    overrides.draft_max_tokens = cli.speculative.draft_max.map(u32::from);
    // `--no-draft` turns the automatic defaults off as `spec_default = false`
    // does: no sibling draft, catalog DFlash pairing or native MTP unless a
    // strategy or draft is configured.
    overrides.spec_default = cli
        .speculative
        .no_draft
        .then_some(mesh_llm_host_runtime::sdk::config::BoolOrAuto::Bool(false));
    (overrides != Default::default()).then_some(overrides)
}

fn command_uses_machine_output(command: Option<&mesh_llm_cli::Command>) -> bool {
    matches!(
        command,
        Some(mesh_llm_cli::Command::Doctor {
            json: true,
            command: None,
        }) | Some(mesh_llm_cli::Command::Runtime {
            command: Some(
                mesh_llm_cli::runtime::RuntimeCommand::List { json: true, .. }
                    | mesh_llm_cli::runtime::RuntimeCommand::Install { json: true, .. }
                    | mesh_llm_cli::runtime::RuntimeCommand::Remove { json: true, .. }
                    | mesh_llm_cli::runtime::RuntimeCommand::Prune { json: true, .. },
            ),
        })
    )
}

fn map_runtime_surface(
    surface: mesh_llm_cli::RuntimeSurface,
) -> mesh_llm_host_runtime::RuntimeSurface {
    match surface {
        mesh_llm_cli::RuntimeSurface::Serve => mesh_llm_host_runtime::RuntimeSurface::Serve,
        mesh_llm_cli::RuntimeSurface::Client => mesh_llm_host_runtime::RuntimeSurface::Client,
    }
}

fn map_mesh_discovery_mode(
    mode: mesh_llm_cli::MeshDiscoveryMode,
) -> mesh_llm_host_runtime::discovery::MeshDiscoveryMode {
    match mode {
        mesh_llm_cli::MeshDiscoveryMode::Nostr => {
            mesh_llm_host_runtime::discovery::MeshDiscoveryMode::Nostr
        }
        mesh_llm_cli::MeshDiscoveryMode::Mdns => {
            mesh_llm_host_runtime::discovery::MeshDiscoveryMode::Mdns
        }
    }
}

fn map_mesh_guardrail_mode(
    mode: mesh_llm_cli::MeshGuardrailCliMode,
) -> mesh_llm_host_runtime::MeshGuardrailMode {
    match mode {
        mesh_llm_cli::MeshGuardrailCliMode::Disabled => {
            mesh_llm_host_runtime::MeshGuardrailMode::Disabled
        }
        mesh_llm_cli::MeshGuardrailCliMode::Metrics => {
            mesh_llm_host_runtime::MeshGuardrailMode::Metrics
        }
        mesh_llm_cli::MeshGuardrailCliMode::Enforce => {
            mesh_llm_host_runtime::MeshGuardrailMode::Enforce
        }
    }
}

fn map_binary_flavor(flavor: mesh_llm_cli::BinaryFlavor) -> mesh_llm_system::backend::BinaryFlavor {
    match flavor {
        mesh_llm_cli::BinaryFlavor::Cpu => mesh_llm_system::backend::BinaryFlavor::Cpu,
        mesh_llm_cli::BinaryFlavor::Cuda => mesh_llm_system::backend::BinaryFlavor::Cuda,
        mesh_llm_cli::BinaryFlavor::Rocm => mesh_llm_system::backend::BinaryFlavor::Rocm,
        mesh_llm_cli::BinaryFlavor::Vulkan => mesh_llm_system::backend::BinaryFlavor::Vulkan,
        mesh_llm_cli::BinaryFlavor::Metal => mesh_llm_system::backend::BinaryFlavor::Metal,
    }
}

fn map_serving_strategy(
    strategy: mesh_llm_cli::ServingStrategyCli,
) -> mesh_llm_host_runtime::ServingStrategy {
    use mesh_llm_host_runtime::ServingStrategy;
    match strategy {
        mesh_llm_cli::ServingStrategyCli::Balanced => ServingStrategy::Balanced,
        mesh_llm_cli::ServingStrategyCli::Interactive => ServingStrategy::Interactive,
        mesh_llm_cli::ServingStrategyCli::Throughput => ServingStrategy::Throughput,
    }
}

fn map_trust_policy(
    policy: mesh_llm_cli::TrustPolicy,
) -> mesh_llm_host_runtime::crypto::TrustPolicy {
    match policy {
        mesh_llm_cli::TrustPolicy::Off => mesh_llm_host_runtime::crypto::TrustPolicy::Off,
        mesh_llm_cli::TrustPolicy::PreferOwned => {
            mesh_llm_host_runtime::crypto::TrustPolicy::PreferOwned
        }
        mesh_llm_cli::TrustPolicy::RequireOwned => {
            mesh_llm_host_runtime::crypto::TrustPolicy::RequireOwned
        }
        mesh_llm_cli::TrustPolicy::Allowlist => {
            mesh_llm_host_runtime::crypto::TrustPolicy::Allowlist
        }
    }
}

#[cfg(test)]
mod cli_entrypoint_tests {
    use clap::Parser;
    use std::ffi::OsString;

    #[test]
    fn single_mesh_chat_defaults_to_in_process_with_an_http_opt_out() {
        use mesh_llm_host_runtime::LocalStreamMode::{ExperimentalStreaming, Legacy};

        for (extra, expected) in [
            (vec![], ExperimentalStreaming),
            (vec!["--experimental-streaming"], ExperimentalStreaming),
            (vec!["--local-chat-http"], Legacy),
            (vec!["--local-model-only"], Legacy),
            (vec!["--memberships-config", "memberships.toml"], Legacy),
        ] {
            let args = mesh_llm_cli::normalize_runtime_surface_args(
                ["mesh-llm", "serve", "--gguf", "model.gguf"]
                    .into_iter()
                    .chain(extra),
            );
            let cli = mesh_llm_cli::Cli::try_parse_from(&args.normalized).unwrap();
            assert_eq!(
                super::runtime_options_from_cli(cli).local_stream_mode,
                expected,
                "{args:?}"
            );
        }
    }

    #[test]
    fn local_chat_transport_flags_conflict() {
        let err = mesh_llm_cli::Cli::try_parse_from([
            "mesh-llm",
            "--local-chat-http",
            "--experimental-streaming",
        ])
        .unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn parse_failure_family_uses_runtime_surface_and_unknown_fallback() {
        use mesh_llm_events::CliCommandFamily;

        assert_eq!(
            super::parse_failure_family(
                &[
                    OsString::from("mesh-llm"),
                    OsString::from("serve"),
                    OsString::from("--bad-flag")
                ],
                None,
            ),
            CliCommandFamily::Runtime
        );
        assert_eq!(
            super::parse_failure_family(
                &[
                    OsString::from("mesh-llm"),
                    OsString::from("client"),
                    OsString::from("--bad-flag")
                ],
                None,
            ),
            CliCommandFamily::Runtime
        );
        assert_eq!(
            super::parse_failure_family(
                &[
                    OsString::from("mesh-llm"),
                    OsString::from("--port"),
                    OsString::from("bad")
                ],
                Some(mesh_llm_cli::RuntimeSurface::Serve),
            ),
            CliCommandFamily::Runtime
        );
        assert_eq!(
            super::parse_failure_family(
                &[
                    OsString::from("mesh-llm"),
                    OsString::from("definitely-not-a-command")
                ],
                None,
            ),
            CliCommandFamily::Unknown
        );
        assert_eq!(
            super::parse_failure_family(
                &[
                    OsString::from("mesh-llm"),
                    OsString::from("--config"),
                    OsString::from("runtime"),
                    OsString::from("--bad-flag"),
                ],
                None,
            ),
            CliCommandFamily::Unknown
        );
    }

    #[test]
    fn clap_display_exits_are_completed_while_invalid_values_are_parse_failures() {
        use mesh_llm_events::CliCommandOutcome;

        let version = mesh_llm_cli::Cli::try_parse_from(["mesh-llm", "--version"])
            .expect_err("version is represented as an early clap exit");
        assert_eq!(
            super::parse_exit_outcome(&version),
            CliCommandOutcome::Completed
        );

        let invalid = mesh_llm_cli::Cli::try_parse_from(["mesh-llm", "--port", "invalid"])
            .expect_err("invalid port must fail parsing");
        assert_eq!(
            super::parse_exit_outcome(&invalid),
            CliCommandOutcome::ParseFailed
        );
    }

    #[test]
    fn parse_failure_config_path_is_used_without_retaining_other_arguments() {
        assert_eq!(
            super::config_path_from_args(&[
                OsString::from("mesh-llm"),
                OsString::from("--config"),
                OsString::from("/tmp/logging-test.toml"),
                OsString::from("--port"),
                OsString::from("private-invalid-value"),
            ]),
            Some(std::path::PathBuf::from("/tmp/logging-test.toml"))
        );
    }

    #[test]
    fn cli_ngram_override_reaches_runtime_config() {
        let normalized = mesh_llm_cli::normalize_runtime_surface_args([
            "mesh-llm",
            "serve",
            "--speculative-strategy",
            "mtp",
            "--speculative-ngram-min",
            "2",
            "--speculative-ngram-max",
            "6",
            "--speculative-ngram-max-proposal-tokens",
            "5",
        ]);
        let cli = mesh_llm_cli::Cli::try_parse_from(normalized.normalized).expect("CLI parses");

        let config = super::speculative_overrides_from_cli(&cli)
            .expect("speculative flags produce an override");

        assert_eq!(config.strategy.as_deref(), Some("mtp"));
        assert_eq!(config.ngram_min, Some(2));
        assert_eq!(config.ngram_max, Some(6));
        assert_eq!(config.ngram_max_proposal_tokens, Some(5));
    }

    #[test]
    fn cli_no_draft_turns_the_automatic_speculative_defaults_off() {
        let parse = |args: &[&str]| {
            let normalized = mesh_llm_cli::normalize_runtime_surface_args(
                ["mesh-llm", "serve"].iter().chain(args).copied(),
            );
            mesh_llm_cli::Cli::try_parse_from(normalized.normalized).expect("CLI parses")
        };

        let config = super::speculative_overrides_from_cli(&parse(&["--no-draft"]))
            .expect("--no-draft produces an override");
        assert_eq!(
            config.spec_default,
            Some(mesh_llm_config::BoolOrAuto::Bool(false))
        );
        assert!(super::speculative_overrides_from_cli(&parse(&[])).is_none());
    }

    #[test]
    fn cli_draft_flags_set_the_draft_model_and_its_token_cap() {
        let parse = |args: &[&str]| {
            let normalized = mesh_llm_cli::normalize_runtime_surface_args(
                ["mesh-llm", "serve"].iter().chain(args).copied(),
            );
            mesh_llm_cli::Cli::try_parse_from(normalized.normalized).expect("CLI parses")
        };

        let config = super::speculative_overrides_from_cli(&parse(&[
            "--draft",
            "drafts/small.gguf",
            "--draft-max",
            "5",
        ]))
        .expect("draft flags produce an override");
        let draft = std::path::PathBuf::from(config.draft_model.expect("draft model"));
        assert!(draft.is_absolute(), "{}", draft.display());
        assert!(draft.ends_with("drafts/small.gguf"));
        assert_eq!(config.draft_max_tokens, Some(5));

        // Without the flag the cap stays unset, so the config file or the
        // runtime default decides it.
        let cli = parse(&["--draft", "drafts/small.gguf"]);
        let config = super::speculative_overrides_from_cli(&cli).expect("override");
        assert_eq!(config.draft_max_tokens, None);
    }
}

#[cfg(test)]
mod fatal_error_tests {
    use mesh_llm_events::{OutputEvent, OutputSink, OutputSinkFuture};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    /// An output surface on a busy machine: writing takes it a while.
    #[derive(Default)]
    struct SlowSurface {
        written: AtomicBool,
    }

    impl OutputSink for SlowSurface {
        fn emit_event(&self, _event: OutputEvent) -> std::io::Result<()> {
            Ok(())
        }

        fn flush(&self) -> OutputSinkFuture<'_, ()> {
            Box::pin(async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                self.written.store(true, Ordering::Release);
                Ok(())
            })
        }
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_fatal_error_is_written_before_the_process_ends() {
        let surface = Arc::new(SlowSurface::default());
        mesh_llm_events::set_output_sink(surface.clone());
        super::report_fatal_error(&anyhow::anyhow!("does not load")).await;
        mesh_llm_events::clear_output_sink();
        assert!(surface.written.load(Ordering::Acquire));
    }
}

#[cfg(test)]
mod completions_prescan_tests {
    use super::requested_completions;
    use std::ffi::OsString;

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn an_ordinary_completion_request_names_its_shell() {
        assert_eq!(
            requested_completions(args(&["mesh-llm", "completions", "bash"])),
            Some(clap_complete::Shell::Bash)
        );
        assert_eq!(
            requested_completions(args(&["mesh-llm", "completions", "zsh"])),
            Some(clap_complete::Shell::Zsh)
        );
    }

    #[test]
    fn other_commands_stay_with_the_normal_entrypoint() {
        assert_eq!(requested_completions(args(&["mesh-llm", "gpus"])), None);
        assert_eq!(
            requested_completions(args(&["mesh-llm", "completions"])),
            None,
            "a missing shell is a parse error, not a script"
        );
    }

    /// The help prescan answers this before clap parses anything, so the early
    /// return must not claim it.
    #[test]
    fn advanced_help_wins_over_a_completion_request() {
        assert_eq!(
            requested_completions(args(&[
                "mesh-llm",
                "--help-advanced",
                "completions",
                "bash"
            ])),
            None
        );
    }

    /// `--plugin-arg` takes hyphenated values, so that raw token can be a value
    /// rather than the flag: the parsed `help_advanced` is false, and the help
    /// prescan still answers advanced help.
    #[test]
    fn advanced_help_wins_when_a_value_variant_consumes_the_token() {
        assert_eq!(
            requested_completions(args(&[
                "mesh-llm",
                "--plugin",
                "blobstore",
                "--plugin-arg",
                "--help-advanced",
                "completions",
                "bash"
            ])),
            None
        );
    }

    /// The help prescan also claims raw `-h`/`--help` on the runtime surfaces,
    /// including one that a value-taking option consumes as its value. The
    /// early return must defer there too, or the same command line prints a
    /// script from a shell profile and help from a terminal.
    #[test]
    fn runtime_surface_help_wins_over_a_completion_request() {
        assert_eq!(
            requested_completions(args(&[
                "mesh-llm",
                "serve",
                "--help",
                "completions",
                "bash"
            ])),
            None
        );
        assert_eq!(
            requested_completions(args(&[
                "mesh-llm",
                "serve",
                "--plugin",
                "blobstore",
                "--plugin-arg",
                "-h",
                "completions",
                "bash"
            ])),
            None
        );
    }

    /// `--memberships-config` requires the explicit `serve` surface; the early
    /// return must let the normal entrypoint keep rejecting it.
    #[test]
    fn a_rejected_launch_surface_stays_with_the_normal_entrypoint() {
        assert_eq!(
            requested_completions(args(&[
                "mesh-llm",
                "--memberships-config",
                "memberships.toml",
                "completions",
                "bash"
            ])),
            None
        );
    }
}
