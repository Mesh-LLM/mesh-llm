use mesh_llm_cli::{Command, DiscoverArgs, ModelPrepareArgs, SetupArgs, UninstallArgs};

use super::{
    DEFAULT_AGENT_PORT, DEFAULT_LOCAL_PORT, ModelPrepareSummary, SummaryAssembly, administration,
    auth, benchmark, kv_cache, models, runtime,
};

/// Append the command's diagnostic summary using the assembly's redaction policy.
/// Shared-serving arguments are omitted so token and trust paths are not logged.
pub(super) fn format_command(command: &Command, assembly: &mut SummaryAssembly) {
    match command {
        Command::Hermes(args) | Command::Openclaw(args) => {
            assembly
                .command
                .push_str(if matches!(command, Command::Hermes(_)) {
                    " hermes"
                } else {
                    " openclaw"
                });
            assembly.flag("write", args.write);
            assembly.redact("--host", true);
            assembly.redact("--model", true);
            assembly.redact("--config-path", args.config_path.is_some());
            assembly.redact("--context-length", args.context_length.is_some());
        }
        Command::Serve => assembly.command.push_str(" serve"),
        Command::Client => assembly.command.push_str(" client"),
        Command::Models { command } => models::format_models(command, assembly),
        Command::Runtime { command } => runtime::format_runtime(command.as_ref(), assembly),
        Command::KvCache { command } => kv_cache::format_kv_cache(command, assembly),
        Command::Plugin { command } => administration::format_plugin(command, assembly),
        Command::Auth { command } => auth::format_auth(command, assembly),
        Command::Benchmark { command } => benchmark::format_benchmark(command, assembly),
        Command::Config { command } => administration::format_config(command, assembly),
        Command::Analytics { command } => administration::format_analytics(command, assembly),
        Command::Private { command } => administration::format_private(command, assembly),
        Command::Doctor { command, json } => {
            administration::format_doctor(command.as_ref(), *json, assembly);
        }
        Command::Skills { command } => administration::format_skills(command, assembly),
        Command::Download {
            name,
            draft,
            download_source,
            file,
        } => {
            assembly.command.push_str(" download");
            assembly.redact("name", name.is_some());
            assembly.flag("draft", *draft);
            assembly.redact("--download-source", download_source.is_some());
            assembly.redact("--file", file.is_some());
        }
        Command::Update {
            version,
            flavor,
            detect_flavor,
            plugin_set,
            skip_plugin_install,
            no_interactive,
            no_default_plugins,
        } => {
            assembly.command.push_str(" update");
            assembly.redact("--version", version.is_some());
            assembly.redact("--flavor", flavor.is_some());
            assembly.flag("detect-flavor", *detect_flavor);
            assembly.redact("--plugin-set", plugin_set.is_some());
            assembly.flag(
                "skip-plugin-install",
                *skip_plugin_install || *no_default_plugins,
            );
            assembly.flag("no-interactive", *no_interactive);
        }
        Command::Gpus { json, command } => {
            administration::format_gpus(*json, command.as_ref(), assembly);
        }
        Command::Setup(SetupArgs {
            yes,
            no_interactive,
            plugin_set,
            skip_plugin_install,
            no_default_plugins,
            service,
            no_service,
            skip_runtime,
            verbose,
        }) => {
            assembly.command.push_str(" setup");
            assembly.flag("yes", *yes);
            assembly.flag("no-interactive", *no_interactive);
            assembly.redact("--plugin-set", plugin_set.is_some());
            assembly.flag("service", *service);
            assembly.flag("no-service", *no_service);
            assembly.flag("skip-runtime", *skip_runtime);
            assembly.flag(
                "skip-plugin-install",
                *skip_plugin_install || *no_default_plugins,
            );
            assembly.flag("verbose", *verbose);
        }
        Command::Uninstall(UninstallArgs {
            dry_run,
            yes,
            keep_cache,
            keep_service_files,
            purge_config,
            keep_config,
            binary_path,
            json,
            verbose,
        }) => {
            assembly.command.push_str(" uninstall");
            assembly.flag("dry-run", *dry_run);
            assembly.flag("yes", *yes);
            assembly.flag("keep-cache", *keep_cache);
            assembly.flag("keep-service-files", *keep_service_files);
            assembly.flag("purge-config", *purge_config);
            assembly.flag("keep-config", *keep_config);
            assembly.redact("--binary-path", binary_path.is_some());
            assembly.flag("json", *json);
            assembly.flag("verbose", *verbose);
        }
        Command::Load { port, .. } => runtime::format_local_model("load", *port, assembly),
        Command::Unload { port, .. } => runtime::format_local_model("unload", *port, assembly),
        Command::Status { port, json } => {
            assembly.command.push_str(" status");
            assembly.port(*port, DEFAULT_LOCAL_PORT);
            assembly.flag("json", *json);
        }
        Command::Discover(DiscoverArgs {
            name,
            model,
            min_vram,
            region,
            auto,
            relay,
            // not summarized: audit summaries never carried the discovery
            // mode before, and the mesh-llm-events grammar has no token for it
            mesh_discovery_mode: _,
        }) => {
            assembly.command.push_str(" discover");
            assembly.redact("--name", name.is_some());
            assembly.redact("--model", model.is_some());
            assembly.redact("--min-vram", min_vram.is_some());
            assembly.redact("--region", region.is_some());
            assembly.flag("auto", *auto);
            assembly.redact("--relay", !relay.is_empty());
        }
        Command::RotateKey => assembly.command.push_str(" rotate-key"),
        Command::Goose { model, port, .. } => format_agent("goose", model, *port, assembly),
        Command::Claude { model, port, .. } => format_agent("claude", model, *port, assembly),
        Command::Pi { model, host, write } => format_client("pi", model, host, *write, assembly),
        Command::Opencode { model, host, write } => {
            format_client("opencode", model, host, *write, assembly);
        }
        Command::Stop => assembly.command.push_str(" stop"),
        Command::Completions { .. } => assembly.command.push_str(" completions"),
        Command::ServiceHost => assembly.command.push_str(" service-host"),
        Command::ModelPrepare(ModelPrepareArgs {
            source_repo,
            quant,
            target,
            model_id,
            flavor,
            timeout,
            skippy_ref,
            dry_run,
            confirm,
            follow,
            json,
            status,
            logs,
            cancel,
            list,
            update_script,
        }) => models::format_model_prepare(
            ModelPrepareSummary {
                source_repo,
                quant,
                target,
                model_id,
                flavor,
                timeout,
                skippy_ref,
                dry_run: *dry_run,
                confirm: *confirm,
                follow: *follow,
                json: *json,
                status,
                logs,
                cancel,
                list: *list,
                update_script: *update_script,
            },
            assembly,
        ),
        Command::ExternalPlugin(args) => {
            assembly.command.push_str(" external-plugin");
            assembly.redact("argv", !args.is_empty());
        }
    }
}

fn format_agent(name: &str, model: &Option<String>, port: u16, assembly: &mut SummaryAssembly) {
    assembly.command.push(' ');
    assembly.command.push_str(name);
    assembly.redact("--model", model.is_some());
    assembly.port(port, DEFAULT_AGENT_PORT);
}

fn format_client(
    name: &str,
    model: &Option<String>,
    host: &str,
    write: bool,
    assembly: &mut SummaryAssembly,
) {
    assembly.command.push(' ');
    assembly.command.push_str(name);
    assembly.redact("--model", model.is_some());
    assembly.redact("--host", host != "127.0.0.1:9337");
    assembly.flag("write", write);
}
