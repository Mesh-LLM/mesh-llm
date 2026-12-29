use std::ffi::OsString;
use std::io::Write;

use anyhow::{Context, Result, bail};
use clap::CommandFactory;
use mesh_llm_plugin_manager::{PluginStore, default_store_root};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use mesh_llm_cli::Cli;
use mesh_llm_events::CliCommandFamily;
use mesh_llm_host_runtime::command_support::plugin;

const CLI_RUN_OPERATION: &str = "cli.run";

#[derive(Debug, Serialize)]
struct PluginCliRunRequest {
    command: String,
    args: Vec<String>,
    argv: Vec<String>,
    cwd: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PluginCliRunResponse {
    #[serde(default)]
    exit_code: Option<i32>,
    #[serde(default)]
    stdout: Option<String>,
    #[serde(default)]
    stderr: Option<String>,
}

pub(crate) async fn run_external_plugin_command(cli: &Cli, raw_args: &[OsString]) -> Result<()> {
    let request = build_cli_run_request(raw_args)?;
    let command = request.command.clone();
    let spec = resolve_required_cli_plugin(cli, &command)?;
    run_plugin_cli_request(cli, spec, request).await
}

/// Resolve only the bounded audit family for an external subcommand. Failures
/// other than a confirmed missing command stay in the plugin family; no raw
/// command name or arguments leave this module.
pub(crate) fn external_cli_command_family(cli: &Cli, raw_args: &[OsString]) -> CliCommandFamily {
    let Some(command) = raw_args.first().and_then(|value| value.to_str()) else {
        return CliCommandFamily::Unknown;
    };
    match resolve_configured_cli_plugin(cli, command) {
        Ok(Some(_)) => CliCommandFamily::Plugin,
        Ok(None) => CliCommandFamily::Unknown,
        Err(_) => CliCommandFamily::Plugin,
    }
}

async fn run_plugin_cli_request(
    cli: &Cli,
    spec: plugin::ExternalPluginSpec,
    request: PluginCliRunRequest,
) -> Result<()> {
    let command = request.command.clone();
    let input_json = serde_json::to_string(&request).context("Serialize plugin CLI request")?;
    let resolved = plugin::ResolvedPlugins {
        externals: vec![spec],
        inactive: Vec::new(),
    };
    let (plugin_mesh_tx, _plugin_mesh_rx) = mpsc::channel(1);
    let manager =
        plugin::PluginManager::start(&resolved, plugin_host_mode(cli), plugin_mesh_tx).await?;
    let result = manager
        .invoke_operation_without_timeout(&command, CLI_RUN_OPERATION, &input_json)
        .await;
    manager.shutdown().await;

    let result = result?;
    handle_plugin_cli_result(&command, result)
}

fn build_cli_run_request(raw_args: &[OsString]) -> Result<PluginCliRunRequest> {
    let (command, args) = raw_args
        .split_first()
        .context("Missing external plugin command")?;
    let command = os_to_string(command, "plugin command")?;
    let args = args
        .iter()
        .map(|arg| os_to_string(arg, "plugin command argument"))
        .collect::<Result<Vec<_>>>()?;
    let argv = std::iter::once(command.clone())
        .chain(args.iter().cloned())
        .collect();
    let cwd = std::env::current_dir()
        .ok()
        .map(|path| path.display().to_string());

    Ok(PluginCliRunRequest {
        command,
        args,
        argv,
        cwd,
    })
}

fn os_to_string(value: &OsString, label: &str) -> Result<String> {
    value
        .clone()
        .into_string()
        .map_err(|_| anyhow::anyhow!("{label} must be valid UTF-8"))
}

fn resolve_required_cli_plugin(cli: &Cli, command: &str) -> Result<plugin::ExternalPluginSpec> {
    if let Some(spec) = resolve_configured_cli_plugin(cli, command)? {
        return Ok(spec);
    }
    if let Some(spec) = resolve_installed_cli_plugin(command)? {
        return Ok(spec);
    }
    bail!("{}", unknown_command_error(cli, command));
}

/// The bail message for a token that fell through to the external-plugin
/// catch-all. clap's own "did you mean" machinery never sees these tokens —
/// `external_subcommand` swallows them before the subcommand matcher runs —
/// so the same close-match pass clap uses (`all_subcommand_names()`, jaro
/// similarity above 0.7) runs here.
///
/// The `--discover` hint fires only for the bare form: the name is
/// `require_equals`, so the word after a bare `--discover` is not taken as
/// the mesh name and lands here as an unknown command instead. A non-empty
/// name means the caller already attached one (`--discover=mesh`) and the
/// unknown token is an ordinary mistake — no hint.
fn unknown_command_error(cli: &Cli, command: &str) -> String {
    let mut message = format!("Unknown command '{command}'.");
    if let Some(suggestion) = most_similar_command(command) {
        message.push_str(&format!(" Did you mean '{suggestion}'?"));
    }
    if cli.joining.discover.as_deref() == Some("") {
        message.push_str(&format!(
            " If you meant to discover and join a mesh named '{command}', attach the name with `=`: `--discover={command}`."
        ));
    }
    message.push_str(" Run `mesh-llm --help` to see available commands.");
    message
}

/// The closest known command to `command`, mirroring clap's suggestion pass:
/// every subcommand name and alias (hidden ones included, like
/// `all_subcommand_names()`), jaro confidence above 0.7, best match wins.
/// `build()` first, so clap's auto-added `help` subcommand is a candidate
/// the way it is for clap's own parse-time errors.
fn most_similar_command(command: &str) -> Option<String> {
    let mut cli = Cli::command();
    cli.build();
    let mut best: Option<(f64, String)> = None;
    for subcommand in cli.get_subcommands() {
        let mut names: Vec<String> = vec![subcommand.get_name().to_owned()];
        names.extend(subcommand.get_all_aliases().map(str::to_owned));
        for name in &names {
            let confidence = strsim::jaro(command, name);
            if confidence > 0.7 && best.as_ref().is_none_or(|(top, _)| confidence >= *top) {
                best = Some((confidence, name.clone()));
            }
        }
    }
    best.map(|(_, name)| name)
}

fn resolve_configured_cli_plugin(
    cli: &Cli,
    command: &str,
) -> Result<Option<plugin::ExternalPluginSpec>> {
    let config = plugin::load_config(cli.config.as_deref())?;
    if let Some(entry) = config.plugins.iter().find(|entry| entry.name == command) {
        if !entry.enabled.unwrap_or(true) {
            return plugin::bundled_cli_plugin_spec(command);
        }
        let options = plugin_runtime_options_from_cli(cli);
        let resolved = plugin::load_resolved_plugins(&options)?;
        let reason = resolved
            .inactive
            .iter()
            .find(|summary| summary.name == command)
            .and_then(|summary| summary.error.as_deref())
            .map(|error| format!(": {error}"))
            .unwrap_or_default();
        let spec = resolved
            .externals
            .into_iter()
            .find(|spec| spec.name == command)
            .with_context(|| {
                format!("Plugin command '{command}' is configured but not runnable{reason}")
            })?;
        return Ok(Some(spec));
    }

    if let Some(spec) = resolve_installed_cli_plugin(command)? {
        return Ok(Some(spec));
    }

    plugin::bundled_cli_plugin_spec(command)
}

fn resolve_installed_cli_plugin(command: &str) -> Result<Option<plugin::ExternalPluginSpec>> {
    let root = match default_store_root() {
        Ok(root) => root,
        Err(_) => return Ok(None),
    };
    let store = PluginStore::new(root);
    let Some(metadata) = store.load_optional(command)? else {
        return Ok(None);
    };
    if !metadata.enabled {
        return Ok(None);
    }
    let executable = metadata.executable_path();
    if !executable.exists() {
        bail!(
            "Plugin command '{}' is installed but not runnable: missing executable {}",
            metadata.name,
            executable.display()
        );
    }
    Ok(Some(plugin::ExternalPluginSpec {
        operation_bindings: Vec::new(),
        openai_exchange_grant: None,
        name: metadata.name.clone(),
        command: executable.display().to_string(),
        args: Vec::new(),
        env: Default::default(),
        settings: Default::default(),
        startup: Default::default(),
        web_ui_enabled: None,
        web_ui_primary_tab: None,
        endpoint_models: None,
        installed_metadata: Some(metadata),
    }))
}

fn plugin_host_mode(cli: &Cli) -> plugin::PluginHostMode {
    plugin::PluginHostMode {
        mesh_visibility: if cli.mesh_policy.publish || cli.nostr_discovery {
            mesh_llm_plugin::MeshVisibility::Public
        } else {
            mesh_llm_plugin::MeshVisibility::Private
        },
    }
}

fn plugin_runtime_options_from_cli(cli: &Cli) -> mesh_llm_host_runtime::RuntimeOptions {
    mesh_llm_host_runtime::RuntimeOptions {
        config: cli.config.clone(),
        publish: cli.mesh_policy.publish,
        nostr_discovery: cli.nostr_discovery,
        ..mesh_llm_host_runtime::RuntimeOptions::default()
    }
}

fn handle_plugin_cli_result(command: &str, result: plugin::ToolCallResult) -> Result<()> {
    if result.is_error {
        bail!("Plugin command '{command}' failed: {}", result.content_json);
    }

    let value = parse_result_value(&result.content_json)?;
    match value {
        serde_json::Value::Null => Ok(()),
        serde_json::Value::String(text) => {
            let mut out = mesh_llm_events::console_out();
            write!(out, "{text}")?;
            let _ = out.flush();
            Ok(())
        }
        serde_json::Value::Object(_) => handle_structured_result(command, value),
        other => {
            let mut out = mesh_llm_events::console_out();
            writeln!(out, "{}", serde_json::to_string_pretty(&other)?)?;
            Ok(())
        }
    }
}

fn parse_result_value(content_json: &str) -> Result<serde_json::Value> {
    if content_json.trim().is_empty() {
        return Ok(serde_json::Value::Null);
    }
    match serde_json::from_str(content_json) {
        Ok(value) => Ok(value),
        Err(_) => Ok(serde_json::Value::String(content_json.to_string())),
    }
}

fn handle_structured_result(command: &str, value: serde_json::Value) -> Result<()> {
    let response: PluginCliRunResponse =
        serde_json::from_value(value).context("Decode plugin CLI response")?;
    if let Some(stderr) = response.stderr {
        let mut err = mesh_llm_events::console_err();
        write!(err, "{stderr}")?;
        let _ = err.flush();
    }
    if let Some(stdout) = response.stdout {
        let mut out = mesh_llm_events::console_out();
        write!(out, "{stdout}")?;
        let _ = out.flush();
    }
    if let Some(code) = response.exit_code
        && code != 0
    {
        bail!("Plugin command '{command}' exited with status {code}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{env, ffi::OsString, path::PathBuf};

    use clap::Parser;
    use mesh_llm_plugin_manager::InstalledPluginMetadata;
    use serial_test::serial;
    use tempfile::TempDir;

    use super::*;

    fn run_on_application_stack(test: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(crate::DEFAULT_THREAD_STACK_SIZE)
            .spawn(test)
            .expect("spawn application-stack test thread")
            .join()
            .expect("application-stack test should not panic");
    }

    #[test]
    fn missing_external_command_is_classified_as_unknown() {
        run_on_application_stack(|| {
            let cli = Cli::parse_from(["mesh-llm", "gpus"]);
            let family = external_cli_command_family(
                &cli,
                &[OsString::from(
                    "definitely-not-an-installed-mesh-plugin-9f4a",
                )],
            );
            assert_eq!(family, CliCommandFamily::Unknown);
        });
    }

    struct EnvGuard {
        key: &'static str,
        previous: Option<String>,
    }

    impl EnvGuard {
        fn set(key: &'static str, value: &std::path::Path) -> Self {
            let previous = env::var(key).ok();
            unsafe { env::set_var(key, value) };
            Self { key, previous }
        }

        fn unset(key: &'static str) -> Self {
            let previous = env::var(key).ok();
            unsafe { env::remove_var(key) };
            Self { key, previous }
        }
    }

    /// An inherited override must not make the config of a test invalid.
    fn without_config_overrides() -> Vec<EnvGuard> {
        mesh_llm_config::CONFIG_OVERRIDE_ENV_NAMES
            .iter()
            .map(|&key| EnvGuard::unset(key))
            .collect()
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(value) => unsafe { env::set_var(self.key, value) },
                None => unsafe { env::remove_var(self.key) },
            }
        }
    }

    fn cli_with_missing_config(temp: &TempDir) -> Cli {
        Cli::parse_from(vec![
            OsString::from("mesh-llm"),
            OsString::from("--config"),
            temp.path().join("missing-config.toml").into_os_string(),
        ])
    }

    fn installed_metadata(name: &str, install_path: PathBuf) -> InstalledPluginMetadata {
        InstalledPluginMetadata {
            name: name.to_string(),
            source_repository: "https://github.com/mesh-llm/demo".to_string(),
            installed_version: "v1.0.0".to_string(),
            target_triple: "test-target".to_string(),
            downloaded_asset_name: "demo.tar.gz".to_string(),
            install_path,
            enabled: true,
            default_managed: false,
            host_compatibility: None,
            allowed_surfaces: None,
            manifest: None,
            last_protocol_version: None,
            last_status: None,
            last_error: None,
            verified_sha256: None,
        }
    }

    #[test]
    #[serial]
    fn resolves_installed_cli_plugin_when_not_configured() {
        run_on_application_stack(|| {
            let _overrides = without_config_overrides();
            let temp = TempDir::new().unwrap();
            let _plugin_dir = EnvGuard::set("MESH_LLM_PLUGIN_DIR", temp.path());
            let install_path = temp.path().join("installed").join("demo");
            std::fs::create_dir_all(&install_path).unwrap();
            let executable = install_path.join(format!("demo{}", std::env::consts::EXE_SUFFIX));
            std::fs::write(&executable, "").unwrap();
            PluginStore::new(temp.path())
                .save(&installed_metadata("demo", install_path))
                .unwrap();

            let spec = resolve_required_cli_plugin(&cli_with_missing_config(&temp), "demo")
                .expect("installed plugin should resolve");

            assert_eq!(spec.name, "demo");
            assert_eq!(spec.command, executable.display().to_string());
            assert!(spec.args.is_empty());
        });
    }

    #[test]
    #[serial]
    fn installed_cli_plugin_missing_executable_is_reported() {
        run_on_application_stack(|| {
            let _overrides = without_config_overrides();
            let temp = TempDir::new().unwrap();
            let _plugin_dir = EnvGuard::set("MESH_LLM_PLUGIN_DIR", temp.path());
            let install_path = temp.path().join("installed").join("demo");
            std::fs::create_dir_all(&install_path).unwrap();
            PluginStore::new(temp.path())
                .save(&installed_metadata("demo", install_path))
                .unwrap();

            let err = resolve_required_cli_plugin(&cli_with_missing_config(&temp), "demo")
                .expect_err("missing executable should be reported");

            assert!(err.to_string().contains("installed but not runnable"));
        });
    }

    #[test]
    #[serial]
    fn a_configured_cli_plugin_that_is_not_installed_says_so() {
        run_on_application_stack(|| {
            let _overrides = without_config_overrides();
            let temp = TempDir::new().unwrap();
            let _plugin_dir = EnvGuard::set("MESH_LLM_PLUGIN_DIR", temp.path());
            let cli = cli_with_missing_config(&temp);
            std::fs::write(
                cli.config.as_deref().unwrap(),
                "[[plugin]]\nname = \"demo\"\n",
            )
            .unwrap();

            let error = resolve_required_cli_plugin(&cli, "demo")
                .expect_err("nothing can run the command")
                .to_string();

            assert!(error.contains("configured but not runnable"), "{error}");
            assert!(error.contains("mesh-llm plugins install demo"), "{error}");
        });
    }

    #[test]
    fn unknown_command_error_suggests_the_closest_command() {
        let cli = Cli::parse_from(["mesh-llm"]);
        let error = unknown_command_error(&cli, "serv");
        assert!(
            error.contains("Did you mean 'serve'?"),
            "serv should suggest serve, got: {error}"
        );
        let error = unknown_command_error(&cli, "modelss");
        assert!(
            error.contains("Did you mean 'models'?"),
            "modelss should suggest models, got: {error}"
        );
    }

    #[test]
    fn unknown_command_error_suggests_aliases_too() {
        let cli = Cli::parse_from(["mesh-llm"]);
        // `drop` is a hidden alias of `unload`.
        let error = unknown_command_error(&cli, "dropp");
        assert!(
            error.contains("Did you mean 'drop'?"),
            "dropp should suggest the drop alias, got: {error}"
        );
    }

    #[test]
    fn unknown_command_error_suggests_built_in_help() {
        let cli = Cli::parse_from(["mesh-llm"]);
        // `help` is auto-added by clap at build time; a built command's
        // suggestion set includes it, so ours must too.
        let error = unknown_command_error(&cli, "helo");
        assert!(
            error.contains("Did you mean 'help'?"),
            "helo should suggest help, got: {error}"
        );
    }

    #[test]
    fn unknown_command_error_stays_quiet_for_far_tokens() {
        let cli = Cli::parse_from(["mesh-llm"]);
        let error = unknown_command_error(&cli, "defnotacommand");
        assert!(
            !error.contains("Did you mean"),
            "a token unlike every command should not suggest, got: {error}"
        );
        assert!(error.contains("Run `mesh-llm --help`"));
    }

    #[test]
    fn unknown_command_after_bare_discover_hints_the_attached_name() {
        // `--discover lab` keeps the flag bare (require_equals) and 'lab'
        // lands on the external dispatch, exactly like the parser regression
        // test documents.
        let cli = Cli::parse_from(["mesh-llm", "--discover", "lab"]);
        let error = unknown_command_error(&cli, "lab");
        assert!(
            error.contains("`--discover=lab`"),
            "the bare discover form should hint the attached name, got: {error}"
        );
    }

    #[test]
    fn unknown_command_with_attached_discover_name_gets_no_hint() {
        // `--discover=MyMesh lab`: a mesh name is already attached, so 'lab'
        // is an ordinary unknown command, not a swallowed mesh name.
        let cli = Cli::parse_from(["mesh-llm", "--discover=MyMesh", "lab"]);
        let error = unknown_command_error(&cli, "lab");
        assert!(
            !error.contains("--discover=lab"),
            "an attached mesh name must not trigger the discover hint, got: {error}"
        );
    }

    #[test]
    fn unknown_command_without_discover_gets_no_hint() {
        let cli = Cli::parse_from(["mesh-llm"]);
        let error = unknown_command_error(&cli, "lab");
        assert!(
            !error.contains("discover and join"),
            "no discover flag, no discover hint, got: {error}"
        );
    }
}
