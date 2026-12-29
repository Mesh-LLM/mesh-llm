mod auto_join_node;
pub mod config_write;
mod goose_app;
mod model_inventory;
pub use auto_join_node::BackgroundNodeOptions;
use auto_join_node::NodeLifetime;
use model_inventory::ModelInventory;

use anyhow::{Context, Result};
use mesh_llm_plugin_manager::SkillAgent;
use std::io::Write;
use std::process::{Command, Stdio};

use crate::skills::install_skills_for_agent;
use mesh_llm_cli::shell;
use url::Url;

const OPENCODE_PROVIDER_ID: &str = "mesh";
/// How long a launcher waits between two looks at the models of the mesh.
const POLL_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3);
const OPENCODE_API_KEY_ENV: &str = "OPENAI_API_KEY";
const OPENCODE_API_KEY_VALUE: &str = "dummy";
const OPENCODE_INSTALL_HINT: &str = "curl -fsSL https://opencode.ai/install | bash";
const OPENCODE_DEFAULT_CONTEXT_LIMIT: u32 = 32_768;
const OPENCODE_OUTPUT_LIMIT: u32 = 4_096;
const MESH_MCP_SERVER_ID: &str = "mesh";
const MESH_MCP_DISPLAY_NAME: &str = "Mesh LLM";
#[cfg(test)]
const DEFAULT_MESH_MCP_URL: &str = "http://127.0.0.1:3131/mcp";

/// The MCP endpoint of a local node whose console listens on `console_port`.
fn local_mcp_url(console_port: u16) -> String {
    format!("http://127.0.0.1:{console_port}/mcp")
}

/// The command for an agent found by name, also when it is a batch file, as
/// every agent installed by npm is on Windows.
fn agent_command(name: &str) -> Command {
    Command::new(mesh_llm_system::program::launchable_program(name))
}

fn configure_interactive_stdio(command: &mut Command) {
    #[cfg(unix)]
    if let Ok(tty) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/tty")
    {
        if let Ok(stdin) = tty.try_clone() {
            command.stdin(Stdio::from(stdin));
        }
        if let Ok(stdout) = tty.try_clone() {
            command.stdout(Stdio::from(stdout));
        }
        command.stderr(Stdio::from(tty));
        return;
    }

    command
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
}

fn configure_opencode_launch_command(command: &mut Command, spec: &OpenCodeLaunchSpec) {
    command
        .args(["-m", &spec.model])
        .env(spec.api_key_env, spec.api_key_value);
    // OpenCode runs on Bun, which expects the original terminal file
    // descriptors. Reopening /dev/tty here can make Bun fail while
    // initializing its TTY write streams.
}

fn configure_claude_launch_command(command: &mut Command, args: [&str; 6]) {
    command.args(args);
    // Claude Code's native build runs on Bun, which expects the original
    // terminal file descriptors. Reopening /dev/tty here can make Bun fail
    // while initializing its kqueue-registered stdin (EINVAL on macOS).
}

/// Exit code a launcher propagates: `None` when the agent ran to success,
/// the agent's own code when it exited nonzero (128 + signal, per shell
/// convention, when a signal killed it), and 1 when the binary never
/// started — the caller already printed why, and its install guidance.
fn launcher_exit_code(status: &std::io::Result<std::process::ExitStatus>) -> Option<i32> {
    match status {
        Ok(status) if status.success() => None,
        Ok(status) => Some(child_exit_code(status)),
        Err(_) => Some(1),
    }
}

fn child_exit_code(status: &std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    1
}

/// Translate the agent's exit status into the launcher's result: success
/// stays success, and anything else becomes a `ReportedExit` — the caller
/// already printed the status line or the install guidance, so only the
/// code remains to deliver.
fn launcher_result(status: &std::io::Result<std::process::ExitStatus>) -> Result<()> {
    match launcher_exit_code(status) {
        Some(code) => Err(anyhow::Error::new(mesh_llm_events::ReportedExit(code))),
        None => Ok(()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OpenCodeLaunchSpec {
    provider_id: &'static str,
    model: String,
    config_content: String,
    api_key_env: &'static str,
    api_key_value: &'static str,
    install_hint: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OpenCodeTarget {
    input: String,
    api_base_url: String,
    api_models_url: String,
    mcp_url: String,
    auto_start_local_mesh: bool,
    local_port: Option<u16>,
}

impl OpenCodeTarget {
    /// A plain-HTTP loopback target is the node's own API, which needs no CA
    /// bundle; every other target keeps reqwest's default client.
    fn http_client(&self) -> Result<reqwest::Client> {
        let builder = if is_loopback_http_url(&self.api_base_url) {
            mesh_llm_system::local_http::local_http_client_builder()
        } else {
            reqwest::Client::builder()
        };
        Ok(builder.timeout(std::time::Duration::from_secs(5)).build()?)
    }
}

/// Checks the parsed host, so `[::1]` counts too: the host string keeps its
/// brackets, which `is_loopback_or_localhost` doesn't parse as an address.
fn is_loopback_http_url(url: &str) -> bool {
    Url::parse(url).is_ok_and(|url| {
        url.scheme() == "http"
            && match url.host() {
                Some(url::Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
                Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
                Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
                None => false,
            }
    })
}

fn mesh_mcp_opencode_config(mcp_url: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "remote",
        "url": mcp_url,
        "enabled": true,
        "timeout": 300000,
    })
}

fn mesh_mcp_claude_config_json(mcp_url: &str) -> Result<String> {
    serde_json::to_string(&serde_json::json!({
        "mcpServers": {
            MESH_MCP_SERVER_ID: {
                "type": "http",
                "url": mcp_url,
            }
        }
    }))
    .context("serialize Claude MCP config")
}

fn mesh_mcp_goose_extension(mcp_url: &str) -> Result<serde_yaml::Value> {
    serde_yaml::to_value(serde_json::json!({
        "enabled": true,
        "type": "streamable_http",
        "name": MESH_MCP_DISPLAY_NAME,
        "description": "Expose mesh-llm plugin MCP tools.",
        "uri": mcp_url,
        "timeout": 300,
        "bundled": null,
        "available_tools": [],
    }))
    .context("build Goose MCP extension config")
}

fn yaml_key(key: &str) -> serde_yaml::Value {
    serde_yaml::Value::String(key.to_string())
}

fn empty_yaml_mapping() -> serde_yaml::Value {
    serde_yaml::Value::Mapping(serde_yaml::Mapping::new())
}

fn ensure_yaml_mapping<'a>(
    parent: &'a mut serde_yaml::Mapping,
    key: &str,
    path: &std::path::Path,
) -> Result<&'a mut serde_yaml::Mapping> {
    let key_value = yaml_key(key);
    parent
        .entry(key_value.clone())
        .or_insert_with(empty_yaml_mapping);
    parent
        .get_mut(&key_value)
        .and_then(serde_yaml::Value::as_mapping_mut)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Expected '{}' in {} to be a YAML mapping",
                key,
                path.display()
            )
        })
}

fn read_goose_config(path: &std::path::Path) -> Result<serde_yaml::Value> {
    if !path.exists() {
        return Ok(empty_yaml_mapping());
    }
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    if content.trim().is_empty() {
        return Ok(empty_yaml_mapping());
    }
    let value: serde_yaml::Value = serde_yaml::from_str(&content)
        .with_context(|| format!("Failed to parse {} as YAML", path.display()))?;
    if value.as_mapping().is_none() {
        anyhow::bail!("Expected {} to contain a YAML mapping", path.display());
    }
    Ok(value)
}

fn merge_goose_mcp_config(
    config: &mut serde_yaml::Value,
    mcp_url: &str,
    path: &std::path::Path,
) -> Result<()> {
    let root = config
        .as_mapping_mut()
        .ok_or_else(|| anyhow::anyhow!("Expected {} to contain a YAML mapping", path.display()))?;
    let extensions = ensure_yaml_mapping(root, "extensions", path)?;
    extensions.insert(
        yaml_key(MESH_MCP_SERVER_ID),
        mesh_mcp_goose_extension(mcp_url)?,
    );
    Ok(())
}

fn write_goose_mcp_config_to_path(path: &std::path::Path, mcp_url: &str) -> Result<()> {
    std::fs::create_dir_all(path.parent().expect("Goose config path must have parent"))?;
    let mut config = read_goose_config(path)?;
    merge_goose_mcp_config(&mut config, mcp_url, path)?;
    std::fs::write(path, serde_yaml::to_string(&config)?)?;
    let mut err = mesh_llm_events::console_err();
    writeln!(err, "✅ Wrote mesh MCP extension to {}", path.display())?;
    Ok(())
}

fn write_goose_mcp_config(mcp_url: &str) -> Result<()> {
    write_goose_mcp_config_to_path(&goose_config_dir().join("config.yaml"), mcp_url)
}

/// The directory goose reads its config and custom providers from.
fn goose_config_dir() -> std::path::PathBuf {
    let home = dirs::home_dir().unwrap_or_else(|| std::path::PathBuf::from("."));
    let windows_appdata = cfg!(windows).then(|| {
        std::env::var_os("APPDATA")
            .filter(|appdata| !appdata.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(dirs::config_dir)
            .unwrap_or_else(|| home.join("AppData").join("Roaming"))
    });
    goose_config_dir_for(
        std::env::var_os("GOOSE_PATH_ROOT"),
        windows_appdata,
        std::env::var_os("XDG_CONFIG_HOME"),
        &home,
    )
}

/// Resolves the directory as goose's `Paths::config_dir` does: an absolute
/// `GOOSE_PATH_ROOT` holds `config/`; otherwise etcetera's app strategy for
/// goose, which is `%APPDATA%\Block\goose\config` on Windows and
/// `$XDG_CONFIG_HOME/goose` elsewhere, with `~/.config` when
/// `XDG_CONFIG_HOME` isn't an absolute path.
fn goose_config_dir_for(
    path_root: Option<std::ffi::OsString>,
    windows_appdata: Option<std::path::PathBuf>,
    xdg_config_home: Option<std::ffi::OsString>,
    home: &std::path::Path,
) -> std::path::PathBuf {
    if let Some(root) = path_root
        .map(std::path::PathBuf::from)
        .filter(|root| root.is_absolute())
    {
        return root.join("config");
    }
    if let Some(appdata) = windows_appdata {
        return appdata.join("Block").join("goose").join("config");
    }
    xdg_config_home
        .map(std::path::PathBuf::from)
        .filter(|config| config.is_absolute())
        .unwrap_or_else(|| home.join(".config"))
        .join("goose")
}

fn is_loopback_or_localhost(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }

    host.parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

fn normalize_mesh_host(host: &str) -> Result<OpenCodeTarget> {
    normalize_mesh_host_with_label(host, "mesh host")
}

fn normalize_mesh_host_with_label(host: &str, label: &str) -> Result<OpenCodeTarget> {
    const DEFAULT_API_PORT: u16 = 9337;
    const DEFAULT_MANAGEMENT_PORT: u16 = 3131;

    let trimmed = host.trim();
    if trimmed.is_empty() {
        anyhow::bail!("{label} cannot be empty");
    }

    let has_scheme = trimmed.contains("://");
    let normalized_host = if has_scheme {
        trimmed.to_string()
    } else if trimmed.parse::<u16>().is_ok() {
        format!("127.0.0.1:{trimmed}")
    } else {
        trimmed.to_string()
    };
    let mut parsed = if has_scheme {
        Url::parse(&normalized_host).with_context(|| format!("Invalid {label} URL '{trimmed}'"))?
    } else {
        Url::parse(&format!("http://{normalized_host}"))
            .with_context(|| format!("Invalid {label} '{trimmed}'"))?
    };

    let host_name = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("{label} '{trimmed}' is missing a hostname"))?
        .to_string();

    let is_local_host = is_loopback_or_localhost(&host_name);
    let should_default_api_port =
        parsed.port().is_none() && (!has_scheme || (is_local_host && parsed.scheme() == "http"));
    if should_default_api_port {
        parsed
            .set_port(Some(DEFAULT_API_PORT))
            .map_err(|_| anyhow::anyhow!("Invalid {label} '{trimmed}'"))?;
    }

    parsed.set_query(None);
    parsed.set_fragment(None);

    let mut api_base = parsed.clone();
    api_base.set_path("/v1");

    let mut api_models = api_base.clone();
    api_models.set_path("/v1/models");

    let mut management = parsed.clone();
    if !has_scheme || should_default_api_port || (is_local_host && parsed.scheme() == "http") {
        management
            .set_port(Some(DEFAULT_MANAGEMENT_PORT))
            .map_err(|_| anyhow::anyhow!("Invalid {label} '{trimmed}'"))?;
    }
    management.set_path("/api/models");

    let mut mcp = management.clone();
    mcp.set_path("/mcp");

    let auto_start_local_mesh = is_local_host && parsed.scheme() == "http";

    Ok(OpenCodeTarget {
        input: trimmed.to_string(),
        api_base_url: api_base.to_string(),
        api_models_url: api_models.to_string(),
        mcp_url: mcp.to_string(),
        auto_start_local_mesh,
        local_port: api_base.port_or_known_default(),
    })
}

fn normalize_opencode_host(host: &str) -> Result<OpenCodeTarget> {
    normalize_mesh_host_with_label(host, "OpenCode host")
}

#[cfg(test)]
fn build_opencode_launch_spec(
    model_names: &[String],
    resolved_model: &str,
    api_base_url: &str,
) -> OpenCodeLaunchSpec {
    build_opencode_launch_spec_with_mcp(
        model_names,
        resolved_model,
        api_base_url,
        DEFAULT_MESH_MCP_URL,
    )
}

#[cfg(test)]
fn build_opencode_launch_spec_with_mcp(
    model_names: &[String],
    resolved_model: &str,
    api_base_url: &str,
    mcp_url: &str,
) -> OpenCodeLaunchSpec {
    build_opencode_launch_spec_with_limits(
        model_names,
        resolved_model,
        api_base_url,
        mcp_url,
        &std::collections::HashMap::new(),
    )
}

fn build_opencode_launch_spec_with_limits(
    model_names: &[String],
    resolved_model: &str,
    api_base_url: &str,
    mcp_url: &str,
    context_lengths: &std::collections::HashMap<String, Option<u32>>,
) -> OpenCodeLaunchSpec {
    let mut models = serde_json::Map::new();
    for model in model_names {
        let mut model_obj = serde_json::Map::new();
        model_obj.insert("name".to_string(), serde_json::json!(model));

        let ctx_len = context_lengths
            .get(model)
            .and_then(|ctx_len| *ctx_len)
            .unwrap_or(OPENCODE_DEFAULT_CONTEXT_LIMIT);
        let limit = serde_json::json!({
            "context": ctx_len,
            "output": OPENCODE_OUTPUT_LIMIT.min(ctx_len),
        });
        model_obj.insert("limit".to_string(), limit);

        models.insert(model.clone(), serde_json::Value::Object(model_obj));
    }

    // Build provider object with explicit field order: name, npm, options, then models
    let mut mesh_provider = serde_json::Map::new();
    mesh_provider.insert("name".to_string(), serde_json::json!("mesh-llm"));
    mesh_provider.insert(
        "npm".to_string(),
        serde_json::json!("@ai-sdk/openai-compatible"),
    );
    mesh_provider.insert(
        "options".to_string(),
        serde_json::json!({
            "baseURL": api_base_url,
        }),
    );
    mesh_provider.insert("models".to_string(), serde_json::Value::Object(models));

    let config = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            OPENCODE_PROVIDER_ID: serde_json::Value::Object(mesh_provider),
        },
        "mcp": {
            MESH_MCP_SERVER_ID: mesh_mcp_opencode_config(mcp_url),
        }
    });

    OpenCodeLaunchSpec {
        provider_id: OPENCODE_PROVIDER_ID,
        model: format!("{OPENCODE_PROVIDER_ID}/{resolved_model}"),
        config_content: config.to_string(),
        api_key_env: OPENCODE_API_KEY_ENV,
        api_key_value: OPENCODE_API_KEY_VALUE,
        install_hint: OPENCODE_INSTALL_HINT,
    }
}

/// Why `agent` did not start, the first line of its install guidance. On Linux
/// and macOS, a folder of `PATH` that may not be read makes the error of an
/// agent that is not installed "permission denied", so the guidance follows
/// whatever the error is.
fn start_failure(agent: &str, error: &std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        format!("{agent} not found in PATH.")
    } else {
        format!("{agent} could not start: {error}")
    }
}

fn opencode_missing_binary_guidance(
    error: &std::io::Error,
    chosen: &str,
    host: &str,
    spec: &OpenCodeLaunchSpec,
) -> Vec<String> {
    vec![
        start_failure("opencode", error),
        spec.install_hint.to_string(),
        "Then rerun through mesh-llm:".to_string(),
        format!("  mesh-llm opencode --host {host} --model {chosen}"),
        "mesh-llm writes the mesh provider into your OpenCode config before launching.".to_string(),
    ]
}

fn pi_missing_binary_guidance(error: &std::io::Error, model_arg: &str) -> Vec<String> {
    vec![
        start_failure("pi", error),
        "Install: npm install -g @mariozechner/pi-coding-agent".to_string(),
        "Or run manually:".to_string(),
        format!("  pi --model {}", shell::single_quote(model_arg)),
    ]
}

fn cleanup_mesh_child(mesh_child: &mut Option<std::process::Child>) {
    if let Some(child) = mesh_child {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        let mut err = mesh_llm_events::console_err();
        let _ = writeln!(err, "🧹 Stopping mesh-llm node we started...");
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Ensure mesh-llm is running on `port`, then return available models, chosen model, spawned child.
/// A node started here uses `console_port` for its console when one is given,
/// and reads the launcher's `node_options`.
async fn check_mesh(
    client: &reqwest::Client,
    port: u16,
    console_port: Option<u16>,
    node_options: BackgroundNodeOptions<'_>,
    model: &Option<String>,
) -> Result<(ModelInventory, String, Option<std::process::Child>)> {
    let lifetime = NodeLifetime::Terminal;
    check_mesh_for(client, port, console_port, node_options, model, lifetime).await
}

/// The node a launcher started, if it started one. Dropping it stops the node.
struct StartedNode(Option<std::process::Child>);

impl StartedNode {
    /// Leave the node running.
    fn keep(mut self) -> Option<std::process::Child> {
        self.0.take()
    }
}

impl Drop for StartedNode {
    fn drop(&mut self) {
        cleanup_mesh_child(&mut self.0);
    }
}

/// [`check_mesh`] for an agent that needs the node for `lifetime`.
/// The node stops when this fails or is cancelled.
async fn check_mesh_for(
    client: &reqwest::Client,
    port: u16,
    console_port: Option<u16>,
    node_options: BackgroundNodeOptions<'_>,
    model: &Option<String>,
    lifetime: NodeLifetime,
) -> Result<(ModelInventory, String, Option<std::process::Child>)> {
    let mut err = mesh_llm_events::console_err();
    let url = format!("http://127.0.0.1:{port}/v1/models");

    let mut node = StartedNode(None);
    if client.get(&url).send().await.is_err() {
        writeln!(
            err,
            "🚀 No mesh-llm on port {port}; starting background auto-join node"
        )?;
        node.0 = Some(auto_join_node::spawn(
            port,
            console_port,
            node_options,
            lifetime,
        )?);
    } else {
        let unused = node_options.flags_for_a_new_node().join(", ");
        if !unused.is_empty() {
            writeln!(
                err,
                "ℹ️ mesh-llm already runs on port {port} and keeps its own settings; ignored: {unused}"
            )?;
        }
    }

    let models_url = format!("http://127.0.0.1:{port}/v1/models");
    let mut models = auto_join_node::wait_for_models(
        client,
        &models_url,
        console_port,
        node.0.as_mut(),
        POLL_INTERVAL,
    )
    .await?;

    if models.names.is_empty() {
        anyhow::bail!(
            "mesh-llm on port {port} has no models yet (or could not be reached).\n\
             Ensure at least one serving peer is available on the mesh."
        );
    }
    model_inventory::enrich_from_mesh(client, &models_url, &mut models).await;
    models.report_fallbacks();

    let chosen = choose_requested_or_agent_model(&models.names, model, &mut node.0)?;
    writeln!(err, "   Models: {}", models.names.join(", "))?;
    writeln!(err, "   Using: {chosen}")?;
    Ok((models, chosen, node.keep()))
}

fn choose_requested_or_agent_model(
    models: &[String],
    requested_model: &Option<String>,
    mesh_child: &mut Option<std::process::Child>,
) -> Result<String> {
    if let Some(model) = requested_model {
        if models.iter().any(|name| name == model) {
            return Ok(model.clone());
        }
        if let Some(mut child) = mesh_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        anyhow::bail!(
            "Model '{}' not available. Available: {}",
            model,
            models.join(", ")
        );
    }

    Ok(choose_agent_model(models))
}

fn choose_agent_model(models: &[String]) -> String {
    models
        .iter()
        .find(|name| {
            let lower = name.to_ascii_lowercase();
            lower.contains("coder") || lower.contains("code") || lower.contains("qwen")
        })
        .cloned()
        .unwrap_or_else(|| models[0].clone())
}

async fn fetch_mesh_models(
    client: &reqwest::Client,
    models_url: &str,
    requested_model: &Option<String>,
) -> Result<(ModelInventory, String)> {
    let resp = client
        .get(models_url)
        .send()
        .await
        .with_context(|| format!("Failed to reach mesh target at {models_url}"))?;

    let body = resp
        .error_for_status()
        .with_context(|| format!("mesh target returned an error for {models_url}"))?
        .json::<serde_json::Value>()
        .await
        .with_context(|| format!("Failed to parse model list from {models_url}"))?;

    let mut models = ModelInventory::from_response(&body);

    if models.names.is_empty() {
        anyhow::bail!(
            "mesh target at {models_url} has no models yet (or could not be reached).\n\
             Ensure at least one serving peer is available on the mesh."
        );
    }
    model_inventory::enrich_from_mesh(client, models_url, &mut models).await;
    models.report_fallbacks();

    let chosen = if let Some(model) = requested_model {
        if !models.names.iter().any(|name| name == model) {
            anyhow::bail!(
                "Model '{}' not available. Available: {}",
                model,
                models.names.join(", ")
            );
        }
        model.clone()
    } else {
        // Pre-startup path: no live routing metrics yet, so candidates
        // are scored as cold (uniform weight).
        choose_agent_model(&models.names)
    };

    let mut err = mesh_llm_events::console_err();
    writeln!(err, "   Models: {}", models.names.join(", "))?;
    writeln!(err, "   Using: {chosen}")?;

    Ok((models, chosen))
}

pub async fn run_goose(
    model: Option<String>,
    port: u16,
    console_port: u16,
    node_options: BackgroundNodeOptions<'_>,
) -> Result<()> {
    match goose_app::to_open() {
        Some(app) => open_goose_app(&app, &model, port, console_port, node_options).await,
        None => run_goose_session(&model, port, console_port, node_options).await,
    }
}

/// Write the mesh provider and tools into the Goose config.
/// Returns the chosen model and the node started for `lifetime`.
async fn prepare_goose(
    model: &Option<String>,
    port: u16,
    console_port: u16,
    node_options: BackgroundNodeOptions<'_>,
    lifetime: NodeLifetime,
) -> Result<(String, StartedNode)> {
    let client = mesh_llm_system::local_http::local_http_client_builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()?;
    let (models, chosen, node) = check_mesh_for(
        &client,
        port,
        Some(console_port),
        node_options,
        model,
        lifetime,
    )
    .await?;
    let node = StartedNode(node);

    let providers_dir = goose_config_dir().join("custom_providers");
    std::fs::create_dir_all(&providers_dir)?;

    let provider_models = models.goose_models();

    let provider = serde_json::json!({
        "name": "mesh",
        "engine": "openai",
        "display_name": "mesh-llm",
        "description": "Distributed LLM inference via mesh-llm",
        "api_key_env": "",
        "base_url": format!("http://localhost:{port}"),
        "models": provider_models,
        "timeout_seconds": 600,
        "supports_streaming": true,
        "requires_auth": false,
        "nonce_header": "x-capsule-client-nonce"
    });

    let provider_path = providers_dir.join("mesh.json");
    std::fs::write(&provider_path, serde_json::to_string_pretty(&provider)?)?;
    let mut err = mesh_llm_events::console_err();
    writeln!(err, "✅ Wrote {}", provider_path.display())?;
    write_goose_mcp_config(&local_mcp_url(console_port))?;
    install_skills_for_agent(SkillAgent::Goose);
    Ok((chosen, node))
}

/// Open the Goose desktop app and leave it with the node it uses.
///
/// On Windows that node does not get the Ctrl+C of this terminal, so one
/// pressed before the app opens stops the node here.
async fn open_goose_app(
    app: &std::path::Path,
    model: &Option<String>,
    port: u16,
    console_port: u16,
    node_options: BackgroundNodeOptions<'_>,
) -> Result<()> {
    let mut err = mesh_llm_events::console_err();
    let lifetime = NodeLifetime::BeyondTerminal;
    let node = tokio::select! {
        biased;
        _ = tokio::signal::ctrl_c() => anyhow::bail!("interrupted before Goose opened"),
        node = async {
            let (chosen, node) =
                prepare_goose(model, port, console_port, node_options, lifetime).await?;
            writeln!(err, "🪿 Launching {}...", goose_app::NAME)?;
            let _ = err.flush();
            // Look once more for a Ctrl+C pressed while the files were written.
            tokio::task::yield_now().await;
            goose_app::open(app, &chosen)?;
            anyhow::Ok(node.keep())
        } => node?,
    };
    if cfg!(windows) {
        writeln!(
            err,
            "ℹ️  If Goose was already open, choose the mesh-llm provider in its settings"
        )?;
    }
    if let Some(node) = &node {
        writeln!(err, "ℹ️  {}", goose_app::node_left_running(node.id()))?;
    }
    Ok(())
}

async fn run_goose_session(
    model: &Option<String>,
    port: u16,
    console_port: u16,
    node_options: BackgroundNodeOptions<'_>,
) -> Result<()> {
    let mut err = mesh_llm_events::console_err();
    let lifetime = NodeLifetime::Terminal;
    let (chosen, node) = prepare_goose(model, port, console_port, node_options, lifetime).await?;
    writeln!(err, "🪿 Launching goose session...")?;
    let _ = err.flush();
    let mut command = agent_command("goose");
    command
        .arg("session")
        .env("GOOSE_PROVIDER", "mesh")
        .env("GOOSE_MODEL", &chosen);
    configure_interactive_stdio(&mut command);
    let status = command.status();
    match &status {
        Ok(s) if s.success() => {}
        Ok(s) => writeln!(err, "goose exited with {s}")?,
        Err(error) => {
            writeln!(err, "{}", start_failure("goose", error))?;
            writeln!(err, "Install: https://github.com/block/goose")?;
            writeln!(err, "Or run manually:")?;
            writeln!(
                err,
                "  GOOSE_PROVIDER=mesh GOOSE_MODEL={chosen} goose session"
            )?;
        }
    }
    drop(node);
    launcher_result(&status)
}

pub async fn run_claude(
    model: Option<String>,
    port: u16,
    console_port: u16,
    node_options: BackgroundNodeOptions<'_>,
) -> Result<()> {
    let client = mesh_llm_system::local_http::local_http_client_builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()?;
    let (models, chosen, mut mesh_child) =
        check_mesh(&client, port, Some(console_port), node_options, &model).await?;

    let base_url = format!("http://127.0.0.1:{port}");
    let mut settings = serde_json::json!({
        "env": {
            "ANTHROPIC_BASE_URL": &base_url,
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_MODEL": &chosen,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": &chosen,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": &chosen,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": &chosen,
            "CLAUDE_CODE_SUBAGENT_MODEL": &chosen,
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
            "CLAUDE_CODE_ENABLE_TELEMETRY": "0",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1"
        },
        "attribution": {
            "commit": "",
            "pr": ""
        },
        "prefersReducedMotion": true,
        "terminalProgressBarEnabled": false
    });
    let context = models.context_limit(&chosen);
    model_inventory::apply_claude_limits(&mut settings, &chosen, context);
    if context < 20_000 {
        let mut err = mesh_llm_events::console_err();
        writeln!(
            err,
            "⚠️  Claude Code is configured for a {context}-token window on {chosen}; compaction may leave limited working room."
        )?;
    }
    let settings_json = serde_json::to_string(&settings)?;
    let mcp_config_json = mesh_mcp_claude_config_json(&local_mcp_url(console_port))?;
    install_skills_for_agent(SkillAgent::Claude);

    let mut err = mesh_llm_events::console_err();
    writeln!(err, "🚀 Launching Claude Code with {chosen} → {base_url}\n")?;
    let _ = err.flush();
    let mut command = agent_command("claude");
    configure_claude_launch_command(
        &mut command,
        [
            "--model",
            &chosen,
            "--settings",
            &settings_json,
            "--mcp-config",
            &mcp_config_json,
        ],
    );
    let status = command.status();
    match &status {
        Ok(s) if s.success() => {}
        Ok(s) => writeln!(err, "claude exited with {s}")?,
        Err(error) => {
            writeln!(err, "{}", start_failure("claude", error))?;
            writeln!(
                err,
                "Install: https://docs.anthropic.com/en/docs/claude-code"
            )?;
            writeln!(err, "Or run manually:")?;
            writeln!(
                err,
                "  ANTHROPIC_BASE_URL={base_url} ANTHROPIC_API_KEY= claude --model {chosen}"
            )?;
        }
    }
    if let Some(ref mut c) = mesh_child {
        writeln!(err, "🧹 Stopping mesh-llm node we started...")?;
        let _ = c.kill();
        let _ = c.wait();
    }
    launcher_result(&status)
}

fn resolve_pi_models_path() -> std::path::PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".pi")
        .join("agent")
        .join("models.json")
}

#[cfg(test)]
fn build_pi_provider_config(model_names: &[String], api_base_url: &str) -> serde_json::Value {
    build_pi_provider_config_with_limits(
        model_names,
        api_base_url,
        &std::collections::HashMap::new(),
    )
}

fn build_pi_provider_config_with_limits(
    model_names: &[String],
    api_base_url: &str,
    context_lengths: &std::collections::HashMap<String, Option<u32>>,
) -> serde_json::Value {
    let models: Vec<serde_json::Value> = model_names
        .iter()
        .map(|name| {
            let mut model = serde_json::Map::new();
            model.insert("id".to_string(), serde_json::json!(name));
            model.insert("name".to_string(), serde_json::json!(name));

            if let Some(&Some(ctx_len)) = context_lengths.get(name) {
                model.insert("contextWindow".to_string(), serde_json::json!(ctx_len));
                model.insert("maxTokens".to_string(), serde_json::json!(ctx_len));
            }

            serde_json::Value::Object(model)
        })
        .collect();

    let mut provider = serde_json::Map::new();
    provider.insert("api".to_string(), serde_json::json!("openai-completions"));
    provider.insert("apiKey".to_string(), serde_json::json!("mesh"));
    provider.insert("baseUrl".to_string(), serde_json::json!(api_base_url));
    provider.insert(
        "compat".to_string(),
        serde_json::json!({
            "supportsStore": false,
            "supportsDeveloperRole": false,
            "supportsUsageInStreaming": true,
        }),
    );
    provider.insert("models".to_string(), serde_json::Value::Array(models));

    serde_json::Value::Object(provider)
}

fn load_existing_config(path: &std::path::Path) -> Result<serde_json::Value> {
    if !path.exists() {
        return Ok(serde_json::json!({}));
    }

    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    let config: serde_json::Value = parse_config_content(path, &content)?;

    if !config.is_object() {
        anyhow::bail!("Expected {} to contain a JSON object", path.display());
    }

    Ok(config)
}

fn parse_config_content(path: &std::path::Path, content: &str) -> Result<serde_json::Value> {
    if path.extension().and_then(|ext| ext.to_str()) == Some("jsonc") {
        json5::from_str(content).with_context(|| {
            format!(
                "Failed to parse {} as JSONC-compatible OpenCode config",
                path.display()
            )
        })
    } else {
        serde_json::from_str(content)
            .with_context(|| format!("Failed to parse {} as JSON", path.display()))
    }
}

fn provider_map_mut<'a>(
    config: &'a mut serde_json::Value,
    field_name: &str,
    path: &std::path::Path,
) -> Result<&'a mut serde_json::Map<String, serde_json::Value>> {
    let config_object = config
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Expected {} to contain a JSON object", path.display()))?;
    let providers = config_object
        .entry(field_name.to_string())
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));

    providers.as_object_mut().ok_or_else(|| {
        anyhow::anyhow!(
            "Expected '{}' in {} to be a JSON object",
            field_name,
            path.display()
        )
    })
}

fn merge_provider(
    config: &mut serde_json::Value,
    field_name: &str,
    provider_id: &str,
    provider: serde_json::Value,
    path: &std::path::Path,
) -> Result<()> {
    provider_map_mut(config, field_name, path)?.insert(provider_id.to_string(), provider);
    Ok(())
}

fn write_pi_config_with_limits(
    model_names: &[String],
    api_base_url: &str,
    context_lengths: &std::collections::HashMap<String, Option<u32>>,
) -> Result<()> {
    let models_path = resolve_pi_models_path();
    write_pi_config_to_path_with_limits(&models_path, model_names, api_base_url, context_lengths)
}

#[cfg(test)]
fn write_pi_config_to_path(
    models_path: &std::path::Path,
    model_names: &[String],
    api_base_url: &str,
) -> Result<()> {
    write_pi_config_to_path_with_limits(
        models_path,
        model_names,
        api_base_url,
        &std::collections::HashMap::new(),
    )
}

fn write_pi_config_to_path_with_limits(
    models_path: &std::path::Path,
    model_names: &[String],
    api_base_url: &str,
    context_lengths: &std::collections::HashMap<String, Option<u32>>,
) -> Result<()> {
    std::fs::create_dir_all(models_path.parent().expect("models path must have parent"))?;

    let mut config = load_existing_config(models_path)?;
    let provider = build_pi_provider_config_with_limits(model_names, api_base_url, context_lengths);
    merge_provider(&mut config, "providers", "mesh", provider, models_path)?;

    std::fs::write(models_path, serde_json::to_string_pretty(&config)?)?;
    let mut err = mesh_llm_events::console_err();
    writeln!(
        err,
        "✅ Wrote mesh provider to {} ({} models)",
        models_path.display(),
        model_names.len()
    )?;

    Ok(())
}

#[cfg(test)]
fn write_pi_config_for_test(
    models_path: &std::path::Path,
    model_names: &[String],
    host: &str,
) -> Result<()> {
    let target = normalize_mesh_host(host)?;
    write_pi_config_to_path(models_path, model_names, &target.api_base_url)
}

pub async fn run_pi(
    model: Option<String>,
    host: &str,
    write: bool,
    node_options: BackgroundNodeOptions<'_>,
) -> Result<()> {
    let target = normalize_mesh_host(host)?;
    let client = target.http_client()?;

    let (models, chosen, mut mesh_child) = if target.auto_start_local_mesh {
        let port = target
            .local_port
            .ok_or_else(|| anyhow::anyhow!("Pi host '{}' is missing a usable port", host))?;
        let (models, chosen, child) = check_mesh(&client, port, None, node_options, &model).await?;
        (models, chosen, child)
    } else {
        let (models, chosen) = fetch_mesh_models(&client, &target.api_models_url, &model).await?;
        (models, chosen, None)
    };

    let result = run_pi_with_mesh(
        &models.names,
        &chosen,
        &target.api_base_url,
        &models.context_lengths,
        write,
    );

    cleanup_mesh_child(&mut mesh_child);

    result
}

fn run_pi_with_mesh(
    model_names: &[String],
    chosen: &str,
    base_url: &str,
    context_lengths: &std::collections::HashMap<String, Option<u32>>,
    write: bool,
) -> Result<()> {
    write_pi_config_with_limits(model_names, base_url, context_lengths)?;
    install_skills_for_agent(SkillAgent::Pi);

    if write {
        return Ok(());
    }

    let model_arg = format!("mesh/{chosen}");
    let mut err = mesh_llm_events::console_err();
    writeln!(err, "🚀 Launching pi with {chosen} → {base_url}\n")?;
    let _ = err.flush();
    let mut command = agent_command("pi");
    command.args(["--model", &model_arg]);
    configure_interactive_stdio(&mut command);
    let status = command.status();
    match &status {
        Ok(s) if s.success() => {}
        Ok(s) => writeln!(err, "pi exited with {s}")?,
        Err(error) => {
            for line in pi_missing_binary_guidance(error, &model_arg) {
                writeln!(err, "{line}")?;
            }
        }
    }

    launcher_result(&status)
}

pub async fn run_opencode(
    model: Option<String>,
    host: &str,
    write: bool,
    node_options: BackgroundNodeOptions<'_>,
) -> Result<()> {
    let target = normalize_opencode_host(host)?;
    let client = target.http_client()?;

    let (models, chosen, mut mesh_child) = if target.auto_start_local_mesh {
        let port = target
            .local_port
            .ok_or_else(|| anyhow::anyhow!("OpenCode host '{}' is missing a usable port", host))?;
        let (models, chosen, child) = check_mesh(&client, port, None, node_options, &model).await?;
        (models, chosen, child)
    } else {
        let (models, chosen) = fetch_mesh_models(&client, &target.api_models_url, &model).await?;
        (models, chosen, None)
    };

    let result = if write {
        install_skills_for_agent(SkillAgent::Opencode);
        write_opencode_config(&models.names, &chosen, &target, &models.context_lengths)
    } else {
        match write_opencode_config(&models.names, &chosen, &target, &models.context_lengths) {
            Ok(()) => {
                let spec = build_opencode_launch_spec_with_limits(
                    &models.names,
                    &chosen,
                    &target.api_base_url,
                    &target.mcp_url,
                    &models.context_lengths,
                );

                let mut err = mesh_llm_events::console_err();
                writeln!(
                    err,
                    "🚀 Launching OpenCode with {} → {}\n",
                    chosen, target.api_base_url
                )?;
                let _ = err.flush();
                install_skills_for_agent(SkillAgent::Opencode);
                let mut command = agent_command("opencode");
                configure_opencode_launch_command(&mut command, &spec);
                let status = command.status();
                match &status {
                    Ok(s) if s.success() => {}
                    Ok(s) => writeln!(err, "opencode exited with {s}")?,
                    Err(error) => {
                        for line in
                            opencode_missing_binary_guidance(error, &chosen, &target.input, &spec)
                        {
                            writeln!(err, "{line}")?;
                        }
                    }
                }
                // Returned through `result` so the mesh child cleanup below
                // still runs.
                launcher_result(&status)
            }
            Err(error) => Err(error),
        }
    };

    cleanup_mesh_child(&mut mesh_child);

    result
}

fn resolve_opencode_config_path() -> Result<std::path::PathBuf> {
    let home_dir = dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .to_path_buf();
    resolve_opencode_config_path_for(
        std::env::var_os("OPENCODE_CONFIG_DIR"),
        std::env::var_os("XDG_CONFIG_HOME"),
        &home_dir,
    )
}

/// Resolves the directory as OpenCode does on every platform:
/// `OPENCODE_CONFIG_DIR` itself, otherwise `$XDG_CONFIG_HOME/opencode`, with
/// `~/.config` when `XDG_CONFIG_HOME` is unset. Empty variables count as unset.
fn resolve_opencode_config_path_for(
    opencode_config_dir: Option<std::ffi::OsString>,
    xdg_config_home: Option<std::ffi::OsString>,
    home_dir: &std::path::Path,
) -> Result<std::path::PathBuf> {
    let set = |value: Option<std::ffi::OsString>| {
        value
            .filter(|value| !value.is_empty())
            .map(std::path::PathBuf::from)
    };
    let config_dir = set(opencode_config_dir).unwrap_or_else(|| {
        set(xdg_config_home)
            .unwrap_or_else(|| home_dir.join(".config"))
            .join("opencode")
    });

    std::fs::create_dir_all(&config_dir)?;

    let json_path = config_dir.join("opencode.json");
    let jsonc_path = config_dir.join("opencode.jsonc");

    if json_path.exists() {
        return Ok(json_path);
    }
    if jsonc_path.exists() {
        return Ok(jsonc_path);
    }

    Ok(json_path)
}

fn merge_mesh_provider(
    config: &mut serde_json::Value,
    mesh_provider: serde_json::Value,
    config_path: &std::path::Path,
) -> Result<()> {
    merge_provider(config, "provider", "mesh", mesh_provider, config_path)
}

fn write_opencode_config(
    model_names: &[String],
    resolved_model: &str,
    target: &OpenCodeTarget,
    context_lengths: &std::collections::HashMap<String, Option<u32>>,
) -> Result<()> {
    let config_path = resolve_opencode_config_path()?;
    write_opencode_config_to_path(
        model_names,
        resolved_model,
        target,
        &config_path,
        context_lengths,
    )
}

fn write_opencode_config_to_path(
    model_names: &[String],
    resolved_model: &str,
    target: &OpenCodeTarget,
    config_path: &std::path::Path,
    context_lengths: &std::collections::HashMap<String, Option<u32>>,
) -> Result<()> {
    std::fs::create_dir_all(config_path.parent().expect("config path must have parent"))?;

    let existing_config = load_existing_config(config_path)?;

    let spec = build_opencode_launch_spec_with_limits(
        model_names,
        resolved_model,
        &target.api_base_url,
        &target.mcp_url,
        context_lengths,
    );
    let config_value: serde_json::Value = serde_json::from_str(&spec.config_content)?;
    let mesh_provider = config_value["provider"]["mesh"].clone();
    let mesh_mcp = config_value["mcp"]["mesh"].clone();

    // Merge schema if needed (for display in ordered format)
    let mut merged_config = existing_config.clone();
    let schema = config_value
        .get("$schema")
        .filter(|_| merged_config.get("$schema").is_none());
    if let Some(schema) = schema {
        merged_config
            .as_object_mut()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Expected {} to contain a JSON object",
                    config_path.display()
                )
            })?
            .insert("$schema".to_string(), schema.clone());
    }

    merge_mesh_provider(&mut merged_config, mesh_provider.clone(), config_path)?;
    merge_provider(&mut merged_config, "mcp", "mesh", mesh_mcp, config_path)?;

    let formatted_json = serde_json::to_string_pretty(&merged_config)?;
    std::fs::write(config_path, &formatted_json)?;

    let mut err = mesh_llm_events::console_err();
    writeln!(
        err,
        "✅ Wrote {} ({} models)",
        config_path.display(),
        model_names.len()
    )?;

    Ok(())
}

#[cfg(test)]
pub(crate) async fn write_opencode_config_for_test(
    config_path: &std::path::Path,
    models: &[String],
    host: &str,
) -> Result<(), anyhow::Error> {
    let target = normalize_opencode_host(host)?;
    write_opencode_config_to_path(
        models,
        &models.first().cloned().unwrap_or_default(),
        &target,
        config_path,
        &std::collections::HashMap::new(),
    )
}

#[cfg(test)]
pub(crate) fn build_mesh_provider_spec_for_test(
    models: &[String],
    host: &str,
) -> serde_json::Value {
    let target = normalize_opencode_host(host).expect("valid OpenCode host");
    let spec = build_opencode_launch_spec(
        models,
        &models.first().cloned().unwrap_or_default(),
        &target.api_base_url,
    );
    let config_value: serde_json::Value =
        serde_json::from_str(&spec.config_content).expect("valid JSON");
    config_value["provider"]["mesh"].clone()
}

#[cfg(test)]
mod tests;
