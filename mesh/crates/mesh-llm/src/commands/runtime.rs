use anyhow::{Context, Result, bail};
use serde_json::json;
use std::io::Write;
use std::path::Path;

use mesh_llm_cli::runtime::{FleetCommand, RuntimeCommand};
use mesh_llm_cli::{BinaryFlavor, MeshGuardrailCliMode};
use mesh_llm_commands::plugin_status::{
    add_plugin_status, fetch_plugin_status, plugin_status_lines,
};
use mesh_llm_commands::runtime_native::NativeRuntimeConfigSelection;
use mesh_llm_host_runtime::command_support::plugin::{MeshConfig, load_config};
use mesh_llm_system::local_http::local_http_client_builder;

mod owner_control_http;
use owner_control_http::post_runtime_payload;

pub(crate) async fn dispatch_runtime_command(
    command: Option<&RuntimeCommand>,
    config_path: Option<&Path>,
    llama_flavor: Option<BinaryFlavor>,
) -> Result<()> {
    match command {
        Some(RuntimeCommand::List {
            available,
            installed: _,
            manifest,
            bundle_dirs,
            cache_dir,
            json,
        }) => {
            let selector = available
                .then(|| native_runtime_config_selector(config_path))
                .transpose()?
                .flatten();
            mesh_llm_commands::runtime_native::run_native_runtime_list(
                *available,
                manifest.as_deref(),
                bundle_dirs,
                cache_dir.as_deref(),
                native_runtime_command_selection(selector.as_ref(), llama_flavor),
                *json,
            )
            .await
        }
        Some(RuntimeCommand::Install {
            runtime,
            manifest,
            bundle_dirs,
            cache_dir,
            json,
        }) => {
            let selector = native_runtime_config_selector(config_path)?;
            mesh_llm_commands::runtime_native::run_native_runtime_install(
                runtime.as_deref(),
                manifest.as_deref(),
                bundle_dirs,
                cache_dir.as_deref(),
                native_runtime_command_selection(selector.as_ref(), llama_flavor),
                *json,
            )
            .await
        }
        Some(RuntimeCommand::Remove {
            native_runtime_id,
            mesh_version,
            cache_dir,
            json,
        }) => mesh_llm_commands::runtime_native::run_native_runtime_remove(
            native_runtime_id,
            mesh_version.as_deref(),
            cache_dir.as_deref(),
            *json,
        ),
        Some(RuntimeCommand::Prune {
            active_only,
            mesh_version,
            cache_dir,
            json,
        }) => run_runtime_prune(
            *active_only,
            mesh_version.as_deref(),
            cache_dir.as_deref(),
            *json,
            config_path,
        ),
        Some(RuntimeCommand::Status { port }) => run_status(*port, false).await,
        Some(RuntimeCommand::Bootstrap { port, json }) => run_control_bootstrap(*port, *json).await,
        Some(RuntimeCommand::GetConfig {
            endpoint,
            port,
            json,
        }) => run_control_get_config(endpoint, *port, *json).await,
        Some(RuntimeCommand::ScanRefresh {
            endpoint,
            port,
            json,
        }) => run_control_scan_refresh(endpoint, *port, *json).await,
        Some(RuntimeCommand::LoadModel {
            endpoint,
            model,
            profile,
            port,
            json,
        }) => run_control_load_model(endpoint, model, profile.as_deref(), *port, *json).await,
        Some(RuntimeCommand::UnloadModel {
            endpoint,
            model,
            instance_id,
            port,
            json,
        }) => {
            run_control_unload_model(
                endpoint,
                model.as_deref(),
                instance_id.as_deref(),
                *port,
                *json,
            )
            .await
        }
        Some(RuntimeCommand::EnsureModel {
            endpoint,
            model,
            profile,
            port,
            json,
        }) => run_control_ensure_model(endpoint, model, profile.as_deref(), *port, *json).await,
        Some(RuntimeCommand::DrainModel {
            endpoint,
            model,
            instance_id,
            port,
            json,
        }) => {
            run_control_drain_model(
                endpoint,
                model.as_deref(),
                instance_id.as_deref(),
                *port,
                *json,
            )
            .await
        }
        Some(RuntimeCommand::RefreshInventory {
            endpoint,
            port,
            json,
        }) => run_control_refresh_inventory(endpoint, *port, *json).await,
        Some(RuntimeCommand::ApplyConfig {
            endpoint,
            expected_revision,
            config,
            port,
            json,
        }) => run_control_apply_config(endpoint, *expected_revision, config, *port, *json).await,
        Some(RuntimeCommand::Load {
            name,
            port,
            ctx_size,
            parallel,
        }) => run_load(name, *port, LoadSizing::from_flags(*ctx_size, *parallel)).await,
        Some(RuntimeCommand::Unload { name, port }) => run_drop(name, *port).await,
        Some(RuntimeCommand::Guardrails { mode, port, json }) => {
            run_set_mesh_guardrails(*mode, *port, *json).await
        }
        Some(RuntimeCommand::Fleet { command }) => run_fleet_command(command).await,
        None => run_status(3131, false).await,
    }
}

fn run_runtime_prune(
    active_only: bool,
    mesh_version: Option<&str>,
    cache_dir: Option<&Path>,
    json_output: bool,
    config_path: Option<&Path>,
) -> Result<()> {
    let selector = if mesh_version.is_none() {
        native_runtime_config_selector(config_path)?
    } else {
        None
    };
    mesh_llm_commands::runtime_native::run_native_runtime_prune(
        active_only,
        mesh_version.or_else(|| {
            selector
                .as_ref()
                .and_then(|selector| selector.mesh_version.as_deref())
        }),
        cache_dir,
        json_output,
    )
}

async fn run_fleet_command(command: &FleetCommand) -> Result<()> {
    match command {
        FleetCommand::Status {
            endpoint,
            port,
            json,
        } => run_fleet_status(endpoint.as_deref(), *port, *json).await,
    }
}

pub(crate) struct NativeRuntimeConfigSelector {
    mesh_version: Option<String>,
    skippy_abi: Option<String>,
    selection: Option<String>,
}

pub(crate) fn native_runtime_config_selector(
    config_path: Option<&Path>,
) -> Result<Option<NativeRuntimeConfigSelector>> {
    let config = load_config(config_path)?;
    let native_runtime = config.runtime.native_runtime;
    if native_runtime.mesh_version.is_none()
        && native_runtime.skippy_abi.is_none()
        && native_runtime.selection.is_none()
    {
        return Ok(None);
    }
    Ok(Some(NativeRuntimeConfigSelector {
        mesh_version: native_runtime.mesh_version,
        skippy_abi: native_runtime.skippy_abi,
        selection: native_runtime.selection,
    }))
}

pub(crate) fn native_runtime_command_selection<'a>(
    selector: Option<&'a NativeRuntimeConfigSelector>,
    llama_flavor: Option<BinaryFlavor>,
) -> NativeRuntimeConfigSelection<'a> {
    let configured_selection = selector.and_then(|selector| selector.selection.as_deref());
    NativeRuntimeConfigSelection {
        mesh_version: selector.and_then(|selector| selector.mesh_version.as_deref()),
        skippy_abi_version: selector.and_then(|selector| selector.skippy_abi.as_deref()),
        selection: mesh_llm_commands::runtime_native::native_runtime_selection(
            llama_flavor.map(crate::map_binary_flavor),
            configured_selection,
        ),
    }
}

pub(crate) async fn run_set_mesh_guardrails(
    mode: MeshGuardrailCliMode,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let body = post_runtime_payload(
        port,
        "/api/runtime/mesh-guardrails",
        &build_guardrail_mode_request(mode),
    )
    .await?;
    print_control_response("Mesh guardrails", &body, json_output)
}

pub(crate) async fn run_control_get_config(
    endpoint: &str,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let body = post_runtime_payload(
        port,
        "/api/runtime/control/get-config",
        &build_control_endpoint_request(endpoint),
    )
    .await?;
    print_control_response("Owner-control config snapshot", &body, json_output)
}

pub(crate) async fn run_control_refresh_inventory(
    endpoint: &str,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let body = post_runtime_payload(
        port,
        "/api/runtime/control/refresh-inventory",
        &build_control_endpoint_request(endpoint),
    )
    .await?;
    print_control_response("Owner-control inventory refresh", &body, json_output)
}

pub(crate) async fn run_control_scan_refresh(
    endpoint: &str,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let body = post_runtime_payload(
        port,
        "/api/runtime/control/scan-refresh",
        &build_control_endpoint_request(endpoint),
    )
    .await?;
    if json_output {
        let mut out = mesh_llm_events::machine_out();
        writeln!(out, "{}", serde_json::to_string_pretty(&body)?)?;
        return Ok(());
    }
    let mut out = mesh_llm_events::console_out();
    for line in control_scan_refresh_lines(&body) {
        writeln!(out, "{line}")?;
    }
    Ok(())
}

pub(crate) async fn run_fleet_status(
    endpoint: Option<&str>,
    port: u16,
    json_output: bool,
) -> Result<()> {
    if let Some(endpoint) = endpoint {
        let body = post_runtime_payload(
            port,
            "/api/runtime/control/fleet-status",
            &build_control_endpoint_request(endpoint),
        )
        .await?;
        print_control_response("Fleet node status", &body, json_output)
    } else {
        let token = mesh_llm_commands::owner_control::owner_control_token(port).await?;
        let client = local_http_client_builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()?;
        let url = format!("http://127.0.0.1:{port}/api/runtime/node-status");
        let response = client
            .get(&url)
            .header(reqwest::header::AUTHORIZATION, format!("Bearer {token}"))
            .send()
            .await
            .with_context(|| {
                format!("Can't connect to mesh-llm on port {port}. Is it running?")
            })?;
        let body = response.error_for_status()?.json::<serde_json::Value>().await?;
        if json_output {
            let mut out = mesh_llm_events::machine_out();
            writeln!(out, "{}", serde_json::to_string_pretty(&body)?)?;
        } else {
            let mut out = mesh_llm_events::console_out();
            writeln!(out, "Node: {}", body["node_id"].as_str().unwrap_or("?"))?;
            writeln!(out, "Version: {}", body["version"].as_str().unwrap_or("?"))?;
            if let Some(hostname) = body["hostname"].as_str() {
                writeln!(out, "Hostname: {hostname}")?;
            }
            if let Some(role) = body["runtime"]["role"].as_str() {
                writeln!(out, "Role: {role}")?;
            }
            let serving = body["runtime"]["serving_models"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            if !serving.is_empty() {
                writeln!(out, "Serving: {serving}")?;
            }
        }
        Ok(())
    }
}

pub(crate) async fn run_control_load_model(
    endpoint: &str,
    model: &str,
    profile: Option<&str>,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let body = post_runtime_payload(
        port,
        "/api/runtime/control/load-model",
        &build_lifecycle_request(endpoint, Some(model), None, profile),
    )
    .await?;
    print_control_response("Load model (owner-control)", &body, json_output)
}

pub(crate) async fn run_control_unload_model(
    endpoint: &str,
    model: Option<&str>,
    instance_id: Option<&str>,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let body = post_runtime_payload(
        port,
        "/api/runtime/control/unload-model",
        &build_lifecycle_request(endpoint, model, instance_id, None),
    )
    .await?;
    print_control_response("Unload model (owner-control)", &body, json_output)
}

pub(crate) async fn run_control_ensure_model(
    endpoint: &str,
    model: &str,
    profile: Option<&str>,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let body = post_runtime_payload(
        port,
        "/api/runtime/control/ensure-model",
        &build_lifecycle_request(endpoint, Some(model), None, profile),
    )
    .await?;
    print_control_response("Ensure model (owner-control)", &body, json_output)
}

pub(crate) async fn run_control_drain_model(
    endpoint: &str,
    model: Option<&str>,
    instance_id: Option<&str>,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let body = post_runtime_payload(
        port,
        "/api/runtime/control/drain-model",
        &build_lifecycle_request(endpoint, model, instance_id, None),
    )
    .await?;
    print_control_response("Drain model (owner-control)", &body, json_output)
}

pub(crate) async fn run_control_apply_config(
    endpoint: &str,
    expected_revision: u64,
    config_path: &Path,
    port: u16,
    json_output: bool,
) -> Result<()> {
    let config = load_mesh_config_file(config_path)?;
    let body = post_runtime_payload(
        port,
        "/api/runtime/control/apply-config",
        &build_apply_config_request(endpoint, expected_revision, &config),
    )
    .await?;
    print_control_response("Owner-control config apply", &body, json_output)
}

pub(crate) async fn run_drop(model_name: &str, port: u16) -> Result<()> {
    let client = local_http_client_builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()?;
    let encoded = percent_encode_path_segment(model_name);
    let url = format!("http://127.0.0.1:{port}/api/runtime/models/{encoded}");
    let resp = client
        .delete(&url)
        .header(
            reqwest::header::AUTHORIZATION,
            format!(
                "Bearer {}",
                mesh_llm_commands::owner_control::owner_control_token(port).await?
            ),
        )
        .send()
        .await
        .with_context(|| format!("Can't connect to mesh-llm on port {port}. Is it running?"))?;
    display_runtime_result(resp, model_name, "Unloaded").await
}

/// Optional per-load sizing; absent fields keep the node's own plan.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LoadSizing {
    ctx_size: Option<u32>,
    parallel: Option<usize>,
}

impl LoadSizing {
    pub(crate) fn from_flags(
        ctx_size: Option<std::num::NonZeroU32>,
        parallel: Option<std::num::NonZeroUsize>,
    ) -> Self {
        Self {
            ctx_size: ctx_size.map(std::num::NonZeroU32::get),
            parallel: parallel.map(std::num::NonZeroUsize::get),
        }
    }
}

fn build_load_request(model_name: &str, sizing: LoadSizing) -> serde_json::Value {
    let mut body = json!({ "model": model_name });
    if let Some(ctx_size) = sizing.ctx_size {
        body["ctx_size"] = json!(ctx_size);
    }
    if let Some(parallel) = sizing.parallel {
        body["parallel"] = json!(parallel);
    }
    body
}

const LOAD_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

pub(crate) async fn run_load(model_name: &str, port: u16, sizing: LoadSizing) -> Result<()> {
    let token = mesh_llm_commands::owner_control::owner_control_token(port).await?;
    send_load_request(model_name, port, sizing, &token, LOAD_REQUEST_TIMEOUT).await
}

pub(crate) async fn send_load_request(
    model_name: &str,
    port: u16,
    sizing: LoadSizing,
    token: &str,
    timeout: std::time::Duration,
) -> Result<()> {
    let client = local_http_client_builder()
        .connect_timeout(timeout.min(std::time::Duration::from_secs(5)))
        .timeout(timeout)
        .build()?;
    let url = format!("http://127.0.0.1:{port}/api/runtime/models");
    let resp = client
        .post(&url)
        .header(reqwest::header::AUTHORIZATION, format!("Bearer {token}"))
        .json(&build_load_request(model_name, sizing))
        .send()
        .await
        .map_err(|error| load_send_error(error, model_name, port))?;
    display_runtime_result(resp, model_name, "Loaded").await
}

/// A timeout does not establish whether the node accepted the load request.
fn load_send_error(error: reqwest::Error, model_name: &str, port: u16) -> anyhow::Error {
    let message = if error.is_connect() {
        format!("Can't connect to mesh-llm on port {port}. Is it running?")
    } else if error.is_timeout() {
        format!(
            "Load request to mesh-llm on port {port} timed out while loading {model_name}; \
             it may have been accepted and may still be running. \
             Run `mesh-llm status --port {port}` to see when it is ready."
        )
    } else {
        format!("Load request to mesh-llm on port {port} failed")
    };
    anyhow::Error::new(error).context(message)
}

async fn display_runtime_result(
    resp: reqwest::Response,
    model_name: &str,
    verb: &str,
) -> Result<()> {
    let action_inf = if verb == "Loaded" { "load" } else { "unload" };
    let is_success = resp.status().is_success();
    let body = resp.json::<serde_json::Value>().await.ok();
    let mut err = mesh_llm_events::console_err();
    if is_success {
        for line in runtime_success_lines(model_name, verb, body.as_ref()) {
            writeln!(err, "{line}")?;
        }
    } else {
        writeln!(err, "❌ Failed to {action_inf} runtime model")?;
        writeln!(err)?;
        writeln!(err, "Model: {model_name}")?;
        let reason = body
            .as_ref()
            .and_then(|value| value["error"].as_str().map(str::to_owned))
            .unwrap_or_else(|| "unknown error".to_string());
        writeln!(err, "Reason: {reason}")?;
        // The banner above is the operator-facing failure; the exit code is
        // the remaining fact scripts need, not another rendered error.
        return Err(anyhow::Error::new(mesh_llm_events::ReportedExit(1)));
    }
    Ok(())
}

fn runtime_success_lines(
    model_name: &str,
    verb: &str,
    body: Option<&serde_json::Value>,
) -> Vec<String> {
    let response_model_key = match verb {
        "Loaded" => "loaded",
        "Unloaded" => "dropped",
        _ => "model",
    };
    let display_model = body
        .and_then(|value| value[response_model_key].as_str())
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(model_name);
    let instance_id = body
        .and_then(|value| value["instance_id"].as_str())
        .filter(|value| !value.trim().is_empty());

    let mut lines = vec![
        format!("✅ {verb} runtime model"),
        String::new(),
        format!("Model: {display_model}"),
    ];
    if let Some(instance_id) = instance_id {
        lines.push(format!("Instance: {instance_id}"));
    }
    lines.push("Scope: Local node".to_string());
    lines
}

/// Percent-encode a string for use as a URL path segment.
/// Unreserved characters (A-Z a-z 0-9 - _ . ~) are passed through unchanged;
/// all other bytes are encoded as %XX.
fn percent_encode_path_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for byte in s.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            b => {
                out.push('%');
                out.push(
                    char::from_digit((b >> 4) as u32, 16)
                        .unwrap()
                        .to_ascii_uppercase(),
                );
                out.push(
                    char::from_digit((b & 0xf) as u32, 16)
                        .unwrap()
                        .to_ascii_uppercase(),
                );
            }
        }
    }
    out
}

pub(crate) async fn run_status(port: u16, json: bool) -> Result<()> {
    let client = local_http_client_builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()?;
    let runtime_body = fetch_runtime_payload(&client, port, "/api/runtime").await?;
    let processes_body = fetch_runtime_payload(&client, port, "/api/runtime/processes").await?;

    // Both output modes validate they are talking to a mesh-llm runtime API;
    // the payloads are then passed through verbatim, without a CLI schema.
    let models = runtime_body["models"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Invalid runtime status payload"))?;
    let processes = processes_body["processes"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Invalid runtime process payload"))?;

    let plugins = fetch_plugin_status(&client, port).await;

    if json {
        let mut out = mesh_llm_events::machine_out();
        let mut payload = status_json_payload(&runtime_body, &processes_body);
        add_plugin_status(&mut payload, plugins);
        writeln!(out, "{}", serde_json::to_string_pretty(&payload)?)?;
        return Ok(());
    }

    write_status(
        &mut mesh_llm_events::console_out(),
        models,
        processes,
        &plugins,
    )
}

/// The human `status` output.
fn write_status(
    out: &mut impl Write,
    models: &[serde_json::Value],
    processes: &[serde_json::Value],
    plugins: &serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    writeln!(out, "⚙️  Runtime")?;
    writeln!(out)?;

    if models.is_empty() {
        writeln!(out, "📦 Models served locally: 0")?;
        writeln!(out)?;
        writeln!(out, "No local models are currently being served.")?;
    } else {
        write_local_models(out, models, processes)?;
    }

    let plugin_lines = plugin_status_lines(plugins);
    if !plugin_lines.is_empty() {
        writeln!(out)?;
        for line in plugin_lines {
            writeln!(out, "{line}")?;
        }
    }
    Ok(())
}

fn write_local_models(
    out: &mut impl Write,
    models: &[serde_json::Value],
    processes: &[serde_json::Value],
) -> Result<()> {
    writeln!(out, "📦 Models served locally: {}", models.len())?;
    writeln!(out)?;

    writeln!(
        out,
        "{:<42} {:<12} {:<8} {:<10} {:<8} {:<6}",
        "Model", "Instance", "Backend", "State", "Pid", "Port"
    )?;
    for model in models {
        let name = model["name"].as_str().unwrap_or("unknown");
        let instance = model["instance_id"].as_str().unwrap_or("-");
        let backend = display_backend_label(model["backend"].as_str().unwrap_or("unknown"));
        let status = display_runtime_state(model["status"].as_str().unwrap_or("unknown"));
        let pid = find_pid(processes, model)
            .map(|p| p.to_string())
            .unwrap_or_else(|| "-".into());
        let port = model["port"]
            .as_u64()
            .map(|p| p.to_string())
            .unwrap_or_else(|| "-".into());
        writeln!(
            out,
            "{:<42} {:<12} {:<8} {:<10} {:<8} {:<6}",
            name, instance, backend, status, pid, port
        )?;
    }

    Ok(())
}

/// The `status --json` payload: the node's runtime and process payloads
/// verbatim under stable keys, so scripts read what the console API serves
/// without the CLI inventing a second schema to keep in sync.
fn status_json_payload(
    runtime_body: &serde_json::Value,
    processes_body: &serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({ "runtime": runtime_body, "processes": processes_body })
}

pub(crate) async fn run_control_bootstrap(port: u16, json: bool) -> Result<()> {
    let client = local_http_client_builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()?;
    let payload = fetch_runtime_payload(&client, port, "/api/runtime/control-bootstrap").await?;

    if json {
        let mut out = mesh_llm_events::machine_out();
        writeln!(out, "{}", serde_json::to_string_pretty(&payload)?)?;
        return Ok(());
    }

    let mut out = mesh_llm_events::console_out();
    for line in control_bootstrap_lines(&payload) {
        writeln!(out, "{line}")?;
    }

    Ok(())
}

fn control_bootstrap_lines(payload: &serde_json::Value) -> Vec<String> {
    let mut lines = vec![
        "🔐 Owner-control bootstrap".to_string(),
        String::new(),
        "Scope: Local node only".to_string(),
        format!(
            "Remote control requires explicit endpoint: {}",
            yes_no(
                payload["requires_explicit_remote_endpoint"]
                    .as_bool()
                    .unwrap_or(true)
            )
        ),
    ];

    if payload["enabled"].as_bool().unwrap_or(false) {
        let endpoint = payload["endpoint"].as_str().unwrap_or("pending");
        lines.push(format!("Endpoint: {endpoint}"));
        return lines;
    }

    lines.push("Endpoint: disabled".to_string());
    if let Some(reason) = payload["disabled_reason"]
        .as_str()
        .filter(|value| !value.is_empty())
    {
        lines.push(format!("Disabled reason: {}", reason.replace('_', " ")));
    }
    if let Some(message) = payload["message"]
        .as_str()
        .filter(|value| !value.is_empty())
    {
        lines.push(format!("Message: {message}"));
    }
    if let Some(commands) = payload["suggested_commands"].as_array() {
        let commands: Vec<&str> = commands
            .iter()
            .filter_map(serde_json::Value::as_str)
            .filter(|value| !value.is_empty())
            .collect();
        if !commands.is_empty() {
            lines.push("Suggested commands:".to_string());
            lines.extend(commands.into_iter().map(|command| format!("  {command}")));
        }
    }
    lines
}

fn control_scan_refresh_lines(payload: &serde_json::Value) -> Vec<String> {
    let disposition = payload["disposition"]
        .as_str()
        .unwrap_or("compatibility-limited");
    let target = payload["target_node_id"].as_str().unwrap_or("unknown");
    let entries = payload["inventory"].as_array();
    let model_count = entries.map_or(0, Vec::len);
    let total_bytes = entries
        .into_iter()
        .flatten()
        .filter_map(|entry| entry["total_size_bytes"].as_u64())
        .map(u128::from)
        .sum::<u128>();
    let mut model_refs: Vec<&str> = entries
        .into_iter()
        .flatten()
        .filter_map(|entry| entry["canonical_model_ref"].as_str())
        .collect();
    model_refs.sort_unstable();

    let mut lines = vec![
        "🔐 Owner-control scan refresh".to_string(),
        String::new(),
        format!("Disposition: {disposition}"),
        format!("Target: {target}"),
        format!("Models: {model_count}"),
        format!("Total bytes: {total_bytes}"),
    ];
    if !model_refs.is_empty() {
        lines.push("Model refs:".to_string());
        lines.extend(
            model_refs
                .into_iter()
                .map(|model_ref| format!("  {model_ref}")),
        );
    }
    lines
}

fn build_control_endpoint_request(endpoint: &str) -> serde_json::Value {
    json!({ "endpoint": endpoint })
}

fn build_lifecycle_request(
    endpoint: &str,
    model: Option<&str>,
    instance_id: Option<&str>,
    profile: Option<&str>,
) -> serde_json::Value {
    match (model, instance_id, profile) {
        (Some(model), None, Some(profile)) => {
            json!({ "endpoint": endpoint, "model": model, "profile": profile })
        }
        (Some(model), None, None) => json!({ "endpoint": endpoint, "model": model }),
        (None, Some(id), None) => json!({ "endpoint": endpoint, "instance_id": id }),
        _ => json!({ "endpoint": endpoint }),
    }
}

fn build_guardrail_mode_request(mode: MeshGuardrailCliMode) -> serde_json::Value {
    json!({ "mode": mode.as_str() })
}

fn build_apply_config_request(
    endpoint: &str,
    expected_revision: u64,
    config: &MeshConfig,
) -> serde_json::Value {
    json!({
        "endpoint": endpoint,
        "expected_revision": expected_revision,
        "config": config,
    })
}

fn load_mesh_config_file(path: &Path) -> Result<MeshConfig> {
    if !path.exists() {
        bail!(
            "Failed to read config file {}: file does not exist",
            path.display()
        );
    }
    load_config(Some(path))
}

fn print_control_response(title: &str, body: &serde_json::Value, json_output: bool) -> Result<()> {
    if !json_output {
        let mut out = mesh_llm_events::console_out();
        writeln!(out, "🔐 {title}")?;
        writeln!(out)?;
    }
    let mut out = mesh_llm_events::machine_out();
    writeln!(out, "{}", serde_json::to_string_pretty(body)?)?;
    Ok(())
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

fn display_runtime_state(value: &str) -> &'static str {
    match value {
        "ready" => "Ready",
        "starting" => "Starting",
        "stopped" => "Stopped",
        _ => "Unknown",
    }
}

fn display_backend_label(value: &str) -> &'static str {
    match value {
        "llama" => "Llama",
        "skippy" => "Skippy",
        _ => "Unknown",
    }
}

async fn fetch_runtime_payload(
    client: &reqwest::Client,
    port: u16,
    path: &str,
) -> Result<serde_json::Value> {
    let url = format!("http://127.0.0.1:{port}{path}");
    client
        .get(&url)
        .send()
        .await
        .with_context(|| {
            format!("Can't connect to mesh-llm console on port {port}. Is it running?")
        })?
        .error_for_status()?
        .json::<serde_json::Value>()
        .await
        .map_err(Into::into)
}

fn find_pid(processes: &[serde_json::Value], model: &serde_json::Value) -> Option<u64> {
    let name = model["name"].as_str()?;
    let instance_id = model["instance_id"].as_str();
    let port = model["port"].as_u64();
    processes
        .iter()
        .find(|process| {
            if let Some(instance_id) = instance_id {
                return process["instance_id"].as_str() == Some(instance_id);
            }
            process["name"].as_str() == Some(name)
                && port
                    .map(|port| process["port"].as_u64() == Some(port))
                    .unwrap_or(true)
        })
        .and_then(|process| process["pid"].as_u64())
}

#[cfg(test)]
mod tests {
    use super::{
        build_apply_config_request, build_control_endpoint_request, build_guardrail_mode_request,
        build_lifecycle_request, control_bootstrap_lines, control_scan_refresh_lines,
        display_backend_label, display_runtime_result, native_runtime_command_selection,
        native_runtime_config_selector, owner_control_http, runtime_success_lines, yes_no,
    };
    use mesh_llm_cli::{BinaryFlavor, MeshGuardrailCliMode};
    use mesh_llm_host_runtime::command_support::plugin::{GpuAssignment, GpuConfig, MeshConfig};
    use serde_json::json;

    #[test]
    fn native_runtime_selector_preserves_selection_without_pinned_version_and_cli_flavor() {
        let temp = tempfile::tempdir().expect("temporary config directory");
        let config_path = temp.path().join("config.toml");
        std::fs::write(
            &config_path,
            "[runtime.native_runtime]\nselection = \"rocm\"\n",
        )
        .expect("write selection-only runtime config");

        let selector = native_runtime_config_selector(Some(&config_path))
            .expect("load runtime config selector")
            .expect("selection-only config should produce a selector");
        assert_eq!(selector.mesh_version, None);
        assert_eq!(selector.selection.as_deref(), Some("rocm"));

        let configured =
            native_runtime_command_selection(Some(&selector), Some(BinaryFlavor::Vulkan));
        assert_eq!(configured.mesh_version, None);
        assert_eq!(configured.selection, Some("vulkan"));
    }

    #[test]
    fn runtime_success_lines_print_loaded_instance_id() {
        let body = json!({
            "loaded": "Qwen3-8B",
            "instance_id": "runtime-2",
        });

        assert_eq!(
            runtime_success_lines("fallback", "Loaded", Some(&body)),
            vec![
                "✅ Loaded runtime model".to_string(),
                String::new(),
                "Model: Qwen3-8B".to_string(),
                "Instance: runtime-2".to_string(),
                "Scope: Local node".to_string(),
            ]
        );
    }

    #[test]
    fn runtime_success_lines_print_unloaded_instance_id() {
        let body = json!({
            "dropped": "Qwen3-8B",
            "instance_id": "runtime-2",
        });

        assert_eq!(
            runtime_success_lines("fallback", "Unloaded", Some(&body)),
            vec![
                "✅ Unloaded runtime model".to_string(),
                String::new(),
                "Model: Qwen3-8B".to_string(),
                "Instance: runtime-2".to_string(),
                "Scope: Local node".to_string(),
            ]
        );
    }

    #[test]
    fn runtime_success_lines_omit_missing_instance_id() {
        assert_eq!(
            runtime_success_lines("Qwen3-8B", "Loaded", None),
            vec![
                "✅ Loaded runtime model".to_string(),
                String::new(),
                "Model: Qwen3-8B".to_string(),
                "Scope: Local node".to_string(),
            ]
        );
    }

    #[test]
    fn control_plane_bootstrap_yes_no_labels_are_stable() {
        assert_eq!(yes_no(true), "yes");
        assert_eq!(yes_no(false), "no");
    }

    #[test]
    fn status_backend_labels_include_skippy() {
        assert_eq!(display_backend_label("skippy"), "Skippy");
        assert_eq!(display_backend_label("llama"), "Llama");
    }

    #[test]
    fn control_plane_bootstrap_lines_explain_disabled_owner_control() {
        let payload = json!({
            "enabled": false,
            "local_only": true,
            "requires_explicit_remote_endpoint": true,
            "disabled_reason": "missing_owner_identity",
            "message": "Configuration saving requires a local owner identity.",
            "suggested_commands": [
                "mesh-llm auth status",
                "mesh-llm auth init --no-passphrase",
                "mesh-llm serve --owner-required"
            ]
        });

        assert_eq!(
            control_bootstrap_lines(&payload),
            vec![
                "🔐 Owner-control bootstrap".to_string(),
                String::new(),
                "Scope: Local node only".to_string(),
                "Remote control requires explicit endpoint: yes".to_string(),
                "Endpoint: disabled".to_string(),
                "Disabled reason: missing owner identity".to_string(),
                "Message: Configuration saving requires a local owner identity.".to_string(),
                "Suggested commands:".to_string(),
                "  mesh-llm auth status".to_string(),
                "  mesh-llm auth init --no-passphrase".to_string(),
                "  mesh-llm serve --owner-required".to_string(),
            ]
        );
    }

    #[test]
    fn control_plane_api_cli_builds_explicit_endpoint_request_body() {
        assert_eq!(
            build_control_endpoint_request("endpoint-token"),
            json!({ "endpoint": "endpoint-token" })
        );
        assert_eq!(
            build_lifecycle_request(
                "endpoint-token",
                Some("org/model:file.gguf"),
                None,
                Some("low-ctx")
            ),
            json!({
                "endpoint": "endpoint-token",
                "model": "org/model:file.gguf",
                "profile": "low-ctx"
            })
        );
    }

    #[test]
    fn control_scan_refresh_lines_are_sorted_and_deterministic() {
        let payload = json!({
            "target_node_id": "abcd",
            "disposition": "executed",
            "inventory": [
                {"canonical_model_ref": "z/model", "total_size_bytes": 100},
                {"canonical_model_ref": "a/model", "total_size_bytes": 42}
            ]
        });

        assert_eq!(
            control_scan_refresh_lines(&payload),
            vec![
                "🔐 Owner-control scan refresh".to_string(),
                String::new(),
                "Disposition: executed".to_string(),
                "Target: abcd".to_string(),
                "Models: 2".to_string(),
                "Total bytes: 142".to_string(),
                "Model refs:".to_string(),
                "  a/model".to_string(),
                "  z/model".to_string(),
            ]
        );
    }

    #[test]
    fn control_plane_api_cli_builds_apply_request_body() {
        let config = MeshConfig {
            source_directory: None,
            version: Some(1),
            gpu: GpuConfig {
                assignment: GpuAssignment::Auto,
                parallel: None,
                host_ram_offload: None,
            },
            mesh_requirements: Default::default(),
            models: Vec::new(),
            plugins: Vec::new(),
            owner_control: Default::default(),
            private: Default::default(),
            request_tiers: Default::default(),
            telemetry: Default::default(),
            analytics: Default::default(),
            network: Default::default(),
            updates: Default::default(),
            logging: Default::default(),
            defaults: None,
            runtime: Default::default(),
            receipts: Default::default(),
            downloads: Default::default(),
            extra: Default::default(),
        };

        assert_eq!(
            build_apply_config_request("endpoint-token", 7, &config),
            json!({
                "endpoint": "endpoint-token",
                "expected_revision": 7,
                "config": config,
            })
        );
    }

    #[test]
    fn runtime_guardrails_cli_builds_mode_request_body() {
        assert_eq!(
            build_guardrail_mode_request(MeshGuardrailCliMode::Enforce),
            json!({ "mode": "enforce" })
        );
    }

    #[tokio::test]
    async fn control_calls_present_owner_control_credential() {
        use axum::{Router, routing::post};
        use std::sync::{Arc, Mutex as StdMutex};
        use tokio::net::TcpListener as TokioTcpListener;

        let seen = Arc::new(StdMutex::new(Vec::<String>::new()));
        let seen_app = seen.clone();
        let app = Router::new().route(
            "/api/runtime/control/scan-refresh",
            post(move |headers: axum::http::HeaderMap| async move {
                seen_app.lock().expect("auth lock").push(
                    headers
                        .get("authorization")
                        .and_then(|value| value.to_str().ok())
                        .unwrap_or_default()
                        .to_string(),
                );
                axum::Json(json!({ "ok": true }))
            }),
        );
        let listener = TokioTcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

        let body = owner_control_http::post_with_token(
            port,
            "/api/runtime/control/scan-refresh",
            &json!({}),
            "ax-secret",
        )
        .await
        .expect("control call with supplied credential");
        assert_eq!(body.get("ok"), Some(&json!(true)));
        let auth = seen.lock().expect("auth lock").clone();
        assert_eq!(auth, vec!["Bearer ax-secret".to_string()]);
        server.abort();
    }

    #[tokio::test]
    async fn local_fleet_status_sends_owner_control_credential() {
        use axum::{Router, routing::get};
        use std::sync::{Arc, Mutex as StdMutex};
        use tokio::net::TcpListener as TokioTcpListener;

        let seen = Arc::new(StdMutex::new(Vec::<String>::new()));
        let seen_app = seen.clone();
        let app = Router::new().route(
            "/api/runtime/node-status",
            get(move |headers: axum::http::HeaderMap| async move {
                seen_app.lock().expect("auth lock").push(
                    headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or_default()
                        .to_string(),
                );
                axum::Json(serde_json::json!({
                    "node_id": "aabbcc",
                    "version": "0.0.0",
                    "runtime": {"role": "Worker", "serving_models": []},
                }))
            }),
        );
        let listener = TokioTcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let server =
            tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

        mesh_llm_commands::owner_control::tests::TEST_TOKEN
            .scope("fleet-secret".to_string(), async move {
                super::run_fleet_status(None, port, false)
                    .await
                    .expect("fleet status local");
            })
            .await;

        let auth = seen.lock().expect("auth lock").clone();
        assert_eq!(auth, vec!["Bearer fleet-secret".to_string()]);
        server.abort();
    }

    #[tokio::test]
    async fn failed_runtime_result_reports_a_nonzero_exit() {
        use axum::{Router, routing::post};

        let app = Router::new().route(
            "/api/runtime/load",
            post(|| async {
                (
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    axum::Json(serde_json::json!({ "error": "no such model" })),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/api/runtime/load"))
            .send()
            .await
            .expect("load request");
        let error = display_runtime_result(response, "bogus-model", "Loaded")
            .await
            .expect_err("a failed load must not report success");
        // The banner was already printed; the error carries only the exit code.
        assert_eq!(
            error
                .downcast_ref::<mesh_llm_events::ReportedExit>()
                .map(|exit| exit.0),
            Some(1)
        );
    }

    #[test]
    fn status_json_payload_wraps_the_node_payloads_verbatim() {
        let runtime = json!({ "models": [{ "name": "m", "status": "running" }] });
        let processes = json!({ "processes": [{ "pid": 7 }] });
        let payload = super::status_json_payload(&runtime, &processes);
        assert_eq!(payload["runtime"], runtime);
        assert_eq!(payload["processes"], processes);
    }

    #[test]
    fn status_prints_plugin_snapshots_with_and_without_local_models() {
        let serde_json::Value::Object(plugins) = serde_json::json!({
            "wallet": {"state": "ready", "data": {"balance_msat": 7}}
        }) else {
            unreachable!("object literal")
        };
        let model = serde_json::json!({"name": "m", "instance_id": "i", "pid": 1});

        for models in [vec![], vec![model]] {
            let mut out = Vec::new();
            super::write_status(&mut out, &models, &[], &plugins).expect("write status");
            let out = String::from_utf8(out).expect("utf-8");

            assert!(
                out.ends_with("\n🔌 Plugins\n\nwallet (ready)\n  balance_msat: 7\n"),
                "{out}"
            );
        }
    }
}
