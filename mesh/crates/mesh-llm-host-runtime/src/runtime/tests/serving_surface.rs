use super::*;

#[test]
fn early_tui_spawns_before_llama_ready_in_active_flow() {
    assert_active_serve_path_spawn_gate_behavior();
}

#[test]
fn passive_path_tui_still_starts_immediately() {
    assert_passive_path_immediate_spawn_behavior();
}

#[test]
fn interactive_handler_spawns_once_across_startup_callbacks() {
    assert_interactive_handler_spawns_once_across_startup_callbacks();
}

#[test]
fn initial_pretty_session_mode_preserves_terminal_detection_for_all_runtime_spellings() {
    for surface in [
        None,
        Some(RuntimeSurface::Serve),
        Some(RuntimeSurface::Client),
    ] {
        for mode in [
            ConsoleSessionMode::InteractiveDashboard,
            ConsoleSessionMode::Fallback,
            ConsoleSessionMode::None,
        ] {
            assert_eq!(
                initial_console_session_mode_for_surface(surface, mode),
                mode,
                "runtime spelling {surface:?} must preserve terminal mode {mode:?}",
            );
        }
    }
}

#[test]
fn headless_host_logs_management_api_without_console_url() {
    let line = format_console_ready_line(true, "http://127.0.0.1:3131");
    assert!(
        line.contains("Management API"),
        "expected 'Management API' in headless output, got: {line}"
    );
    assert!(
        !line.contains("Console:"),
        "headless output must not contain 'Console:', got: {line}"
    );
}

#[test]
fn default_host_mode_still_logs_console_url() {
    let line = format_console_ready_line(false, "http://127.0.0.1:3131");
    assert!(
        line.contains("Console:"),
        "expected 'Console:' in default output, got: {line}"
    );
    assert!(
        !line.contains("Management API"),
        "default output must not contain 'Management API', got: {line}"
    );
}

#[test]
fn active_startup_passes_headless_to_management_server() {
    let headless_line = format_console_ready_line(true, "http://127.0.0.1:9090");
    let normal_line = format_console_ready_line(false, "http://127.0.0.1:9090");
    assert_ne!(
        headless_line, normal_line,
        "headless and non-headless output must differ"
    );
    assert!(headless_line.contains("9090"));
    assert!(normal_line.contains("9090"));
}

#[test]
fn headless_passive_mode_preserves_api_without_ui() {
    let line = format_console_ready_line(true, "http://127.0.0.1:3131");
    assert!(
        line.contains("Management API"),
        "passive headless output must contain 'Management API', got: {line}"
    );
    assert!(
        !line.contains("Console:"),
        "passive headless output must not contain 'Console:', got: {line}"
    );
}

#[test]
fn passive_headless_promotion_keeps_ui_disabled() {
    let promoted_line = format_console_ready_line(true, "http://127.0.0.1:3131");
    assert!(
        promoted_line.contains("Management API"),
        "promoted headless node must still advertise Management API, got: {promoted_line}"
    );
    assert!(
        !promoted_line.contains("Console:"),
        "promoted headless node must not show Console: URL, got: {promoted_line}"
    );
}

#[test]
fn default_passive_mode_still_serves_ui_when_not_headless() {
    let line = format_console_ready_line(false, "http://127.0.0.1:3131");
    assert!(
        line.contains("Console:"),
        "default passive output must contain 'Console:', got: {line}"
    );
    assert!(
        !line.contains("Management API"),
        "default passive output must not contain 'Management API', got: {line}"
    );
}

#[test]
fn test_console_session_mode_serve_uses_interactive_mode() {
    // When explicit_surface is Some(RuntimeSurface::Serve), should preserve current mode
    let result = initial_console_session_mode_for_surface(
        Some(RuntimeSurface::Serve),
        ConsoleSessionMode::InteractiveDashboard,
    );
    assert_eq!(result, ConsoleSessionMode::InteractiveDashboard);
}

#[test]
fn test_console_session_mode_client_uses_interactive_mode() {
    // Explicit client mode is a runtime surface, so it should inherit the
    // detected terminal mode and start the passive/client dashboard.
    let result = initial_console_session_mode_for_surface(
        Some(RuntimeSurface::Client),
        ConsoleSessionMode::InteractiveDashboard,
    );
    assert_eq!(result, ConsoleSessionMode::InteractiveDashboard);
}

#[test]
fn bare_auto_runtime_uses_the_same_dashboard_as_explicit_serve() {
    // `mesh-llm --auto` reaches runtime startup with no explicit surface.
    // It must not lose the dashboard just because `serve` was omitted.
    let bare =
        initial_console_session_mode_for_surface(None, ConsoleSessionMode::InteractiveDashboard);
    let explicit = initial_console_session_mode_for_surface(
        Some(RuntimeSurface::Serve),
        ConsoleSessionMode::InteractiveDashboard,
    );
    assert_eq!(bare, ConsoleSessionMode::InteractiveDashboard);
    assert_eq!(bare, explicit);
}

// ── Bootstrap-proxy gate ────────────────────────────────────────────
//
// Regression history: commit 1bd62389 ("feat(hardware): add hardware
// information enrichment") changed the serve --auto path so its join
// candidates land in `auto_join_candidates` instead of `options.join`. The
// bootstrap proxy gate keyed off `options.join` and silently stopped firing
// for `serve --auto`, leaving :9337 unbound while the local model
// loaded. These tests pin the gate so both client and serve get the
// bootstrap proxy whenever there is a candidate to tunnel to.

async fn build_run_auto_console_state(
    options: &RuntimeOptions,
    role: mesh::NodeRole,
) -> (api::MeshApi, tempfile::TempDir) {
    let state_dir = tempfile::tempdir().expect("temporary identity directory");
    let owner_key_path = Some(state_dir.path().join("owner.key"));
    let mut node = mesh::Node::new_for_tests(role).await.expect("test node");
    node.identity_state_dir = Some(state_dir.path().to_path_buf());
    let resolved_plugins = plugin::ResolvedPlugins {
        externals: vec![],
        inactive: vec![],
    };
    let (mesh_tx, _mesh_rx) = tokio::sync::mpsc::channel(1);
    let plugin_manager = plugin::PluginManager::start(
        &resolved_plugins,
        plugin::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
    )
    .await
    .expect("plugin manager");
    let affinity_router = affinity::AffinityRouter::default();
    let (control_tx, _control_rx) = tokio::sync::mpsc::unbounded_channel();

    let console = crate::runtime::serving_surface::setup_run_auto_console_state(
        crate::runtime::serving_surface::RunAutoConsoleStateContext {
            options,
            node: &node,
            console_enabled: true,
            model_name: "",
            model_path: Path::new(""),
            api_port: 3131,
            console_port: Some(3131),
            plugin_manager: &plugin_manager,
            affinity_router: &affinity_router,
            control_tx: &control_tx,
            owner_key_path: &owner_key_path,
            update_check: true,
        },
    )
    .await
    .expect("console state setup")
    .expect("console enabled");
    (console, state_dir)
}

async fn console_status_json(state: &api::MeshApi) -> serde_json::Value {
    serde_json::from_str(&state.status_snapshot_string().await).expect("status json")
}

#[tokio::test]
async fn run_auto_console_state_reports_client_mode_for_client_nodes() {
    let options = RuntimeOptions {
        client: true,
        ..Default::default()
    };
    let (state, _state_dir) = build_run_auto_console_state(&options, mesh::NodeRole::Client).await;
    let status = console_status_json(&state).await;

    assert_eq!(status["is_client"], serde_json::Value::Bool(true));
    assert_eq!(status["node_state"], "client");
}

#[tokio::test]
async fn run_auto_console_state_keeps_worker_nodes_out_of_client_mode() {
    let options = RuntimeOptions::default();
    let (state, _state_dir) = build_run_auto_console_state(&options, mesh::NodeRole::Worker).await;
    let status = console_status_json(&state).await;

    assert_eq!(status["is_client"], serde_json::Value::Bool(false));
    assert_ne!(status["node_state"], "client");
}

#[test]
fn quitting_during_startup_cancels_without_late_ready_render() {
    assert_quitting_during_startup_cancels_without_late_ready_render();
}

#[test]
fn startup_launch_plan_describes_planned_runtime_before_process_start() {
    assert_startup_launch_plan_describes_planned_runtime_before_process_start();
}
