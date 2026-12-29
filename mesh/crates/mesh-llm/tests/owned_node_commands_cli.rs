use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const SCAN_RESPONSE: &str = r#"{
  "target_node_id": "abcd",
  "disposition": "executed",
  "inventory": [
    {"canonical_model_ref": "z/model", "total_size_bytes": 100},
    {"canonical_model_ref": "a/model", "total_size_bytes": 42}
  ]
}"#;

#[test]
fn scan_refresh_is_visible_while_compatibility_spelling_stays_hidden() {
    let help = run_mesh_llm(["runtime", "--help"]);
    assert!(help.status.success());
    let stdout = stdout(&help);
    assert!(stdout.contains("scan-refresh"), "runtime help: {stdout}");
    assert!(
        !stdout.contains("refresh-inventory"),
        "hidden compatibility spelling leaked into help: {stdout}"
    );

    let compatibility_help = run_mesh_llm(["runtime", "refresh-inventory", "--help"]);
    assert!(
        compatibility_help.status.success(),
        "compatibility spelling should still parse: {}",
        stderr(&compatibility_help)
    );
}

#[test]
fn scan_refresh_requires_exactly_one_explicit_endpoint() {
    let missing = run_mesh_llm(["runtime", "scan-refresh"]);
    assert!(!missing.status.success());
    assert!(stderr(&missing).contains("--endpoint"));

    let repeated = run_mesh_llm([
        "runtime",
        "scan-refresh",
        "--endpoint",
        "first",
        "--endpoint",
        "second",
    ]);
    assert!(!repeated.status.success());
}

#[test]
fn scan_refresh_human_output_is_deterministic() {
    let (port, server) = serve_once(SCAN_RESPONSE);
    let output = run_mesh_llm([
        "runtime",
        "scan-refresh",
        "--endpoint",
        "endpoint-token",
        "--port",
        &port.to_string(),
    ]);
    assert!(
        output.status.success(),
        "command failed: {}",
        stderr(&output)
    );
    let request = server.join().expect("test server should not panic");
    assert_scan_request(&request, "/api/runtime/control/scan-refresh");
    assert_eq!(
        stdout(&output),
        concat!(
            "🔐 Owner-control scan refresh\n",
            "\n",
            "Disposition: executed\n",
            "Target: abcd\n",
            "Models: 2\n",
            "Total bytes: 142\n",
            "Model refs:\n",
            "  a/model\n",
            "  z/model\n",
        )
    );
}

#[test]
fn scan_refresh_json_output_preserves_the_api_object() {
    let (port, server) = serve_once(SCAN_RESPONSE);
    let output = run_mesh_llm([
        "runtime",
        "scan-refresh",
        "--endpoint",
        "endpoint-token",
        "--port",
        &port.to_string(),
        "--json",
    ]);
    assert!(
        output.status.success(),
        "command failed: {}",
        stderr(&output)
    );
    let request = server.join().expect("test server should not panic");
    assert_scan_request(&request, "/api/runtime/control/scan-refresh");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&stdout(&output)).unwrap(),
        serde_json::from_str::<serde_json::Value>(SCAN_RESPONSE).unwrap()
    );
}

// The command only talks plain HTTP to the console, so it must not need a CA
// bundle.
#[test]
fn scan_refresh_runs_without_a_ca_bundle() {
    let (port, server) = serve_once(SCAN_RESPONSE);
    let (_directory, mut command) = mesh_llm_command([
        "runtime",
        "scan-refresh",
        "--endpoint",
        "endpoint-token",
        "--port",
        &port.to_string(),
        "--json",
    ]);
    let output = output_without_ca_bundle(&mut command);
    assert!(
        output.status.success(),
        "command failed: {}",
        stderr(&output)
    );
    let request = server.join().expect("test server should not panic");
    assert_scan_request(&request, "/api/runtime/control/scan-refresh");
}

// The doctor's console client lives in mesh-llm-commands, apart from the
// runtime commands', so it gets its own no-CA case.
#[test]
fn doctor_network_runs_without_a_ca_bundle() {
    let (port, server) =
        serve_once(r#"{"node_id": "abcd", "advertisement": {"verdict": "verified"}}"#);
    let (_directory, mut command) =
        mesh_llm_command(["doctor", "network", "--port", &port.to_string(), "--json"]);
    let output = output_without_ca_bundle(&mut command);
    assert!(
        output.status.success(),
        "command failed: {}",
        stderr(&output)
    );
    let request = server.join().expect("test server should not panic");
    assert!(
        request.starts_with("GET /api/diagnostics/network "),
        "unexpected request: {request}"
    );
}

// kv-cache and `plugin call` build their own loopback clients in
// mesh-llm-commands, so each gets a no-CA case too.
#[test]
fn kv_cache_status_runs_without_a_ca_bundle() {
    let (port, server) = serve_once(r#"{"activity": {}}"#);
    let (_directory, mut command) =
        mesh_llm_command(["kv-cache", "status", "--port", &port.to_string(), "--json"]);
    let output = output_without_ca_bundle(&mut command);
    assert!(
        output.status.success(),
        "command failed: {}",
        stderr(&output)
    );
    let request = server.join().expect("test server should not panic");
    assert!(
        request.starts_with("GET /api/runtime/kv-cache"),
        "unexpected request: {request}"
    );
}

#[test]
fn plugin_call_runs_without_a_ca_bundle() {
    let (port, server) = serve_once(r#"{"ok": true}"#);
    let (_directory, mut command) = mesh_llm_command([
        "plugin",
        "call",
        "demo",
        "echo",
        "--port",
        &port.to_string(),
    ]);
    let output = output_without_ca_bundle(&mut command);
    assert!(
        output.status.success(),
        "command failed: {}",
        stderr(&output)
    );
    let request = server.join().expect("test server should not panic");
    assert!(
        request.starts_with("POST /api/plugins/demo/tools/echo "),
        "unexpected request: {request}"
    );
}

// The agent launchers and config writers default to the local node's API, so
// on that target they must not need a CA bundle either.
#[test]
fn hermes_and_openclaw_config_run_without_a_ca_bundle() {
    for agent in ["hermes", "openclaw"] {
        let (port, requests) = serve_models();
        let home = tempfile::tempdir().unwrap();
        let config = home.path().join("config");
        let (_directory, mut command) = mesh_llm_command([
            agent,
            "--write",
            "--host",
            &format!("127.0.0.1:{port}"),
            "--config-path",
            config.to_str().unwrap(),
        ]);
        let output = output_without_ca_bundle(&mut command);
        assert!(
            output.status.success(),
            "{agent} failed: {}",
            stderr(&output)
        );
        assert!(config.exists(), "{agent} wrote no config");
        assert_requested_models(&requests);
    }
}

// HOME redirects the config these write; on Windows the home directory
// doesn't follow it.
#[cfg(unix)]
#[test]
fn pi_and_opencode_write_run_without_a_ca_bundle() {
    for agent in ["pi", "opencode"] {
        let (port, requests) = serve_models();
        let home = tempfile::tempdir().unwrap();
        let (_directory, mut command) =
            mesh_llm_command([agent, "--write", "--host", &format!("127.0.0.1:{port}")]);
        command
            .env("HOME", home.path())
            .env("XDG_CONFIG_HOME", home.path().join(".config"))
            .env_remove("OPENCODE_CONFIG_DIR");
        let output = output_without_ca_bundle(&mut command);
        assert!(
            output.status.success(),
            "{agent} failed: {}",
            stderr(&output)
        );
        assert_requested_models(&requests);
        let config = match agent {
            "pi" => home.path().join(".pi/agent/models.json"),
            _ => home.path().join(".config/opencode/opencode.json"),
        };
        assert!(config.exists(), "{agent} wrote no config in HOME");
    }
}

/// Serves a one-model list on `/v1/models` and 404 elsewhere, for as many
/// requests as the command makes, and records each request line.
fn serve_models() -> (u16, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    const MODELS: &str = r#"{"object": "list", "data": [{"id": "test-model"}]}"#;
    let listener = TcpListener::bind("127.0.0.1:0").expect("test server should bind");
    let port = listener.local_addr().unwrap().port();
    let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = requests.clone();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            // A bad connection must not stop the server: without answers, pi
            // and opencode would start a real node.
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let Some(line) = read_request_line(&mut stream) else {
                continue;
            };
            let (status, body) = if line.starts_with("GET /v1/models ") {
                ("200 OK", MODELS)
            } else {
                ("404 Not Found", "{}")
            };
            seen.lock().unwrap().push(line);
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, requests)
}

/// Reads a bodiless request's head without panicking and returns its first line.
fn read_request_line(stream: &mut impl Read) -> Option<String> {
    let mut request = Vec::new();
    while !request.windows(4).any(|part| part == b"\r\n\r\n") {
        let mut chunk = [0_u8; 4096];
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return None,
            Ok(read) => request.extend_from_slice(&chunk[..read]),
        }
    }
    let request = String::from_utf8_lossy(&request);
    Some(request.lines().next().unwrap_or_default().to_owned())
}

fn assert_requested_models(requests: &std::sync::Mutex<Vec<String>>) {
    let requests = requests.lock().unwrap();
    assert!(
        requests
            .iter()
            .any(|line| line.starts_with("GET /v1/models ")),
        "the node's model list was never requested: {requests:?}"
    );
}

/// Runs `command` with `SSL_CERT_FILE` and `SSL_CERT_DIR` pointing the system root
/// loading at an empty file and directory, as on a Linux host without a CA bundle.
fn output_without_ca_bundle(command: &mut Command) -> Output {
    let temp = tempfile::tempdir().unwrap();
    let empty_file = temp.path().join("empty.pem");
    std::fs::write(&empty_file, "").unwrap();
    let empty_dir = temp.path().join("certs");
    std::fs::create_dir(&empty_dir).unwrap();
    command
        .env("SSL_CERT_FILE", &empty_file)
        .env("SSL_CERT_DIR", &empty_dir)
        .output()
        .expect("mesh-llm command should run")
}

fn mesh_llm_command<const N: usize>(args: [&str; N]) -> (tempfile::TempDir, Command) {
    let directory = tempfile::tempdir().expect("token directory");
    let token_path = directory.path().join("owner-control-token-v2");
    mesh_llm_config::create_private_file_if_absent(&token_path, b"test-token\n")
        .expect("write private test credential");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-llm"));
    command
        .args(args)
        .env("MESH_LLM_OWNER_CONTROL_TOKEN_FILE", token_path);
    (directory, command)
}

fn run_mesh_llm<const N: usize>(args: [&str; N]) -> Output {
    let (_directory, mut command) = mesh_llm_command(args);
    command.output().expect("mesh-llm command should run")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout should be utf-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr should be utf-8")
}

fn serve_once(response_body: &'static str) -> (u16, JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("test server should bind");
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("request should connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let request = read_http_request(&mut stream);
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            response_body.len(),
            response_body
        );
        stream.write_all(response.as_bytes()).unwrap();
        String::from_utf8(request).expect("request should be utf-8")
    });
    (port, server)
}

fn read_http_request(stream: &mut impl Read) -> Vec<u8> {
    let mut request = Vec::new();
    loop {
        let mut chunk = [0_u8; 4096];
        let read = stream.read(&mut chunk).expect("request should be readable");
        assert!(read > 0, "connection closed before request completed");
        request.extend_from_slice(&chunk[..read]);
        if request_is_complete(&request) {
            return request;
        }
    }
}

fn request_is_complete(request: &[u8]) -> bool {
    let Some(header_end) = request.windows(4).position(|part| part == b"\r\n\r\n") else {
        return false;
    };
    let body_start = header_end + 4;
    let headers = String::from_utf8_lossy(&request[..header_end]);
    let content_length = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    request.len() >= body_start + content_length
}

fn assert_scan_request(request: &str, path: &str) {
    assert!(request.starts_with(&format!("POST {path} HTTP/1.1\r\n")));
    assert!(request.contains(r#"{"endpoint":"endpoint-token"}"#));
    assert!(
        request
            .to_ascii_lowercase()
            .contains("authorization: bearer test-token"),
        "management request must present the fetched owner-control credential"
    );
}
