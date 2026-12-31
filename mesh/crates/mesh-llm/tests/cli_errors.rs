use std::process::Command;

use tempfile::TempDir;

#[test]
fn early_command_errors_are_visible_on_stderr() {
    let output = Command::new(env!("CARGO_BIN_EXE_mesh-llm"))
        .args(["auth", "revoke-node"])
        .output()
        .expect("mesh-llm command should run");

    assert!(!output.status.success(), "command must exit non-zero");
    assert!(
        output.stdout.is_empty(),
        "fatal error output should not be routed to stdout"
    );
    let stderr = String::from_utf8(output.stderr).expect("stderr should be utf-8");
    assert!(
        stderr.contains("Pass --cert-id, --node-id, or both."),
        "stderr should include the fatal error, got: {stderr:?}"
    );
}

#[test]
fn gpus_json_without_native_runtime_keeps_json_stdout_and_warns_on_stderr() {
    // A private binary copy and empty HOME (plus XDG roots) have no native
    // runtime: `gpus` must keep working from the OS survey, `--json` stdout
    // must stay machine-readable, and the fallback notice belongs on stderr.
    let temp = TempDir::new().expect("tempdir should be created");
    let home = temp.path().join("home");
    std::fs::create_dir_all(&home).expect("isolated home should be created");
    let built = std::path::Path::new(env!("CARGO_BIN_EXE_mesh-llm"));
    let isolated_bin = temp.path().join(
        built
            .file_name()
            .expect("built binary should have a filename"),
    );
    std::fs::copy(built, &isolated_bin).expect("binary should copy into isolated directory");
    let output = Command::new(isolated_bin)
        .args(["gpus", "--json"])
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", home.join("xdg-config"))
        .env("XDG_CACHE_HOME", home.join("xdg-cache"))
        .env("XDG_DATA_HOME", home.join("xdg-data"))
        .env("MESH_LLM_NO_RUNTIME_DOWNLOAD", "1")
        .env_remove("MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR")
        .env(
            "MESH_LLM_NATIVE_RUNTIME_CACHE_DIR",
            home.join("runtime-cache"),
        )
        .env_remove("MESH_LLM_NATIVE_RUNTIME_MANIFEST_URL")
        .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
        .env_remove("SKIPPY_NATIVE_RUNTIME_CACHE_DIR")
        .env_remove("SKIPPY_NATIVE_RUNTIME_MANIFEST_URL")
        .output()
        .expect("mesh-llm command should run");

    assert!(
        output.status.success(),
        "gpus must exit 0 without a native runtime, got: {:?}",
        output.status
    );
    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    serde_json::from_str::<serde_json::Value>(&stdout)
        .expect("gpus --json stdout should parse as JSON");
    if cfg!(feature = "dynamic-native-runtime") {
        // Without the feature the loader is a no-op that never fails, so no
        // notice is printed; the notice is specific to the dynamic build.
        let stderr = String::from_utf8(output.stderr).expect("stderr should be utf-8");
        assert!(
            stderr.contains("Native runtime not loaded"),
            "stderr should carry the OS-survey fallback notice, got: {stderr:?}"
        );
    }
}

#[test]
fn hidden_gpu_benchmark_backend_errors_are_visible_on_stderr() {
    let output = Command::new(env!("CARGO_BIN_EXE_mesh-llm"))
        .args(["gpus", "run-benchmark", "--backend", "cuda"])
        .output()
        .expect("mesh-llm command should run");

    assert!(!output.status.success(), "command must exit non-zero");
    assert!(
        output.stdout.is_empty(),
        "fatal benchmark errors should not be routed to stdout"
    );
    let stderr = String::from_utf8(output.stderr).expect("stderr should be utf-8");
    assert!(
        stderr.contains("CUDA benchmark backend was not compiled")
            || stderr.contains("benchmark backend")
            || stderr.contains("cuda native runtime with a benchmark tool"),
        "stderr should include the benchmark backend or native-runtime error, got: {stderr:?}"
    );
}

#[test]
fn benchmark_tune_missing_target_names_model_and_reason() {
    let temp = TempDir::new().expect("tempdir should be created");
    let config_path = temp.path().join("config.toml");
    let missing_target = "definitely-missing-benchmark-tune-target";
    let output = Command::new(env!("CARGO_BIN_EXE_mesh-llm"))
        .args([
            "--config",
            config_path.to_str().expect("config path should be utf-8"),
            "benchmark",
            "tune",
            "--model",
            missing_target,
        ])
        .output()
        .expect("mesh-llm command should run");

    assert!(!output.status.success(), "command must exit non-zero");
    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    assert!(
        stdout.contains(missing_target),
        "stdout should include the failed target report, got: {stdout:?}"
    );
    assert!(
        stdout.contains("installed cache ref"),
        "stdout should include the failure reason in the report, got: {stdout:?}"
    );
    let stderr = String::from_utf8(output.stderr).expect("stderr should be utf-8");
    assert!(
        stderr.contains(missing_target),
        "stderr should include the missing model target, got: {stderr:?}"
    );
    assert!(
        stderr.contains("target is not an existing local path or installed cache ref"),
        "stderr should include the failure reason, got: {stderr:?}"
    );
}

#[test]
fn benchmark_tune_remote_only_target_reports_local_only_rejection() {
    let remote_target = "hf://meshllm/example@rev/Q4_K_M/model.gguf";
    let output = Command::new(env!("CARGO_BIN_EXE_mesh-llm"))
        .args(["benchmark", "tune", "--model", remote_target])
        .output()
        .expect("mesh-llm command should run");

    assert!(!output.status.success(), "command must exit non-zero");
    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    assert!(
        stdout.contains(remote_target),
        "stdout should include the rejected remote target report, got: {stdout:?}"
    );
    assert!(
        stdout.contains("local-only") && stdout.contains("download"),
        "stdout should explain the no-download local-only contract, got: {stdout:?}"
    );
    let stderr = String::from_utf8(output.stderr).expect("stderr should be utf-8");
    assert!(
        stderr.contains(remote_target),
        "stderr should include the rejected remote target, got: {stderr:?}"
    );
    assert!(
        stderr.contains("local-only") && stderr.contains("download"),
        "stderr should explain the no-download local-only contract, got: {stderr:?}"
    );
}

/// An HTTP request is fully received once the header block is terminated
/// and the Content-Length body it declares has arrived.
fn stub_request_complete(request: &[u8]) -> bool {
    let Some(header_end) = request.windows(4).position(|window| window == b"\r\n\r\n") else {
        return false;
    };
    let headers = std::str::from_utf8(&request[..header_end]).expect("utf-8 request headers");
    let content_length = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    request.len() >= header_end + 4 + content_length
}

#[test]
fn load_rejected_by_the_node_exits_one_with_a_single_banner() {
    // A stub node that rejects the load request: the command must exit
    // nonzero, print its failure banner exactly once, and keep stdout
    // machine-clean — the banner is the diagnostic, the exit code is the
    // fact scripts chain on.
    let temp = TempDir::new().expect("tempdir should be created");
    let token_file = temp.path().join("owner-control-token");
    mesh_llm_config::create_private_file_if_absent(&token_file, b"stub-token")
        .expect("owner-only token file should be created");

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("stub should bind loopback");
    let port = listener.local_addr().expect("stub addr").port();
    std::thread::spawn(move || {
        // Serve a bounded number of requests, then let the listener drop.
        for _ in 0..8 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            // Consume the complete request (headers plus Content-Length
            // body) before responding: answering against unread bytes can
            // reset the connection before the client reads the response.
            let mut request = Vec::new();
            let mut chunk = [0u8; 512];
            while !stub_request_complete(&request) {
                let read = std::io::Read::read(&mut stream, &mut chunk)
                    .expect("stub should read the request");
                if read == 0 {
                    // Client hung up mid-request; nothing to answer.
                    break;
                }
                request.extend_from_slice(&chunk[..read]);
            }
            if !stub_request_complete(&request) {
                continue;
            }
            let body = r#"{"error":"stub: model not found"}"#;
            let response = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
        }
    });

    let output = Command::new(env!("CARGO_BIN_EXE_mesh-llm"))
        .args(["load", "stub-model", "--port", &port.to_string()])
        .env("MESH_LLM_OWNER_CONTROL_TOKEN_FILE", &token_file)
        .output()
        .expect("mesh-llm command should run");

    assert_eq!(
        output.status.code(),
        Some(1),
        "a rejected load must exit 1, got: {:?}",
        output.status
    );
    assert!(
        output.stdout.is_empty(),
        "stdout stays machine-clean, got: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8(output.stderr).expect("stderr should be utf-8");
    assert_eq!(
        stderr.matches("Failed to load runtime model").count(),
        1,
        "the failure banner appears exactly once, got: {stderr:?}"
    );
    assert!(
        stderr.contains("stub: model not found"),
        "the node's reason survives, got: {stderr:?}"
    );
}

/// The runtime has its own version, so one that differs from mesh-llm's is not
/// a pin, and a pin may name mesh-llm's version.
#[test]
fn doctor_shows_a_runtime_version_pin_only_when_config_sets_one() {
    let temp = TempDir::new().expect("tempdir should be created");
    let home = temp.path().join("home");
    std::fs::create_dir_all(&home).expect("isolated home should be created");
    let config = temp.path().join("config.toml");
    let doctor = |args: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-llm"));
        for key in mesh_llm_config::CONFIG_OVERRIDE_ENV_NAMES {
            command.env_remove(key);
        }
        let output = command
            .arg("--config")
            .arg(&config)
            .arg("doctor")
            .args(args)
            .env("HOME", &home)
            .env("MESH_LLM_DATA_DIR", home.join("data"))
            .env("MESH_LLM_NATIVE_RUNTIME_CACHE_DIR", home.join("cache"))
            .env("SKIPPY_NATIVE_RUNTIME_CACHE_DIR", "")
            .env("MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR", "")
            .env("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR", "")
            .output()
            .expect("mesh-llm command should run");
        // Without a runtime installed, doctor prints its report and exits 1.
        String::from_utf8(output.stdout).expect("stdout should be utf-8")
    };

    let pin = format!(
        "[runtime.native_runtime]\nmesh_version = \"{}\"\n",
        env!("CARGO_PKG_VERSION")
    );
    for (toml, pinned) in [("", false), (pin.as_str(), true)] {
        std::fs::write(&config, toml).expect("config should be written");
        let report = doctor(&[]);
        assert!(report.contains("selected runtime version:"), "{report}");
        assert_eq!(report.contains("version pin:"), pinned, "{report}");
        let json: serde_json::Value =
            serde_json::from_str(&doctor(&["--json"])).expect("doctor --json should be JSON");
        assert_eq!(json["runtime_version_pinned"], pinned, "{json}");
    }
}

/// Both runtime bundle variables reach discovery: a directory named by either
/// one must exist.
#[test]
fn mesh_and_skippy_bundle_variables_are_both_read() {
    let temp = tempfile::tempdir().expect("temp dir should be created");
    let home = temp.path().join("home");
    std::fs::create_dir_all(&home).expect("isolated home should be created");
    for (set, unset) in [
        (
            "MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR",
            "SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR",
        ),
        (
            "SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR",
            "MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR",
        ),
    ] {
        let missing = temp.path().join(format!("missing-{set}"));
        let output = Command::new(env!("CARGO_BIN_EXE_mesh-llm"))
            .args(["runtime", "list", "--installed", "--json"])
            .env("HOME", &home)
            .env("MESH_LLM_NATIVE_RUNTIME_CACHE_DIR", home.join("cache"))
            .env("SKIPPY_NATIVE_RUNTIME_CACHE_DIR", "")
            .env(set, &missing)
            .env(unset, "")
            .output()
            .expect("mesh-llm command should run");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{set}: {stderr}");
        assert!(
            stderr.contains("native runtime bundle directory does not exist"),
            "{set} should be read by discovery, got: {stderr}"
        );
    }
}

fn write_fixture_runtime(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join("lib")).unwrap();
    std::fs::write(dir.join("lib/libllama.so"), b"runtime").unwrap();
    let manifest = serde_json::json!({
        "runtime": {
            "id": "fixture-runtime",
            "release_version": "0.0.1",
            "skippy_abi": "0.0.1",
            "platform": { "os": "linux", "arch": "x86_64" },
            "backend": { "kind": "cpu" },
            "libraries": ["lib/libllama.so"],
        }
    });
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
}

/// The bundle search is additive: a valid Mesh directory does not excuse a
/// Skippy directory that does not exist.
#[test]
fn stale_skippy_bundle_directory_fails_beside_a_valid_mesh_one() {
    let temp = tempfile::tempdir().expect("temp dir should be created");
    let home = temp.path().join("home");
    std::fs::create_dir_all(&home).expect("isolated home should be created");
    let bundle = temp.path().join("bundle");
    write_fixture_runtime(&bundle);
    let list = |skippy: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_mesh-llm"))
            .args(["runtime", "list", "--installed", "--json"])
            .env("HOME", &home)
            .env("MESH_LLM_NATIVE_RUNTIME_CACHE_DIR", home.join("cache"))
            .env("SKIPPY_NATIVE_RUNTIME_CACHE_DIR", "")
            .env("MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR", &bundle)
            .env("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR", skippy)
            .output()
            .expect("mesh-llm command should run")
    };

    let valid = list(std::path::Path::new(""));
    assert!(
        valid.status.success(),
        "{}",
        String::from_utf8_lossy(&valid.stderr)
    );

    let stale = list(&temp.path().join("stale"));
    assert!(!stale.status.success());
    assert!(
        String::from_utf8_lossy(&stale.stderr)
            .contains("native runtime bundle directory does not exist")
    );
}

#[test]
fn status_json_prints_the_node_payloads() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("stub should bind loopback");
    let port = listener.local_addr().expect("stub addr").port();
    std::thread::spawn(move || {
        // Serve both endpoints the CLI fetches, keyed by request target so
        // the test proves each payload lands under its own envelope key.
        // Each request is drained through the header terminator before the
        // response is written, so the socket never closes with unread
        // request bytes (which can turn into a TCP reset and flake reqwest).
        for _ in 0..4 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut request = String::new();
            let mut byte = [0u8; 1];
            loop {
                match std::io::Read::read(&mut stream, &mut byte) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        request.push(byte[0] as char);
                        if request.ends_with("\r\n\r\n") {
                            break;
                        }
                    }
                }
            }
            let target = request.split_whitespace().nth(1).unwrap_or("");
            let (status, body) = match target {
                "/api/runtime" => (
                    "200 OK",
                    r#"{"models":[{"name":"stub-model","status":"running"}]}"#.to_string(),
                ),
                "/api/runtime/processes" => (
                    "200 OK",
                    r#"{"processes":[{"name":"stub-model","pid":777,"port":9337}]}"#.to_string(),
                ),
                _ => ("404 Not Found", r#"{"error":"not found"}"#.to_string()),
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
        }
    });

    // An isolated home and a scrubbed MESH_LLM_* environment, so the
    // stderr-clean assertion holds in clean builder environments and never
    // depends on this account's ambient state.
    let temp = TempDir::new().expect("tempdir should be created");
    let home = temp.path().join("home");
    std::fs::create_dir_all(&home).expect("isolated home should be created");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-llm"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("MESH_LLM_") {
            command.env_remove(key);
        }
    }
    command
        .args(["status", "--json", "--port", &port.to_string()])
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env("XDG_CONFIG_HOME", home.join("xdg-config"))
        .env("XDG_CACHE_HOME", home.join("xdg-cache"))
        .env("XDG_DATA_HOME", home.join("xdg-data"))
        .env("MESH_LLM_DATA_DIR", home.join("mesh-data"))
        .env("DO_NOT_TRACK", "1");
    let output = command.output().expect("mesh-llm command should run");

    assert_eq!(
        output.status.code(),
        Some(0),
        "status --json against a live node must succeed, got: {:?}",
        output.status
    );
    assert!(
        output.stderr.is_empty(),
        "JSON mode keeps stderr clean, got: {:?}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    let payload: serde_json::Value =
        serde_json::from_str(&stdout).expect("status --json stdout should parse");
    assert_eq!(
        payload["runtime"]["models"][0]["name"], "stub-model",
        "the runtime payload arrives verbatim, got: {stdout:?}"
    );
    assert_eq!(
        payload["processes"]["processes"][0]["pid"], 777,
        "the process payload arrives verbatim under its own key, got: {stdout:?}"
    );
}
