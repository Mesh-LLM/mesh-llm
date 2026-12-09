//! A shell profile sources the completion script on every shell startup, so
//! `completions` must print the script and set up nothing else: no log store,
//! no analytics notice, no usage report.

use std::io::Read;
use std::net::TcpListener;
use std::process::Command;

/// A proxy would take the usage report instead of the listener in the test.
const PROXIES: &[&str] = &[
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
];

#[test]
fn completions_set_up_no_logging_and_report_no_usage() {
    let home = tempfile::tempdir().unwrap();
    // A usage report would show up here as a pending connection.
    let reports = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    reports.set_nonblocking(true).unwrap();

    let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-llm"));
    command.args(["completions", "bash"]);
    for (key, _) in std::env::vars_os() {
        let key = key.to_string_lossy();
        if key.starts_with("MESH_LLM_") || PROXIES.contains(&key.as_ref()) {
            command.env_remove(key.into_owned());
        }
    }
    let output = command
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        // The startup check of these prints a warning to stderr when an
        // inherited path is not writable.
        .env("HF_HUB_CACHE", home.path().join("hf-hub-cache"))
        .env("HF_XET_CACHE", home.path().join("hf-xet-cache"))
        // Durable logging keeps its store under the data directory.
        .env("MESH_LLM_DATA_DIR", home.path().join("data"))
        // Reporting on, with somewhere to send to: a report becomes visible.
        .env("MESH_LLM_ANALYTICS", "1")
        .env("MESH_LLM_POSTHOG_KEY", "completions-test-key")
        .env(
            "MESH_LLM_POSTHOG_HOST",
            format!("http://{}", reports.local_addr().unwrap()),
        )
        .output()
        .unwrap();

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.is_empty(), "{stderr}");
    assert!(
        output.stdout.starts_with(b"_mesh__llm() {"),
        "not the completion script, got: {}",
        String::from_utf8_lossy(&output.stdout[..output.stdout.len().min(60)])
    );
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("complete -F _mesh__llm"),
        "the script must register the completion for mesh-llm"
    );
    assert!(
        !home.path().join("data").exists(),
        "completions must not set up its data directory"
    );
    match reports.accept() {
        Ok((mut connection, _)) => {
            let mut request = Vec::new();
            connection.read_to_end(&mut request).unwrap();
            panic!(
                "completions sent a usage report: {}",
                String::from_utf8_lossy(&request[..request.len().min(80)])
            );
        }
        Err(error) => assert_eq!(
            error.kind(),
            std::io::ErrorKind::WouldBlock,
            "unexpected error on the report listener: {error}"
        ),
    }
}
