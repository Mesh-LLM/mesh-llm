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

/// The shipped binary with the ambient environment neutralized: no inherited
/// `MESH_LLM_*` setting, no proxy that would receive a usage report, and every
/// directory it could write to pointed inside `home`.
fn isolated_binary(home: &std::path::Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-llm"));
    for (key, _) in std::env::vars_os() {
        let key = key.to_string_lossy();
        if key.starts_with("MESH_LLM_") || PROXIES.contains(&key.as_ref()) {
            command.env_remove(key.into_owned());
        }
    }
    command
        .env("HOME", home)
        .env("USERPROFILE", home)
        // The process bootstrap writes its Metal pipeline cache under the
        // cache directory; a temporary one keeps that check platform-neutral.
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("LOCALAPPDATA", home.join("cache"))
        // An inherited value would stop the bootstrap from creating its own.
        .env_remove("GGML_METAL_PIPELINE_CACHE_DIR")
        // The startup check of these prints a warning to stderr when an
        // inherited path is not writable.
        .env("HF_HUB_CACHE", home.join("hf-hub-cache"))
        .env("HF_XET_CACHE", home.join("hf-xet-cache"))
        // Durable logging keeps its store under the data directory.
        .env("MESH_LLM_DATA_DIR", home.join("data"));
    command
}

#[test]
fn completions_set_up_no_logging_and_report_no_usage() {
    let home = tempfile::tempdir().unwrap();
    // A usage report would show up here as a pending connection.
    let reports = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    reports.set_nonblocking(true).unwrap();

    let mut command = isolated_binary(home.path());
    command.args(["completions", "bash"]);
    let output = command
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
    // The bootstrap steps in `main` run before argument dispatch, and they
    // create directories: the Metal pipeline cache under the platform cache
    // directory, and the Hugging Face download directories. A `completions`
    // sourced from a shell profile must leave the home directory untouched,
    // whatever directory this platform resolves its caches to.
    let leftovers: Vec<_> = std::fs::read_dir(home.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert!(
        leftovers.is_empty(),
        "completions wrote into HOME, so it ran the process bootstrap: {leftovers:?}"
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

/// Completion generation must not accept a command line the normal entrypoint
/// rejects. `--memberships-config` requires the explicit `serve` surface.
#[test]
fn completions_keep_the_launch_surface_validation() {
    let home = tempfile::tempdir().unwrap();
    let output = isolated_binary(home.path())
        .args([
            "--memberships-config",
            "memberships.toml",
            "completions",
            "bash",
        ])
        .output()
        .unwrap();

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.contains("--memberships-config requires the explicit `serve` command"),
        "expected the launch surface rejection, got: {stderr}"
    );
    assert!(
        !output.stdout.starts_with(b"_mesh__llm() {"),
        "a rejected command line must not print a completion script"
    );
}

/// The help prescan answers `--help-advanced` before clap parses, so it wins
/// over a completion request in the same command line.
#[test]
fn advanced_help_wins_over_a_completion_request() {
    let home = tempfile::tempdir().unwrap();
    let output = isolated_binary(home.path())
        .args(["--help-advanced", "completions", "bash"])
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        !stdout.starts_with("_mesh__llm() {"),
        "advanced help must not be replaced by a completion script"
    );
    assert!(
        stdout.contains("--print-build-contract"),
        "advanced help reveals hidden options, got: {}",
        &stdout[..stdout.len().min(400)]
    );
}

/// `--plugin-arg` takes hyphenated values, so `--help-advanced` can reach the
/// process as a value rather than as the flag. The help prescan matches the raw
/// token, so advanced help still wins over the completion script.
#[test]
fn advanced_help_wins_when_a_value_consumes_the_token() {
    let home = tempfile::tempdir().unwrap();
    let output = isolated_binary(home.path())
        .args([
            "--plugin",
            "blobstore",
            "--plugin-arg",
            "--help-advanced",
            "completions",
            "bash",
        ])
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        !stdout.starts_with("_mesh__llm() {"),
        "advanced help must not be replaced by a completion script"
    );
    assert!(
        stdout.contains("--print-build-contract"),
        "advanced help reveals hidden options, got: {}",
        &stdout[..stdout.len().min(400)]
    );
}
