//! `--auto-update` on a node whose native runtime does not load.
//!
//! The node runs behind a proxy that refuses every connection, so the test
//! sees each release check and none leaves the machine.
#![cfg(feature = "dynamic-native-runtime")]

use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread::{self, JoinHandle};

use mesh_llm_system::{backend::BinaryFlavor, release_target::ReleaseTarget};

const RELEASE_CHECK: &str = "CONNECT api.github.com:443 HTTP/1.1";
const LOAD_FAILURE: &str = "no compatible MeshLLM native runtime is installed or installable";
/// Resolves to no runtime on any machine, whatever is installed there.
const UNLOADABLE_RUNTIME: &str =
    "[runtime.native_runtime]\nselection = \"exact:no-such-runtime\"\n";

/// A root for hosts without a CA bundle: the release client needs one before
/// it connects. Its key was thrown away.
const TEST_ROOT: &str = "-----BEGIN CERTIFICATE-----
MIIBPjCB8aADAgECAhQqUZ8YlRwjdywuB+TJmvdHYheD6TAFBgMrZXAwFDESMBAG
A1UEAwwJdGVzdCByb290MCAXDTI2MTIyMzA2MTkwN1oYDzIxMjYxMTI5MDYxOTA3
WjAUMRIwEAYDVQQDDAl0ZXN0IHJvb3QwKjAFBgMrZXADIQA3BeK3Qw3S8RtokbdH
+9XVA3ySDoDfdeL3UrzwHwSeZKNTMFEwHQYDVR0OBBYEFJRt6FMrwlVOgrpLZuPV
276dvYSyMB8GA1UdIwQYMBaAFJRt6FMrwlVOgrpLZuPV276dvYSyMA8GA1UdEwEB
/wQFMAMBAf8wBQYDK2VwA0EALpF99ckDzsD1tBRCa8fPnQ+QWMM8KcKSvUiz7PXh
x6BUDe04PRlexc0DGFSoo8ChVkIVy7Re4Ww8jZ1TIOmGCA==
-----END CERTIFICATE-----
";

struct FailedStart {
    connections: Vec<String>,
    stderr: String,
}

fn start(home: &Path, config: &str, args: &[&str], env: &[(&str, &str)]) -> FailedStart {
    let config_path = home.join("config.toml");
    std::fs::write(&config_path, config).unwrap();
    // Windows resolves the cache folder from USERPROFILE only if it exists.
    std::fs::create_dir_all(home.join("AppData").join("Local")).unwrap();
    let root = home.join("root.pem");
    std::fs::write(&root, TEST_ROOT).unwrap();
    let (proxy, connections) = refusing_proxy();

    let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-llm"));
    for (key, _) in std::env::vars_os() {
        let name = key.to_string_lossy().to_ascii_uppercase();
        if name.starts_with("MESH_LLM_")
            || name.starts_with("SKIPPY_NATIVE_RUNTIME_")
            || name.ends_with("_PROXY")
        {
            command.env_remove(key);
        }
    }
    let output = command
        .arg("--config")
        .arg(&config_path)
        .args(args)
        // No GPU tools: a failed start waits for a survey that runs them.
        .env("PATH", home)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("LOCALAPPDATA", home.join("AppData").join("Local"))
        .env("HF_HUB_CACHE", home.join("hf-hub-cache"))
        .env("HF_XET_CACHE", home.join("hf-xet-cache"))
        .env("MESH_LLM_DATA_DIR", home.join("data"))
        .env("MESH_LLM_NO_RUNTIME_DOWNLOAD", "1")
        // Not a valid repository, so even a check past the proxy finds nothing.
        .env("MESH_LLM_SELF_UPDATE_REPO", "-/-")
        .env("DO_NOT_TRACK", "1")
        .env("SSL_CERT_FILE", &root)
        .env("HTTPS_PROXY", format!("http://{proxy}"))
        .envs(env.iter().copied())
        .stdin(Stdio::null())
        .output()
        .unwrap();
    writeln!(TcpStream::connect(proxy).unwrap(), "node exited").unwrap();

    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(!output.status.success(), "the node started: {stderr}");
    FailedStart {
        connections: connections.join().unwrap(),
        stderr,
    }
}

/// Refuses every connection and returns their request lines, up to the one
/// the test sends itself once the node exited.
fn refusing_proxy() -> (SocketAddr, JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let connections = thread::spawn(move || {
        let mut requests = Vec::new();
        loop {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = String::new();
            let _ = BufReader::new(&stream).read_line(&mut request);
            if request == "node exited\n" {
                return requests;
            }
            requests.push(request.trim_end().to_string());
            let _ = stream.write_all(b"HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\n\r\n");
        }
    });
    (address, connections)
}

/// Whether this build updates itself: a release exists for the platform and
/// no packager turned self-updates off.
fn build_updates_itself() -> bool {
    let released = ReleaseTarget::from_raw(
        std::env::consts::OS,
        std::env::consts::ARCH,
        BinaryFlavor::Cpu,
    )
    .is_ok_and(|target| target.plain_host().support_status().is_supported());
    released && option_env!("MESH_LLM_UPDATE_HINT").is_none_or(|hint| hint.trim().is_empty())
}

#[test]
fn a_runtime_that_does_not_load_gets_one_release_check() {
    if !build_updates_itself() {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let args = &["serve", "--auto-update"];
    let failed = start(home.path(), UNLOADABLE_RUNTIME, args, &[]);
    assert_eq!(failed.connections, [RELEASE_CHECK], "{}", failed.stderr);
    for shown in ["could not get the latest release", LOAD_FAILURE] {
        assert!(failed.stderr.contains(shown), "{}", failed.stderr);
    }

    // A service manager starts the node again a few seconds later.
    let restarted = start(home.path(), UNLOADABLE_RUNTIME, args, &[]);
    assert_eq!(restarted.connections, [""; 0], "{}", restarted.stderr);
    for shown in ["Auto-update skipped", LOAD_FAILURE] {
        assert!(restarted.stderr.contains(shown), "{}", restarted.stderr);
    }
}

/// Asserts that a start whose runtime does not load ends without a check.
fn assert_unchecked(args: &[&str], env: &[(&str, &str)]) {
    let home = tempfile::tempdir().unwrap();
    let failed = start(home.path(), UNLOADABLE_RUNTIME, args, env);
    assert_eq!(failed.connections, [""; 0], "{}", failed.stderr);
    assert!(failed.stderr.contains(LOAD_FAILURE), "{}", failed.stderr);
}

#[test]
fn a_start_without_auto_update_gets_no_release_check() {
    assert_unchecked(&["serve"], &[]);
}

#[test]
fn local_model_only_gets_no_release_check() {
    let args = "serve --local-model-only --model /model.gguf --auto-update";
    assert_unchecked(&args.split(' ').collect::<Vec<_>>(), &[]);
}

#[test]
fn the_restart_after_an_update_gets_no_second_release_check() {
    assert_unchecked(
        &["serve", "--auto-update"],
        &[("MESH_LLM_SELF_UPDATE_ATTEMPTED", "0.0.1")],
    );
}

#[test]
fn an_invalid_config_gets_no_release_check() {
    let home = tempfile::tempdir().unwrap();
    let failed = start(home.path(), "[runtime\n", &["serve", "--auto-update"], &[]);
    assert_eq!(failed.connections, [""; 0], "{}", failed.stderr);
}
