//! A native runtime that is installed and verified, but can't be loaded on
//! this machine, as when a system library it needs is missing.
//! Downloads are off and proxies refuse connections, so nothing leaves the
//! machine.
#![cfg(feature = "dynamic-native-runtime")]

use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const REASON: &str = "load native runtime unloadable from";

struct Finished {
    code: Option<i32>,
    stderr: String,
}

fn run(args: &[&str]) -> Finished {
    run_with(args, &[])
}

/// `cpu_features`: what the manifest says the runtime is compiled for.
fn run_with(args: &[&str], cpu_features: &[&str]) -> Finished {
    let home = tempfile::tempdir().unwrap();
    let home = home.path();
    let bundle = home.join("bundle");
    write_unloadable_bundle(&bundle, cpu_features);
    let config = home.join("config.toml");
    std::fs::write(&config, "").unwrap();
    // Windows resolves the cache folder from USERPROFILE only if it exists.
    std::fs::create_dir_all(home.join("AppData").join("Local")).unwrap();

    // A runtime installed beside the executable by `just build` can win
    // selection even with an explicit bundle directory. In that case
    // `serve` would keep running instead of reporting the fixture error.
    let built = Path::new(env!("CARGO_BIN_EXE_mesh-llm"));
    let isolated = home.join(built.file_name().unwrap());
    std::fs::copy(built, &isolated).unwrap();
    let mut command = Command::new(isolated);
    for (key, _) in std::env::vars_os() {
        let name = key.to_string_lossy().to_ascii_uppercase();
        if name.starts_with("MESH_LLM_") || name.starts_with("SKIPPY_NATIVE_RUNTIME_") {
            command.env_remove(key);
        }
    }
    command
        .arg("--config")
        .arg(&config)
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
        .env("MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR", &bundle)
        .env(
            "MESH_LLM_NATIVE_RUNTIME_CACHE_DIR",
            home.join("runtime-cache"),
        )
        .env("MESH_LLM_NO_RUNTIME_DOWNLOAD", "1")
        .env("MESH_LLM_SELF_UPDATE_REPO", "-/-")
        .env("DO_NOT_TRACK", "1")
        .env("HTTPS_PROXY", "http://127.0.0.1:1")
        .stdin(Stdio::null());
    // A concurrent fork can briefly keep the new executable open for writing.
    let mut retries = 0;
    let output = loop {
        match command.output() {
            Err(error)
                if error.kind() == std::io::ErrorKind::ExecutableFileBusy && retries < 100 =>
            {
                retries += 1;
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            result => break result.expect("run isolated mesh-llm"),
        }
    };
    Finished {
        code: output.status.code(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// Fits this build and this host, but its library is a text file.
fn write_unloadable_bundle(dir: &Path, cpu_features: &[&str]) {
    let contract = Command::new(env!("CARGO_BIN_EXE_mesh-llm"))
        .arg("--print-build-contract")
        .output()
        .unwrap();
    let contract: Value = serde_json::from_slice(&contract.stdout).unwrap();
    let library = b"not a library";
    let mut platform = json!({"os": std::env::consts::OS, "arch": std::env::consts::ARCH});
    if cfg!(target_os = "linux") {
        platform["min_glibc"] = json!("2.17");
    }
    if !cpu_features.is_empty() {
        platform["cpu_variants"] = json!([{"features": cpu_features}]);
    }
    let manifest = json!({"schema_version": 2, "runtime": {
        "id": "unloadable",
        "release_version": contract["runtime_release"],
        "skippy_abi": contract["skippy_abi"],
        "platform": platform,
        "backend": {"kind": "cpu"},
        "libraries": ["broken-library"],
        "files": {"broken-library": hex::encode(Sha256::digest(library))},
    }});
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("broken-library"), library).unwrap();
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
}

#[test]
fn a_read_only_command_says_why_the_runtime_does_not_load() {
    let gpus = run(&["gpus"]);
    assert_eq!(gpus.code, Some(0), "{}", gpus.stderr);
    assert!(gpus.stderr.contains(REASON), "{}", gpus.stderr);
    // Installing the same runtime again would not change that.
    assert!(!gpus.stderr.contains("runtime install"), "{}", gpus.stderr);
}

#[test]
fn a_node_that_cannot_load_its_runtime_says_why_and_can_be_restarted() {
    let serve = run(&["serve"]);
    for text in [REASON, "`mesh-llm client`"] {
        assert!(serve.stderr.contains(text), "{}", serve.stderr);
    }
    // Neither brings back a missing library.
    for text in ["runtime install", "mesh-llm update"] {
        assert!(!serve.stderr.contains(text), "{}", serve.stderr);
    }
    // A service starts it again, and the library can be there by then.
    assert_eq!(serve.code, Some(1), "{}", serve.stderr);
}

#[test]
fn a_node_whose_cpu_cannot_run_the_runtime_asks_not_to_be_restarted() {
    let runtime_for = &["made-up"];
    let serve = run_with(&["serve"], runtime_for);
    // A later start of this node may install a release that runs here.
    let updating = run_with(&["serve", "--auto-update"], runtime_for);
    assert_eq!(updating.code, Some(1), "{}", updating.stderr);

    // CPU features are detected on x86-64 only. Elsewhere the library is tried.
    if cfg!(target_arch = "x86_64") {
        assert!(
            updating.stderr.contains("compiled for MADE-UP"),
            "{}",
            updating.stderr
        );
        for text in ["compiled for MADE-UP", "`mesh-llm update`"] {
            assert!(serve.stderr.contains(text), "{}", serve.stderr);
        }
        assert_eq!(serve.code, Some(78), "{}", serve.stderr);
    } else {
        assert!(updating.stderr.contains(REASON), "{}", updating.stderr);
        assert!(serve.stderr.contains(REASON), "{}", serve.stderr);
        assert_eq!(serve.code, Some(1), "{}", serve.stderr);
    }
}
