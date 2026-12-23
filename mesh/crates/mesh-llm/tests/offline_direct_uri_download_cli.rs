use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn direct_uri_request_key(uri: &str, file_selector: Option<&str>) -> String {
    let normalized_selector = file_selector.map(str::trim).filter(|s| !s.is_empty());
    let encoded = serde_json::to_vec(&(uri.trim(), normalized_selector))
        .expect("serializing (uri, selector) tuple cannot fail");
    format!("req-{}", sha256_hex(&encoded))
}

fn child_mesh_cache_dir(root: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        root.join("Library").join("Caches").join("mesh-llm")
    }
    #[cfg(target_os = "windows")]
    {
        let _ = root;
        mesh_llm_host_runtime::models::mesh_llm_cache_dir()
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        root.join("xdg-cache").join("mesh-llm")
    }
}

struct DirCleanupGuard(PathBuf);

impl Drop for DirCleanupGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn seed_cached_direct_uri(
    mesh_cache_dir: &Path,
    plugin_name: &str,
    uri: &str,
    file_selector: Option<&str>,
    content_id: &str,
    rel_path: &str,
    bytes: &[u8],
) -> (PathBuf, DirCleanupGuard) {
    let plugin_dir = mesh_cache_dir
        .join("plugin-sources")
        .join(plugin_name.to_ascii_lowercase());
    let entry_dir = plugin_dir.join(format!("id-{}", sha256_hex(content_id.as_bytes())));
    let files_dir = entry_dir.join("files");
    std::fs::create_dir_all(&files_dir).unwrap();

    let file_path = files_dir.join(rel_path);
    if let Some(parent) = file_path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&file_path, bytes).unwrap();

    let meta = serde_json::json!({
        "plugin": plugin_name.to_ascii_lowercase(),
        "content_id": content_id,
        "default_primary_path": rel_path,
        "files": {
            rel_path: {
                "sha256": sha256_hex(bytes),
                "size_bytes": bytes.len() as u64,
            }
        }
    });
    std::fs::write(
        entry_dir.join("source-meta.json"),
        serde_json::to_vec_pretty(&meta).unwrap(),
    )
    .unwrap();

    let request_key = direct_uri_request_key(uri, file_selector);
    let alias_path = plugin_dir.join(format!(
        "uri-{}.ref.json",
        sha256_hex(request_key.as_bytes())
    ));
    let alias = serde_json::json!({
        "content_id": content_id,
        "primary_relative_path": rel_path,
    });
    std::fs::write(&alias_path, serde_json::to_vec_pretty(&alias).unwrap()).unwrap();

    (file_path, DirCleanupGuard(plugin_dir))
}

fn offline_download_command(root: &Path, config: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-llm"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("MESH_LLM_") {
            command.env_remove(key);
        }
    }
    command
        .arg("--config")
        .arg(config)
        .args(args)
        .env("HF_HUB_CACHE", root.join("hf-cache"))
        .env("HF_HUB_OFFLINE", "1")
        .env("MESH_LLM_DATA_DIR", root.join("data"))
        .env("DO_NOT_TRACK", "1");
    // On Unix, redirect HOME and XDG_CACHE_HOME so the child uses the temp cache
    // root. On Windows, overriding USERPROFILE causes dirs 6's `cache_dir()` to
    // return `None` in the child while `child_mesh_cache_dir` seeds
    // `%LOCALAPPDATA%\mesh-llm`, so leave USERPROFILE untouched there (the test
    // plugin name is PID-unique and cleaned up by `DirCleanupGuard`).
    #[cfg(not(target_os = "windows"))]
    {
        command
            .env("HOME", root)
            .env("XDG_CACHE_HOME", root.join("xdg-cache"));
    }
    command
}

#[test]
fn offline_cached_direct_uri_succeeds_without_starting_missing_plugin_executable() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_name = format!("offline-s3-{}", std::process::id());
    let uri = "s3://corp-bucket/models/cached-demo.gguf";
    let missing_binary = temp.path().join("does-not-exist-plugin-bin");
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        format!(
            r#"[downloads]
sources = ["{plugin_name}"]

[[plugin]]
name = "{plugin_name}"
command = "{}"
"#,
            missing_binary.display().to_string().replace('\\', "\\\\")
        ),
    )
    .unwrap();

    let mesh_cache = child_mesh_cache_dir(temp.path());
    let (expected_path, _cleanup) = seed_cached_direct_uri(
        &mesh_cache,
        &plugin_name,
        uri,
        None,
        "etag-offline-demo-1",
        "cached-demo.gguf",
        b"GGUF-offline-cached-direct-uri",
    );

    // `mesh-llm download <uri>` resolves the offline alias without trying to
    // resolve or spawn the missing plugin binary.
    let download_out = offline_download_command(temp.path(), &config, &["download", uri])
        .output()
        .expect("mesh-llm download should run");
    assert!(
        download_out.status.success(),
        "mesh-llm download failed in offline mode:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&download_out.stdout),
        String::from_utf8_lossy(&download_out.stderr)
    );

    // `mesh-llm models download <uri> --json` uses the same shared acquisition
    // path and returns the cached local path without starting the plugin.
    let models_out =
        offline_download_command(temp.path(), &config, &["models", "download", uri, "--json"])
            .output()
            .expect("mesh-llm models download should run");
    assert!(
        models_out.status.success(),
        "mesh-llm models download failed in offline mode:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&models_out.stdout),
        String::from_utf8_lossy(&models_out.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&models_out.stdout).expect("valid JSON download output");
    assert_eq!(payload["requested_ref"], uri);
    assert_eq!(
        PathBuf::from(payload["path"].as_str().unwrap()),
        expected_path
    );
}
