use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use mesh_llm_plugin::model_source::{
    ModelSourceAck, ModelSourceAvailability, ModelSourceDescription, ModelSourceFetchResult,
    ModelSourceFetchedFile, ModelSourceFileInfo, ModelSourceRequest, ModelSourceResponse,
    model_source,
};
use mesh_llm_plugin::models::AssetPlan;
use serde_json::json;
use serial_test::serial;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::inference::skippy::StageSourceFetch;
use crate::models::catalog::download_hf_repo_file_with_progress_label;
use crate::models::download_policy::set_download_policy_for_test;
use crate::models::plugin_cache::{
    StagingDirGuard, commit_plugin_direct_uri_files_to_cache, commit_plugin_repo_files_to_hf_cache,
    find_cached_hf_repo_file, lookup_cached_plugin_direct_uri,
};
use crate::models::resolve::{
    download_direct_uri_with_file, fetch_repo_sibling_entries, resolve_model_spec,
    resolve_model_spec_for_peer,
};
use crate::models::search::annotate_search_payload_with_model_sources;
use crate::network::receipt_audit::claimed_models::check_on_branch_via_sources;
use crate::plugin::model_assets::prepare_huggingface_for_test;
use crate::plugin::{BridgeFuture, PluginManager, PluginRpcBridge, RpcResult, proto};

const TEST_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

struct EnvGuard {
    saved: Vec<(String, Option<OsString>)>,
}

impl EnvGuard {
    fn set(vars: &[(&str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for (key, value) in vars {
            saved.push(((*key).to_string(), std::env::var_os(key)));
            // SAFETY: tests using EnvGuard are serialized with #[serial].
            unsafe {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, previous) in self.saved.drain(..).rev() {
            // SAFETY: tests using EnvGuard are serialized with #[serial].
            unsafe {
                match previous {
                    Some(v) => std::env::set_var(&key, v),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(Clone, Default)]
struct MockModelSourceState {
    repo_files: BTreeMap<String, Vec<u8>>,
    direct_files: BTreeMap<String, Vec<u8>>,
    commit: String,
    branch_contains_commit: Option<bool>,
    availability_fails: bool,
    fetch_calls: Arc<AtomicUsize>,
    describe_calls: Arc<AtomicUsize>,
    notify_calls: Arc<AtomicUsize>,
    last_notified_repo: Arc<Mutex<Option<String>>>,
}

struct MockModelSourceBridge {
    state: Arc<Mutex<MockModelSourceState>>,
}

impl PluginRpcBridge for MockModelSourceBridge {
    fn handle_request(
        &self,
        _plugin_name: String,
        method: String,
        params_json: String,
    ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
        let state = self.state.clone();
        Box::pin(async move {
            assert_eq!(method, "model_source/invoke");
            let request: ModelSourceRequest = serde_json::from_str(&params_json).unwrap();
            let snapshot = state.lock().unwrap().clone();
            let response = match request {
                ModelSourceRequest::Availability { repo, .. } => {
                    if snapshot.availability_fails {
                        return Err(proto::ErrorResponse {
                            code: -32000,
                            message: "index offline".into(),
                            data_json: String::new(),
                        });
                    }
                    ModelSourceResponse::Availability(ModelSourceAvailability {
                        listed: repo == "org/demo",
                        revision: Some(snapshot.commit.clone()),
                        seeders: Some(42),
                        infohash: Some("deadbeef".repeat(5)),
                        license_gate: Some(false),
                        metadata: BTreeMap::new(),
                    })
                }
                ModelSourceRequest::Describe { .. } => {
                    snapshot.describe_calls.fetch_add(1, Ordering::SeqCst);
                    let files = snapshot
                        .repo_files
                        .iter()
                        .map(|(path, bytes)| ModelSourceFileInfo {
                            path: path.clone(),
                            size_bytes: Some(bytes.len() as u64),
                            sha256: Some(sha256_hex(bytes)),
                        })
                        .collect();
                    ModelSourceResponse::Describe(ModelSourceDescription {
                        revision: Some(snapshot.commit.clone()),
                        branch_contains_commit: snapshot.branch_contains_commit,
                        files,
                    })
                }
                ModelSourceRequest::Fetch(fetch) => {
                    snapshot.fetch_calls.fetch_add(1, Ordering::SeqCst);
                    let dest = PathBuf::from(&fetch.dest_dir);
                    if fetch.direct_uri.is_some() {
                        let mut out_files = Vec::new();
                        let mut total_bytes = 0u64;
                        let target_keys: Vec<String> = if let Some(sel) = fetch.file.as_deref() {
                            snapshot
                                .direct_files
                                .keys()
                                .filter(|k| k.contains(sel))
                                .cloned()
                                .collect()
                        } else {
                            snapshot.direct_files.keys().cloned().collect()
                        };
                        for rel in &target_keys {
                            let bytes = &snapshot.direct_files[rel];
                            let staged = dest.join(rel);
                            if let Some(parent) = staged.parent() {
                                std::fs::create_dir_all(parent).unwrap();
                            }
                            std::fs::write(&staged, bytes).unwrap();
                            total_bytes += bytes.len() as u64;
                            out_files.push(ModelSourceFetchedFile {
                                relative_path: rel.clone(),
                                staged_path: rel.clone(),
                                size_bytes: Some(bytes.len() as u64),
                                sha256: Some(sha256_hex(bytes)),
                            });
                        }
                        ModelSourceResponse::Fetch(ModelSourceFetchResult {
                            revision: None,
                            content_id: Some("aabbccdd".repeat(5)),
                            primary_relative_path: target_keys.first().cloned(),
                            files: out_files,
                            total_bytes,
                            elapsed_ms: 10,
                        })
                    } else {
                        let requested: Vec<String> = if fetch.expected_files.is_empty() {
                            fetch.file.into_iter().collect()
                        } else {
                            fetch.expected_files.into_iter().map(|f| f.path).collect()
                        };
                        let mut out_files = Vec::new();
                        let mut total_bytes = 0u64;
                        for rel in requested {
                            let Some(bytes) = snapshot.repo_files.get(&rel) else {
                                return Err(proto::ErrorResponse {
                                    code: -32000,
                                    message: format!("file {rel} not in mock source"),
                                    data_json: String::new(),
                                });
                            };
                            let staged = dest.join(&rel);
                            if let Some(parent) = staged.parent() {
                                std::fs::create_dir_all(parent).unwrap();
                            }
                            std::fs::write(&staged, bytes).unwrap();
                            total_bytes += bytes.len() as u64;
                            out_files.push(ModelSourceFetchedFile {
                                relative_path: rel.clone(),
                                staged_path: rel.clone(),
                                size_bytes: Some(bytes.len() as u64),
                                sha256: Some(sha256_hex(bytes)),
                            });
                        }
                        ModelSourceResponse::Fetch(ModelSourceFetchResult {
                            revision: Some(snapshot.commit.clone()),
                            content_id: None,
                            primary_relative_path: None,
                            files: out_files,
                            total_bytes,
                            elapsed_ms: 25,
                        })
                    }
                }
                ModelSourceRequest::NotifyCached { repo, .. } => {
                    snapshot.notify_calls.fetch_add(1, Ordering::SeqCst);
                    *snapshot.last_notified_repo.lock().unwrap() = repo;
                    ModelSourceResponse::NotifyCached(ModelSourceAck { accepted: true })
                }
            };
            Ok(RpcResult {
                result_json: serde_json::to_string(&response).unwrap(),
            })
        })
    }

    fn handle_notification(&self, _: String, _: String, _: String) -> BridgeFuture<()> {
        Box::pin(async {})
    }
}

async fn mock_plugin_manager(
    plugin_name: &str,
    state: Arc<Mutex<MockModelSourceState>>,
) -> PluginManager {
    let manager =
        PluginManager::for_test_bridge(&[plugin_name], Arc::new(MockModelSourceBridge { state }));
    let manifest = mesh_llm_plugin::plugin_manifest![
        model_source()
            .uri_schemes(["bt", "magnet"])
            .supports_describe(true)
            .supports_notify_cached(true)
    ];
    manager
        .set_test_manifests(BTreeMap::from([(plugin_name.to_string(), manifest)]))
        .await;
    manager
}

async fn spawn_fixed_status_http_server(
    status_line: &'static str,
) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = hits.clone();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            hits_clone.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 2048];
            let _ = socket.read(&mut buf).await;
            let body = r#"{"error":"mock"}"#;
            let response = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });
    (format!("http://{addr}"), hits, handle)
}

#[tokio::test]
#[serial]
async fn plugin_only_repo_fetch_verifies_commits_caches_and_notifies() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("demo-Q4_K_M.gguf".into(), b"verified gguf bytes".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let notify_calls = state.lock().unwrap().notify_calls.clone();
    let last_repo = state.lock().unwrap().last_notified_repo.clone();

    let manager = mock_plugin_manager("mock-bt", state).await;
    let _policy =
        set_download_policy_for_test(vec!["mock-bt".into()], BTreeMap::new(), None, Some(manager));

    let first = download_hf_repo_file_with_progress_label(
        "org/demo",
        None,
        "demo-Q4_K_M.gguf",
        "org/demo:Q4_K_M",
        false,
    )
    .await
    .unwrap();
    assert_eq!(std::fs::read(&first.path).unwrap(), b"verified gguf bytes");
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);
    assert_eq!(notify_calls.load(Ordering::SeqCst), 1);
    assert_eq!(last_repo.lock().unwrap().as_deref(), Some("org/demo"));

    // Staging directory must be completely cleaned up after commit.
    let staging_root = xdg_cache.join("mesh-llm").join("plugin-staging");
    if staging_root.exists() {
        assert_eq!(std::fs::read_dir(&staging_root).unwrap().count(), 0);
    }

    // Second fetch hits canonical HF cache without invoking the plugin again.
    let second = download_hf_repo_file_with_progress_label(
        "org/demo",
        None,
        "demo-Q4_K_M.gguf",
        "org/demo:Q4_K_M",
        false,
    )
    .await
    .unwrap();
    assert_eq!(second.path, first.path);
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);

    // Moving branch/tag never falsely hits refs/main.
    assert!(
        find_cached_hf_repo_file(&hf_cache, "org/demo", Some("v2-branch"), "demo-Q4_K_M.gguf")
            .is_none()
    );
    assert!(
        find_cached_hf_repo_file(&hf_cache, "org/demo", Some(TEST_COMMIT), "demo-Q4_K_M.gguf")
            .is_some()
    );
}

#[tokio::test]
#[serial]
async fn plugin_only_sibling_discovery_makes_zero_hf_requests() {
    let tmp = tempfile::tempdir().unwrap();
    let (hf_endpoint, hf_hits, server) =
        spawn_fixed_status_http_server("500 Internal Server Error").await;
    let _env = EnvGuard::set(&[
        ("HF_ENDPOINT", Some(&hf_endpoint)),
        (
            "HF_HUB_CACHE",
            Some(tmp.path().join("hf").to_str().unwrap()),
        ),
        ("HOME", Some(tmp.path().to_str().unwrap())),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("demo-Q4_K_M.gguf".into(), b"gguf".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let describe_calls = state.lock().unwrap().describe_calls.clone();
    let manager = mock_plugin_manager("mock-bt", state).await;
    let _policy =
        set_download_policy_for_test(vec!["mock-bt".into()], BTreeMap::new(), None, Some(manager));

    let siblings = fetch_repo_sibling_entries("org/demo", "main")
        .await
        .unwrap();
    assert_eq!(siblings, vec![("demo-Q4_K_M.gguf".to_string(), Some(4))]);
    assert_eq!(describe_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        hf_hits.load(Ordering::SeqCst),
        0,
        "plugin-only sources must make zero Hugging Face requests"
    );
    server.abort();
}

#[tokio::test]
#[serial]
async fn hf_401_and_403_never_fall_back_to_plugin_while_404_does() {
    for (status_line, expect_fallback) in [
        ("401 Unauthorized", false),
        ("403 Forbidden", false),
        ("404 Not Found", true),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let hf_cache = tmp.path().join("hf-cache");
        let xdg_cache = tmp.path().join("xdg-cache");
        let (hf_endpoint, _hf_hits, server) = spawn_fixed_status_http_server(status_line).await;
        let _env = EnvGuard::set(&[
            ("HF_ENDPOINT", Some(&hf_endpoint)),
            ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
            ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
            ("HOME", Some(tmp.path().to_str().unwrap())),
        ]);

        let state = Arc::new(Mutex::new(MockModelSourceState {
            repo_files: BTreeMap::from([("gated.gguf".into(), b"fallback payload".to_vec())]),
            commit: TEST_COMMIT.into(),
            ..Default::default()
        }));
        let fetch_calls = state.lock().unwrap().fetch_calls.clone();
        let manager = mock_plugin_manager("mock-bt", state).await;
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "mock-bt".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );

        let result = download_hf_repo_file_with_progress_label(
            "org/gated",
            None,
            "gated.gguf",
            "org/gated/gated.gguf",
            false,
        )
        .await;

        if expect_fallback {
            let download = result.expect("404 should fall back to configured plugin");
            assert_eq!(std::fs::read(&download.path).unwrap(), b"fallback payload");
            assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);
        } else {
            assert!(
                result.is_err(),
                "{status_line} must fail without falling back"
            );
            assert_eq!(
                fetch_calls.load(Ordering::SeqCst),
                0,
                "{status_line} must never invoke model_source.v1 plugins"
            );
        }
        server.abort();
    }
}

#[tokio::test]
async fn cache_commit_fails_closed_on_missing_sha_mismatch_bad_commit_and_escape() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let staging_base = tmp.path().join("mesh-cache");

    // 1. Missing expected SHA-256 fails closed and cleans up staging dir.
    let staging_path = {
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        std::fs::write(staging.path().join("a.gguf"), b"hello").unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(
            &hf_cache,
            "org/model",
            None,
            TEST_COMMIT,
            staging.path(),
            &[ModelSourceFetchedFile {
                relative_path: "a.gguf".into(),
                staged_path: "a.gguf".into(),
                size_bytes: Some(5),
                sha256: None,
            }],
            &BTreeMap::new(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("missing expected SHA-256"),
            "{err}"
        );
        staging.path().to_path_buf()
    };
    assert!(
        !staging_path.exists(),
        "StagingDirGuard must clean up on drop"
    );

    // 2. Atomic rollback: shard 1 matches, shard 2 mismatches -> neither installed.
    {
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        std::fs::write(staging.path().join("s1.gguf"), b"shard-one").unwrap();
        std::fs::write(staging.path().join("s2.gguf"), b"corrupted").unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(
            &hf_cache,
            "org/atomic",
            None,
            TEST_COMMIT,
            staging.path(),
            &[
                ModelSourceFetchedFile {
                    relative_path: "s1.gguf".into(),
                    staged_path: "s1.gguf".into(),
                    size_bytes: Some(9),
                    sha256: Some(sha256_hex(b"shard-one")),
                },
                ModelSourceFetchedFile {
                    relative_path: "s2.gguf".into(),
                    staged_path: "s2.gguf".into(),
                    size_bytes: Some(9),
                    sha256: Some(sha256_hex(b"shard-two")),
                },
            ],
            &BTreeMap::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");
        assert!(find_cached_hf_repo_file(&hf_cache, "org/atomic", None, "s1.gguf").is_none());
    }

    // 3. Non-40-hex commit SHA fails closed.
    {
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        std::fs::write(staging.path().join("a.gguf"), b"hello").unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(
            &hf_cache,
            "org/model",
            None,
            "main",
            staging.path(),
            &[ModelSourceFetchedFile {
                relative_path: "a.gguf".into(),
                staged_path: "a.gguf".into(),
                size_bytes: Some(5),
                sha256: Some(sha256_hex(b"hello")),
            }],
            &BTreeMap::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("40-character commit SHA"), "{err}");
    }

    // 4. Staged symlink escaping dest_dir fails closed.
    #[cfg(unix)]
    {
        let secret = tmp.path().join("outside-secret.bin");
        std::fs::write(&secret, b"secret").unwrap();
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        let escaped_link = staging.path().join("escape.gguf");
        std::os::unix::fs::symlink(&secret, &escaped_link).unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(
            &hf_cache,
            "org/model",
            None,
            TEST_COMMIT,
            staging.path(),
            &[ModelSourceFetchedFile {
                relative_path: "escape.gguf".into(),
                staged_path: "escape.gguf".into(),
                size_bytes: Some(6),
                sha256: Some(sha256_hex(b"secret")),
            }],
            &BTreeMap::new(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("escapes host staging directory"),
            "{err}"
        );
    }
}

#[tokio::test]
#[serial]
async fn direct_uri_requires_opt_in_caches_and_is_refused_for_peers() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        direct_files: BTreeMap::from([
            ("a-Q4_K_M.gguf".into(), b"file-a".to_vec()),
            ("b-Q8_0.gguf".into(), b"file-b".to_vec()),
        ]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let manager = mock_plugin_manager("mock-bt", state).await;

    // 1. Not opted in (default ["huggingface"]) -> refused!
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        let err = resolve_model_spec(Path::new(
            "bt://aabbccddaabbccddaabbccddaabbccddaabbccdd/a.gguf",
        ))
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("No opted-in model_source.v1 plugin"),
            "{err}"
        );
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);
    }

    // 2. Opted in locally -> succeeds locally, caches, and STILL refused on peer path!
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "mock-bt".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );
        let uri = "bt://aabbccddaabbccddaabbccddaabbccddaabbccdd";

        // Peer stage-fetch paths MUST refuse direct URIs even when opted in locally.
        let peer_err = resolve_model_spec_for_peer(Path::new(uri))
            .await
            .unwrap_err();
        assert!(
            peer_err.to_string().contains("not permitted on peer"),
            "{peer_err}"
        );
        assert!(
            StageSourceFetch::Allowed
                .resolve_model_candidate("magnet:?xt=urn:btih:aabbccdd")
                .await
                .is_none()
        );
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);

        // Local download succeeds and caches.
        let first = download_direct_uri_with_file(uri, None).await.unwrap();
        assert_eq!(std::fs::read(&first).unwrap(), b"file-a");
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);

        // Repeat local resolution hits provider cache without calling plugin again.
        let second = resolve_model_spec(Path::new(uri)).await.unwrap();
        assert_eq!(second, first);
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);
    }

    // 3. Direct-URI metadata merges across multiple files under the same content_id.
    let mesh_cache = xdg_cache.join("mesh-llm");
    let staging1 = StagingDirGuard::create_under(&mesh_cache).unwrap();
    std::fs::write(staging1.path().join("a.gguf"), b"alpha").unwrap();
    commit_plugin_direct_uri_files_to_cache(
        &mesh_cache,
        "mock-bt",
        "cid-merge",
        staging1.path(),
        &[ModelSourceFetchedFile {
            relative_path: "a.gguf".into(),
            staged_path: "a.gguf".into(),
            size_bytes: Some(5),
            sha256: Some(sha256_hex(b"alpha")),
        }],
        Some("a.gguf"),
        true,
    )
    .await
    .unwrap();

    let staging2 = StagingDirGuard::create_under(&mesh_cache).unwrap();
    std::fs::write(staging2.path().join("b.gguf"), b"beta").unwrap();
    commit_plugin_direct_uri_files_to_cache(
        &mesh_cache,
        "mock-bt",
        "cid-merge",
        staging2.path(),
        &[ModelSourceFetchedFile {
            relative_path: "b.gguf".into(),
            staged_path: "b.gguf".into(),
            size_bytes: Some(4),
            sha256: Some(sha256_hex(b"beta")),
        }],
        Some("b.gguf"),
        false,
    )
    .await
    .unwrap();

    let hit_a =
        lookup_cached_plugin_direct_uri(&mesh_cache, "mock-bt", "cid-merge", Some("a.gguf"))
            .expect("file A preserved after merging file B");
    let hit_b =
        lookup_cached_plugin_direct_uri(&mesh_cache, "mock-bt", "cid-merge", Some("b.gguf"))
            .expect("file B present");
    let hit_default = lookup_cached_plugin_direct_uri(&mesh_cache, "mock-bt", "cid-merge", None)
        .expect("default primary preserved");
    assert_eq!(std::fs::read(&hit_a.primary_path).unwrap(), b"alpha");
    assert_eq!(std::fs::read(&hit_b.primary_path).unwrap(), b"beta");
    assert_eq!(hit_default.primary_path, hit_a.primary_path);
}

#[tokio::test]
#[serial]
async fn model_assets_prepare_huggingface_uses_per_model_plugin_source() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([
            ("config.json".into(), br#"{"arch":"demo"}"#.to_vec()),
            ("weights.safetensors".into(), b"weights".to_vec()),
        ]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("mock-bt", state).await;
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into()],
        BTreeMap::from([("org/provider-model".into(), vec!["mock-bt".into()])]),
        None,
        Some(manager),
    );

    let plan = AssetPlan {
        model: "org/provider-model".into(),
        repo: "org/provider-model".into(),
        revision: "main".into(),
        files: vec!["config.json".into(), "weights.safetensors".into()],
    };
    let prepared = prepare_huggingface_for_test(&plan).await.unwrap();
    assert_eq!(prepared.revision, TEST_COMMIT);
    assert_eq!(
        std::fs::read(&prepared.files["weights.safetensors"]).unwrap(),
        b"weights"
    );
    assert!(prepared.directory.ends_with(TEST_COMMIT));
}

#[tokio::test]
#[serial]
async fn search_annotates_availability_and_degrades_when_plugin_fails() {
    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("mock-bt", state.clone()).await;

    // Default ["huggingface"] leaves search payload completely unchanged.
    let mut untouched = json!({ "results": [{ "ref": "org/demo:Q4_K_M" }] });
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        annotate_search_payload_with_model_sources(&mut untouched).await;
        assert!(untouched["results"][0].get("sources").is_none());
    }

    // Active plugin annotates availability.
    let mut annotated = json!({ "results": [{ "ref": "org/demo:Q4_K_M" }] });
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "mock-bt".into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        annotate_search_payload_with_model_sources(&mut annotated).await;
        let source = &annotated["results"][0]["sources"]["mock-bt"];
        assert_eq!(source["listed"], true);
        assert_eq!(source["seeders"], 42);
        assert_eq!(source["license_gate"], false);
    }

    // Plugin error degrades cleanly without failing or injecting partial data.
    state.lock().unwrap().availability_fails = true;
    let mut degraded = json!({ "results": [{ "ref": "org/demo:Q4_K_M" }] });
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "mock-bt".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );
        annotate_search_payload_with_model_sources(&mut degraded).await;
        assert!(degraded["results"][0].get("sources").is_none());
    }
}

#[tokio::test]
#[serial]
async fn receipt_audit_branch_check_uses_model_source_plugin_and_fails_closed() {
    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        branch_contains_commit: Some(true),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("mock-bt", state.clone()).await;
    let _policy =
        set_download_policy_for_test(vec!["mock-bt".into()], BTreeMap::new(), None, Some(manager));
    let hf_file = skippy_receipt_audit::claimed_file::HfFile {
        repo: "org/demo".into(),
        revision: TEST_COMMIT.into(),
        file: "demo.gguf".into(),
    };

    // Run on a blocking worker thread just like the real audit worker!
    let file_ok = hf_file.clone();
    tokio::task::spawn_blocking(move || check_on_branch_via_sources(&file_ok, "main"))
        .await
        .unwrap()
        .expect("branch_contains_commit = Some(true) must pass");

    state.lock().unwrap().branch_contains_commit = Some(false);
    let file_false = hf_file.clone();
    let err = tokio::task::spawn_blocking(move || check_on_branch_via_sources(&file_false, "main"))
        .await
        .unwrap()
        .unwrap_err();
    assert!(
        skippy_receipt_audit::claimed_file::NotOnBranch::caused(&err),
        "branch_contains_commit = Some(false) must return NotOnBranch: {err}"
    );

    state.lock().unwrap().branch_contains_commit = None;
    let file_unknown = hf_file;
    let err =
        tokio::task::spawn_blocking(move || check_on_branch_via_sources(&file_unknown, "main"))
            .await
            .unwrap()
            .unwrap_err();
    assert!(
        err.to_string().contains("could not verify"),
        "branch_contains_commit = None must fail closed: {err}"
    );
}
