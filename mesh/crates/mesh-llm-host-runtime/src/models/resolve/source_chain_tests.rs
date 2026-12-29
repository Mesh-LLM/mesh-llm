use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use mesh_llm_plugin::model_source::{
    ModelSourceAck, ModelSourceAvailability, ModelSourceDescription, ModelSourceFetchResult,
    ModelSourceFetchedFile, ModelSourceFileInfo, ModelSourceRangeResult, ModelSourceRequest,
    ModelSourceResolvedUri, ModelSourceResponse, ModelSourceSearchHit, ModelSourceSearchResults,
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
    DirectUriCacheLookup, DirectUriCommitRequest, RepoCacheCommitRequest, StagingDirGuard,
    commit_plugin_direct_uri_files_to_cache, commit_plugin_repo_files_to_hf_cache,
    find_cached_hf_repo_file, lookup_cached_plugin_direct_uri, validate_relative_path,
};
use crate::models::resolve::source_chain::{
    PluginRepoFetchOptions, download_direct_uri_via_plugin, fetch_repo_files_via_plugin,
    notify_cached_hf_files_if_public, read_repo_range_via_plugin,
};
use crate::models::resolve::{
    download_direct_uri_with_file, download_direct_uri_with_file_details,
    fetch_repo_sibling_entries, resolve_model_spec, resolve_model_spec_for_peer,
};
use crate::models::search::{
    annotate_search_payload_with_model_sources, append_model_source_search_hits,
};
use crate::network::receipt_audit::claimed_models::{
    check_on_branch_via_sources, should_fallback_audit_hf_error,
};
use crate::plugin::model_assets::prepare_huggingface_for_test;
use crate::plugin::{BridgeFuture, PluginManager, PluginRpcBridge, RpcResult, proto};

const TEST_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const OTHER_COMMIT: &str = "fedcba9876543210fedcba9876543210fedcba98";

pub(super) struct EnvGuard {
    saved: Vec<(String, Option<OsString>)>,
}

impl EnvGuard {
    pub(super) fn set(vars: &[(&str, Option<&str>)]) -> Self {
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

#[derive(Clone)]
pub(super) struct MockDirectUriRoute {
    pub(super) content_id: String,
    pub(super) resolve_primary: Option<String>,
    pub(super) fetched_rel: String,
    pub(super) bytes: Vec<u8>,
}

#[derive(Clone, Default)]
pub(super) struct MockModelSourceState {
    pub(super) repo_files: BTreeMap<String, Vec<u8>>,
    /// Direct URI -> (content_id, file_rel_path, bytes)
    pub(super) direct_uris: BTreeMap<String, (String, String, Vec<u8>)>,
    /// Selector-aware Direct URI routes keyed by `(uri, selector)`.
    pub(super) direct_uri_routes: BTreeMap<(String, Option<String>), MockDirectUriRoute>,
    pub(super) commit: String,
    pub(super) fetch_commit_override: Option<String>,
    pub(super) branch_contains_commit: Option<bool>,
    pub(super) availability_fails: bool,
    pub(super) search_hits: Vec<ModelSourceSearchHit>,
    pub(super) fetch_calls: Arc<AtomicUsize>,
    pub(super) describe_calls: Arc<AtomicUsize>,
    pub(super) resolve_calls: Arc<AtomicUsize>,
    pub(super) notify_calls: Arc<AtomicUsize>,
    pub(super) last_notified_repo: Arc<Mutex<Option<String>>>,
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
                            message: "source offline".into(),
                            data_json: String::new(),
                        });
                    }
                    ModelSourceResponse::Availability(ModelSourceAvailability {
                        listed: repo == "org/demo",
                        revision: Some(snapshot.commit.clone()),
                        content_id: Some("etag-demo-1".into()),
                        size_bytes: Some(1024),
                        license_gate: Some(false),
                        summary: Some("mirrored on corp CDN".into()),
                        metadata: BTreeMap::from([("region".into(), json!("us-east"))]),
                    })
                }
                ModelSourceRequest::Resolve { uri, file } => {
                    snapshot.resolve_calls.fetch_add(1, Ordering::SeqCst);
                    if let Some(route) = snapshot.direct_uri_routes.get(&(uri.clone(), file)) {
                        ModelSourceResponse::Resolve(ModelSourceResolvedUri {
                            content_id: route.content_id.clone(),
                            immutable: true,
                            primary_relative_path: route.resolve_primary.clone(),
                            size_bytes: Some(route.bytes.len() as u64),
                            metadata: BTreeMap::new(),
                        })
                    } else if let Some((content_id, rel, bytes)) = snapshot.direct_uris.get(&uri) {
                        ModelSourceResponse::Resolve(ModelSourceResolvedUri {
                            content_id: content_id.clone(),
                            immutable: true,
                            primary_relative_path: Some(rel.clone()),
                            size_bytes: Some(bytes.len() as u64),
                            metadata: BTreeMap::new(),
                        })
                    } else {
                        return Err(proto::ErrorResponse {
                            code: -32000,
                            message: format!("unknown URI {uri}"),
                            data_json: String::new(),
                        });
                    }
                }
                ModelSourceRequest::Search { .. } => {
                    ModelSourceResponse::Search(ModelSourceSearchResults {
                        hits: snapshot.search_hits.clone(),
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
                    if let Some(uri) = fetch.direct_uri.as_deref() {
                        let resolved = snapshot
                            .direct_uri_routes
                            .get(&(uri.to_string(), fetch.file.clone()))
                            .map(|route| (&route.content_id, &route.fetched_rel, &route.bytes))
                            .or_else(|| {
                                snapshot
                                    .direct_uris
                                    .get(uri)
                                    .map(|(cid, rel, bytes)| (cid, rel, bytes))
                            });
                        let Some((content_id, rel, bytes)) = resolved else {
                            return Err(proto::ErrorResponse {
                                code: -32000,
                                message: format!("direct URI {uri} not found"),
                                data_json: String::new(),
                            });
                        };
                        let staged = dest.join(rel);
                        if let Some(parent) = staged.parent() {
                            std::fs::create_dir_all(parent).unwrap();
                        }
                        std::fs::write(&staged, bytes).unwrap();
                        ModelSourceResponse::Fetch(ModelSourceFetchResult {
                            revision: None,
                            content_id: Some(content_id.clone()),
                            primary_relative_path: Some(rel.clone()),
                            files: vec![ModelSourceFetchedFile {
                                relative_path: rel.clone(),
                                staged_path: rel.clone(),
                                size_bytes: Some(bytes.len() as u64),
                                sha256: Some(sha256_hex(bytes)),
                            }],
                            total_bytes: bytes.len() as u64,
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
                            revision: Some(
                                snapshot
                                    .fetch_commit_override
                                    .clone()
                                    .unwrap_or_else(|| snapshot.commit.clone()),
                            ),
                            content_id: None,
                            primary_relative_path: None,
                            files: out_files,
                            total_bytes,
                            elapsed_ms: 25,
                        })
                    }
                }
                ModelSourceRequest::Cancel { .. } => {
                    ModelSourceResponse::Cancel(ModelSourceAck { accepted: true })
                }
                ModelSourceRequest::ReadRange {
                    file,
                    offset,
                    length,
                    ..
                } => {
                    let Some(bytes) = snapshot.repo_files.get(&file) else {
                        return Err(proto::ErrorResponse {
                            code: -32000,
                            message: format!("file {file} not found"),
                            data_json: String::new(),
                        });
                    };
                    let start = (offset as usize).min(bytes.len());
                    let end = start.saturating_add(length as usize).min(bytes.len());
                    use base64::Engine as _;
                    let encoded =
                        base64::engine::general_purpose::STANDARD.encode(&bytes[start..end]);
                    ModelSourceResponse::ReadRange(ModelSourceRangeResult {
                        data_base64: encoded,
                        total_size: Some(bytes.len() as u64),
                    })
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

pub(super) async fn mock_plugin_manager(
    plugin_name: &str,
    state: Arc<Mutex<MockModelSourceState>>,
) -> PluginManager {
    let manager =
        PluginManager::for_test_bridge(&[plugin_name], Arc::new(MockModelSourceBridge { state }));
    let manifest = mesh_llm_plugin::plugin_manifest![
        model_source()
            .uri_schemes(["s3", "oci", "nas", "bt", "magnet"])
            .supports_describe(true)
            .supports_notify_cached(true)
            .supports_resolve(true)
            .supports_search(true)
            .supports_range_read(true)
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
async fn plugin_only_repo_fetch_verifies_commits_caches_branches_and_notifies() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("demo-Q4_K_M.gguf".into(), b"verified gguf bytes".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let notify_calls = state.lock().unwrap().notify_calls.clone();
    let last_repo = state.lock().unwrap().last_notified_repo.clone();

    let manager = mock_plugin_manager("corp-src", state).await;
    let _policy = set_download_policy_for_test(
        vec!["corp-src".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    let first = download_hf_repo_file_with_progress_label(
        "org/demo",
        Some("v2"),
        "demo-Q4_K_M.gguf",
        "org/demo@v2:Q4_K_M",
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

    // Repeat fetch for non-main branch `v2` hits `refs/v2` without re-fetching,
    // while `main` does NOT falsely hit `refs/v2`.
    let second = download_hf_repo_file_with_progress_label(
        "org/demo",
        Some("v2"),
        "demo-Q4_K_M.gguf",
        "org/demo@v2:Q4_K_M",
        false,
    )
    .await
    .unwrap();
    assert_eq!(second.path, first.path);
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);
    assert!(
        find_cached_hf_repo_file(&hf_cache, "org/demo", Some("main"), "demo-Q4_K_M.gguf").is_none()
    );
    assert!(
        find_cached_hf_repo_file(&hf_cache, "org/demo", Some("v2"), "demo-Q4_K_M.gguf").is_some()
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
        ("HF_HUB_OFFLINE", None),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("demo-Q4_K_M.gguf".into(), b"gguf".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let describe_calls = state.lock().unwrap().describe_calls.clone();
    let manager = mock_plugin_manager("corp-src", state).await;
    let _policy = set_download_policy_for_test(
        vec!["corp-src".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    let siblings = fetch_repo_sibling_entries("org/demo", "main", None)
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
            ("HF_HUB_OFFLINE", None),
        ]);

        let state = Arc::new(Mutex::new(MockModelSourceState {
            repo_files: BTreeMap::from([("gated.gguf".into(), b"fallback payload".to_vec())]),
            commit: TEST_COMMIT.into(),
            ..Default::default()
        }));
        let fetch_calls = state.lock().unwrap().fetch_calls.clone();
        let manager = mock_plugin_manager("corp-src", state).await;
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "corp-src".into()],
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
#[serial]
async fn offline_mode_never_invokes_plugins_on_cache_miss() {
    let tmp = tempfile::tempdir().unwrap();
    let _env = EnvGuard::set(&[
        ("HF_HUB_OFFLINE", Some("1")),
        (
            "HF_HUB_CACHE",
            Some(tmp.path().join("hf").to_str().unwrap()),
        ),
        (
            "XDG_CACHE_HOME",
            Some(tmp.path().join("xdg").to_str().unwrap()),
        ),
        ("HOME", Some(tmp.path().to_str().unwrap())),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("offline.gguf".into(), b"bytes".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let describe_calls = state.lock().unwrap().describe_calls.clone();
    let manager = mock_plugin_manager("corp-src", state).await;
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into(), "corp-src".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    assert!(
        download_hf_repo_file_with_progress_label(
            "org/offline",
            None,
            "offline.gguf",
            "org/offline/offline.gguf",
            false,
        )
        .await
        .is_err()
    );
    assert!(
        fetch_repo_sibling_entries("org/offline", "main", None)
            .await
            .is_err()
    );
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);
    assert_eq!(describe_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
#[serial]
async fn notify_cached_only_hits_opted_in_sources_and_skips_token_auth_hf() {
    let tmp = tempfile::tempdir().unwrap();
    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let notify_calls = state.lock().unwrap().notify_calls.clone();
    let manager = mock_plugin_manager("seeder", state).await;
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    // 1. Plugin NOT in effective_sources -> never notified.
    {
        let _env = EnvGuard::set(&[
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_TOKEN_PATH", None),
            (
                "HF_HOME",
                Some(tmp.path().join("empty-hf").to_str().unwrap()),
            ),
            (
                "XDG_CACHE_HOME",
                Some(tmp.path().join("empty-xdg").to_str().unwrap()),
            ),
            ("HOME", Some(tmp.path().to_str().unwrap())),
        ]);
        notify_cached_hf_files_if_public(&["huggingface".into()], "org/public", None, &[]).await;
        assert_eq!(notify_calls.load(Ordering::SeqCst), 0);
    }

    // 2. HF_TOKEN set -> never notifies even if plugin is in effective_sources.
    {
        let _env = EnvGuard::set(&[
            ("HF_TOKEN", Some("hf_secret_token")),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_TOKEN_PATH", None),
            (
                "HF_HOME",
                Some(tmp.path().join("empty-hf").to_str().unwrap()),
            ),
            ("HOME", Some(tmp.path().to_str().unwrap())),
        ]);
        notify_cached_hf_files_if_public(
            &["huggingface".into(), "seeder".into()],
            "org/private",
            None,
            &[],
        )
        .await;
        assert_eq!(notify_calls.load(Ordering::SeqCst), 0);
    }

    // 3. Token file via HF_TOKEN_PATH or $HF_HOME/token -> never notifies!
    {
        let token_file = tmp.path().join("hf-token-file");
        std::fs::write(&token_file, "hf_file_secret\n").unwrap();
        let _env = EnvGuard::set(&[
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_TOKEN_PATH", Some(token_file.to_str().unwrap())),
            (
                "HF_HOME",
                Some(tmp.path().join("empty-hf").to_str().unwrap()),
            ),
            ("HOME", Some(tmp.path().to_str().unwrap())),
        ]);
        notify_cached_hf_files_if_public(
            &["huggingface".into(), "seeder".into()],
            "org/gated-via-file",
            None,
            &[],
        )
        .await;
        assert_eq!(notify_calls.load(Ordering::SeqCst), 0);
    }
    {
        let hf_home = tmp.path().join("hf-home-with-token");
        std::fs::create_dir_all(&hf_home).unwrap();
        std::fs::write(hf_home.join("token"), "hf_home_secret").unwrap();
        let _env = EnvGuard::set(&[
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_TOKEN_PATH", None),
            ("HF_HOME", Some(hf_home.to_str().unwrap())),
            ("HOME", Some(tmp.path().to_str().unwrap())),
        ]);
        notify_cached_hf_files_if_public(
            &["huggingface".into(), "seeder".into()],
            "org/gated-via-home",
            None,
            &[],
        )
        .await;
        assert_eq!(notify_calls.load(Ordering::SeqCst), 0);
    }

    // 4. No token anywhere and plugin opted in -> notified!
    {
        let _env = EnvGuard::set(&[
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_TOKEN_PATH", None),
            (
                "HF_HOME",
                Some(tmp.path().join("empty-hf").to_str().unwrap()),
            ),
            (
                "XDG_CACHE_HOME",
                Some(tmp.path().join("empty-xdg").to_str().unwrap()),
            ),
            ("HOME", Some(tmp.path().to_str().unwrap())),
        ]);
        notify_cached_hf_files_if_public(
            &["huggingface".into(), "seeder".into()],
            "org/public",
            None,
            &[],
        )
        .await;
        assert_eq!(notify_calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
#[serial]
async fn per_model_download_sources_keeps_private_repo_off_global_plugin() {
    let tmp = tempfile::tempdir().unwrap();
    let (hf_endpoint, _hf_hits, server) = spawn_fixed_status_http_server("404 Not Found").await;
    let _env = EnvGuard::set(&[
        ("HF_ENDPOINT", Some(&hf_endpoint)),
        (
            "HF_HUB_CACHE",
            Some(tmp.path().join("hf").to_str().unwrap()),
        ),
        (
            "XDG_CACHE_HOME",
            Some(tmp.path().join("xdg").to_str().unwrap()),
        ),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("secret-Q4_K_M.gguf".into(), b"bytes".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let describe_calls = state.lock().unwrap().describe_calls.clone();
    let manager = mock_plugin_manager("global-bt", state).await;

    // Global sources include `global-bt`, but per-model `org/secret:Q4_K_M` pins
    // `download_sources = ["huggingface"]`. Neither sibling listing nor download
    // (even with an HF URL as the progress label!) may call `global-bt`.
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into(), "global-bt".into()],
        BTreeMap::from([("org/secret:Q4_K_M".into(), vec!["huggingface".into()])]),
        None,
        Some(manager),
    );

    assert!(
        fetch_repo_sibling_entries("org/secret", "main", None)
            .await
            .is_err()
    );
    assert!(
        download_hf_repo_file_with_progress_label(
            "org/secret",
            None,
            "secret-Q4_K_M.gguf",
            "https://huggingface.co/org/secret/resolve/main/secret-Q4_K_M.gguf",
            false,
        )
        .await
        .is_err()
    );
    assert_eq!(describe_calls.load(Ordering::SeqCst), 0);
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);
    server.abort();
}

#[tokio::test]
#[serial]
async fn peer_originated_repo_and_direct_uri_loads_make_zero_plugin_calls() {
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    let tmp = tempfile::tempdir().unwrap();
    let (hf_endpoint, _hf_hits, server) = spawn_fixed_status_http_server("404 Not Found").await;
    let _env = EnvGuard::set(&[
        ("HF_ENDPOINT", Some(&hf_endpoint)),
        (
            "HF_HUB_CACHE",
            Some(tmp.path().join("hf").to_str().unwrap()),
        ),
        (
            "XDG_CACHE_HOME",
            Some(tmp.path().join("xdg").to_str().unwrap()),
        ),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("bogus.gguf".into(), b"payload".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let describe_calls = state.lock().unwrap().describe_calls.clone();
    let manager = mock_plugin_manager("corp-src", state).await;
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into(), "corp-src".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    // Direct URI refused on peer path.
    assert!(
        resolve_model_spec_for_peer(Path::new("s3://corp-bucket/bogus.gguf"))
            .await
            .is_err()
    );
    assert!(
        StageSourceFetch::Allowed
            .resolve_model_candidate("magnet:?xt=urn:btih:aabbccdd")
            .await
            .is_none()
    );
    // Repo-addressed peer load hitting 404 on HF must NOT fall back to plugin!
    assert!(
        StageSourceFetch::Allowed
            .resolve_model_candidate("org/bogus/bogus.gguf")
            .await
            .is_none()
    );
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);
    assert_eq!(describe_calls.load(Ordering::SeqCst), 0);
    server.abort();
}

#[tokio::test]
async fn cache_commit_fails_closed_on_commit_mismatch_extra_file_sha_and_escape() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let staging_base = tmp.path().join("mesh-cache");

    // 0. Windows colon path segment rejected.
    assert!(validate_relative_path("foo:bar.gguf").is_err());

    // 1. Pinned commit mismatch fails closed.
    {
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        std::fs::write(staging.path().join("a.gguf"), b"hello").unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(RepoCacheCommitRequest {
            hf_cache_dir: &hf_cache,
            repo: "org/model",
            requested_revision: Some(TEST_COMMIT),
            commit_revision: OTHER_COMMIT,
            dest_dir: staging.path(),
            fetched_files: &[ModelSourceFetchedFile {
                relative_path: "a.gguf".into(),
                staged_path: "a.gguf".into(),
                size_bytes: Some(5),
                sha256: Some(sha256_hex(b"hello")),
            }],
            expected_relative_files: &BTreeSet::from(["a.gguf".into()]),
            host_expected_sha256: &BTreeMap::new(),
            require_host_digests: false,
        })
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("does not match requested pinned commit"),
            "{err}"
        );
    }

    // 2. Unrequested extra file is rejected BEFORE committing anything.
    {
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        std::fs::write(staging.path().join("a.gguf"), b"hello").unwrap();
        std::fs::write(staging.path().join("config.json"), b"{}").unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(RepoCacheCommitRequest {
            hf_cache_dir: &hf_cache,
            repo: "org/extra",
            requested_revision: None,
            commit_revision: TEST_COMMIT,
            dest_dir: staging.path(),
            fetched_files: &[
                ModelSourceFetchedFile {
                    relative_path: "a.gguf".into(),
                    staged_path: "a.gguf".into(),
                    size_bytes: Some(5),
                    sha256: Some(sha256_hex(b"hello")),
                },
                ModelSourceFetchedFile {
                    relative_path: "config.json".into(),
                    staged_path: "config.json".into(),
                    size_bytes: Some(2),
                    sha256: Some(sha256_hex(b"{}")),
                },
            ],
            expected_relative_files: &BTreeSet::from(["a.gguf".into()]),
            host_expected_sha256: &BTreeMap::new(),
            require_host_digests: false,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("unrequested file"), "{err}");
        assert!(find_cached_hf_repo_file(&hf_cache, "org/extra", None, "a.gguf").is_none());
    }

    // 3. `require_host_digests = true` refuses plugin-supplied SHA-256.
    {
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        std::fs::write(staging.path().join("a.gguf"), b"hello").unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(RepoCacheCommitRequest {
            hf_cache_dir: &hf_cache,
            repo: "org/hostdigest",
            requested_revision: Some(TEST_COMMIT),
            commit_revision: TEST_COMMIT,
            dest_dir: staging.path(),
            fetched_files: &[ModelSourceFetchedFile {
                relative_path: "a.gguf".into(),
                staged_path: "a.gguf".into(),
                size_bytes: Some(5),
                sha256: Some(sha256_hex(b"hello")),
            }],
            expected_relative_files: &BTreeSet::from(["a.gguf".into()]),
            host_expected_sha256: &BTreeMap::new(),
            require_host_digests: true,
        })
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("host-authoritative SHA-256"),
            "{err}"
        );
    }

    // 4. Atomic rollback on shard-2 mismatch + staging cleanup.
    let staging_path = {
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        std::fs::write(staging.path().join("s1.gguf"), b"shard-one").unwrap();
        std::fs::write(staging.path().join("s2.gguf"), b"corrupted").unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(RepoCacheCommitRequest {
            hf_cache_dir: &hf_cache,
            repo: "org/atomic",
            requested_revision: None,
            commit_revision: TEST_COMMIT,
            dest_dir: staging.path(),
            fetched_files: &[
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
            expected_relative_files: &BTreeSet::from(["s1.gguf".into(), "s2.gguf".into()]),
            host_expected_sha256: &BTreeMap::new(),
            require_host_digests: false,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");
        assert!(find_cached_hf_repo_file(&hf_cache, "org/atomic", None, "s1.gguf").is_none());
        staging.path().to_path_buf()
    };
    assert!(!staging_path.exists());

    // 5. Staged symlink escaping dest_dir fails closed.
    #[cfg(unix)]
    {
        let secret = tmp.path().join("outside-secret.bin");
        std::fs::write(&secret, b"secret").unwrap();
        let staging = StagingDirGuard::create_under(&staging_base).unwrap();
        std::os::unix::fs::symlink(&secret, staging.path().join("escape.gguf")).unwrap();
        let err = commit_plugin_repo_files_to_hf_cache(RepoCacheCommitRequest {
            hf_cache_dir: &hf_cache,
            repo: "org/model",
            requested_revision: None,
            commit_revision: TEST_COMMIT,
            dest_dir: staging.path(),
            fetched_files: &[ModelSourceFetchedFile {
                relative_path: "escape.gguf".into(),
                staged_path: "escape.gguf".into(),
                size_bytes: Some(6),
                sha256: Some(sha256_hex(b"secret")),
            }],
            expected_relative_files: &BTreeSet::from(["escape.gguf".into()]),
            host_expected_sha256: &BTreeMap::new(),
            require_host_digests: false,
        })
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
async fn direct_uri_supports_s3_without_authority_collisions_and_replaces_atomically() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let uri_a = "s3://corp-bucket/models/llama-8b.gguf";
    let uri_b = "s3://corp-bucket/models/qwen-32b.gguf";
    let state = Arc::new(Mutex::new(MockModelSourceState {
        direct_uris: BTreeMap::from([
            (
                uri_a.into(),
                (
                    "etag-llama-8b".into(),
                    "llama-8b.gguf".into(),
                    b"llama-bytes".to_vec(),
                ),
            ),
            (
                uri_b.into(),
                (
                    "etag-qwen-32b".into(),
                    "qwen-32b.gguf".into(),
                    b"qwen-bytes".to_vec(),
                ),
            ),
        ]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let resolve_calls = state.lock().unwrap().resolve_calls.clone();
    let manager = mock_plugin_manager("corp-s3", state).await;

    // Not opted in -> refused!
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        assert!(resolve_model_spec(Path::new(uri_a)).await.is_err());
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);
    }

    // Opted in -> two different objects in the SAME S3 bucket resolve to
    // distinct cached files with zero collision!
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "corp-s3".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );
        let path_a = download_direct_uri_with_file(uri_a, None).await.unwrap();
        let path_b = download_direct_uri_with_file(uri_b, None).await.unwrap();
        assert_ne!(path_a, path_b);
        assert_eq!(std::fs::read(&path_a).unwrap(), b"llama-bytes");
        assert_eq!(std::fs::read(&path_b).unwrap(), b"qwen-bytes");
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);
        assert!(resolve_calls.load(Ordering::SeqCst) >= 2);

        // Re-fetching uri_b hits cache via plugin `resolve` without calling `fetch`.
        let path_b_cached = resolve_model_spec(Path::new(uri_b)).await.unwrap();
        assert_eq!(path_b_cached, path_b);
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);
    }

    // Overwriting an existing direct-URI file atomically replaces bytes too.
    let mesh_cache = xdg_cache.join("mesh-llm");
    let staging1 = StagingDirGuard::create_under(&mesh_cache).unwrap();
    std::fs::write(staging1.path().join("m.gguf"), b"old-bytes").unwrap();
    commit_plugin_direct_uri_files_to_cache(DirectUriCommitRequest {
        mesh_cache_dir: &mesh_cache,
        plugin_name: "corp-s3",
        content_id: "cid-overwrite",
        dest_dir: staging1.path(),
        fetched_files: &[ModelSourceFetchedFile {
            relative_path: "m.gguf".into(),
            staged_path: "m.gguf".into(),
            size_bytes: Some(9),
            sha256: Some(sha256_hex(b"old-bytes")),
        }],
        primary_relative_path: Some("m.gguf"),
        requested_selector: None,
    })
    .await
    .unwrap();

    let staging2 = StagingDirGuard::create_under(&mesh_cache).unwrap();
    std::fs::write(staging2.path().join("m.gguf"), b"new-bytes-v2").unwrap();
    commit_plugin_direct_uri_files_to_cache(DirectUriCommitRequest {
        mesh_cache_dir: &mesh_cache,
        plugin_name: "corp-s3",
        content_id: "cid-overwrite",
        dest_dir: staging2.path(),
        fetched_files: &[ModelSourceFetchedFile {
            relative_path: "m.gguf".into(),
            staged_path: "m.gguf".into(),
            size_bytes: Some(12),
            sha256: Some(sha256_hex(b"new-bytes-v2")),
        }],
        primary_relative_path: Some("m.gguf"),
        requested_selector: None,
    })
    .await
    .unwrap();

    let updated = lookup_cached_plugin_direct_uri(
        &mesh_cache,
        "corp-s3",
        "cid-overwrite",
        DirectUriCacheLookup::ExactPath("m.gguf"),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(&updated.primary_path).unwrap(),
        b"new-bytes-v2"
    );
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
        ("HF_HUB_OFFLINE", None),
    ]);

    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([
            ("config.json".into(), br#"{"arch":"demo"}"#.to_vec()),
            ("weights.safetensors".into(), b"weights".to_vec()),
        ]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-nas", state).await;
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into()],
        BTreeMap::from([("org/provider-model".into(), vec!["corp-nas".into()])]),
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
async fn search_annotates_availability_appends_private_hits_and_degrades() {
    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        search_hits: vec![ModelSourceSearchHit {
            model_ref: "acme/internal-70b:Q4_K_M".into(),
            name: Some("Acme Internal 70B".into()),
            description: Some("Private corporate fine-tune on NAS".into()),
            size_bytes: Some(42_000_000_000),
            revision: Some(TEST_COMMIT.into()),
            metadata: BTreeMap::from([("mount".into(), json!("/mnt/nas"))]),
        }],
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-nas", state.clone()).await;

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
        append_model_source_search_hits(&mut untouched, "acme", 10).await;
        assert!(untouched["results"][0].get("sources").is_none());
        assert_eq!(untouched["results"].as_array().unwrap().len(), 1);
    }

    // Active plugin annotates availability AND contributes private catalog hits.
    let mut annotated = json!({ "results": [{ "ref": "org/demo:Q4_K_M" }] });
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "corp-nas".into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        annotate_search_payload_with_model_sources(&mut annotated).await;
        append_model_source_search_hits(&mut annotated, "acme", 10).await;
        let source = &annotated["results"][0]["sources"]["corp-nas"];
        assert_eq!(source["listed"], true);
        assert_eq!(source["summary"], "mirrored on corp CDN");
        assert_eq!(source["metadata"]["region"], "us-east");

        let results = annotated["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[1]["ref"], "acme/internal-70b:Q4_K_M");
        assert_eq!(results[1]["source"], "corp-nas");
    }

    // Plugin error degrades cleanly.
    state.lock().unwrap().availability_fails = true;
    let mut degraded = json!({ "results": [{ "ref": "org/demo:Q4_K_M" }] });
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "corp-nas".into()],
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
async fn receipt_audit_enforces_option_a_trust_model_and_401_403_classification() {
    // 1. C1: skippy-receipt-audit reqwest error text for 401/403 is rejected from fallback.
    assert!(!should_fallback_audit_hf_error(&anyhow::anyhow!(
        "Hugging Face answered 401 Unauthorized for org/private"
    )));
    assert!(!should_fallback_audit_hf_error(&anyhow::anyhow!(
        "Hugging Face answered 403 Forbidden for org/gated"
    )));
    assert!(should_fallback_audit_hf_error(&anyhow::anyhow!(
        "Hugging Face answered 503 Service Unavailable for org/public"
    )));

    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        branch_contains_commit: Some(true),
        ..Default::default()
    }));
    let describe_calls = state.lock().unwrap().describe_calls.clone();
    let manager = mock_plugin_manager("corp-src", state.clone()).await;
    let hf_file = skippy_receipt_audit::claimed_file::HfFile {
        repo: "org/demo".into(),
        revision: TEST_COMMIT.into(),
        file: "demo.gguf".into(),
    };

    // 2. Option A: when "huggingface" IS in sources, branch checks NEVER fall
    // back to the plugin (even on 401, 403, or 503 from local HF_ENDPOINT).
    {
        let (hf_endpoint, _hits, server) = spawn_fixed_status_http_server("401 Unauthorized").await;
        let _env = EnvGuard::set(&[
            ("HF_ENDPOINT", Some(&hf_endpoint)),
            ("HF_HUB_OFFLINE", None),
        ]);
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "corp-src".into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        let file_clone = hf_file.clone();
        let res =
            tokio::task::spawn_blocking(move || check_on_branch_via_sources(&file_clone, "main"))
                .await
                .unwrap();
        assert!(res.is_err());
        assert_eq!(
            describe_calls.load(Ordering::SeqCst),
            0,
            "Option A: branch check must never trust plugin when huggingface is configured"
        );
        server.abort();
    }

    // 3. Explicit plugin-only mode (air-gapped private corp repo): plugin
    // `describe(branch)` is consulted and fails closed on false/None.
    {
        let _env = EnvGuard::set(&[("HF_HUB_OFFLINE", None)]);
        let _policy = set_download_policy_for_test(
            vec!["corp-src".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );
        let file_ok = hf_file.clone();
        tokio::task::spawn_blocking(move || check_on_branch_via_sources(&file_ok, "main"))
            .await
            .unwrap()
            .expect("branch_contains_commit = Some(true) must pass");

        state.lock().unwrap().branch_contains_commit = Some(false);
        let file_false = hf_file.clone();
        let err =
            tokio::task::spawn_blocking(move || check_on_branch_via_sources(&file_false, "main"))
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
}

#[tokio::test]
#[serial]
async fn read_range_returns_sparse_bytes_from_capable_plugin() {
    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("model.gguf".into(), b"0123456789abcdef".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-cdn", state).await;
    let _policy = set_download_policy_for_test(
        vec!["corp-cdn".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    let range = read_repo_range_via_plugin(
        "corp-cdn",
        crate::plugin::ModelSourceRangeRead {
            repo: "org/demo",
            revision: TEST_COMMIT,
            file: "model.gguf",
            offset: 4,
            length: 6,
        },
    )
    .await
    .unwrap();
    use base64::Engine as _;
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&range.data_base64)
        .unwrap();
    assert_eq!(decoded, b"456789");
    assert_eq!(range.total_size, Some(16));

    // Reject oversized range, non-opted-in plugin, and peer-originated scope.
    assert!(
        read_repo_range_via_plugin(
            "corp-cdn",
            crate::plugin::ModelSourceRangeRead {
                repo: "org/demo",
                revision: TEST_COMMIT,
                file: "model.gguf",
                offset: 0,
                length: 64 * 1024 * 1024,
            },
        )
        .await
        .is_err()
    );
    assert!(
        read_repo_range_via_plugin(
            "unconfigured-plugin",
            crate::plugin::ModelSourceRangeRead {
                repo: "org/demo",
                revision: TEST_COMMIT,
                file: "model.gguf",
                offset: 0,
                length: 4,
            },
        )
        .await
        .is_err()
    );
    assert!(
        crate::models::download_policy::with_peer_originated_download(read_repo_range_via_plugin(
            "corp-cdn",
            crate::plugin::ModelSourceRangeRead {
                repo: "org/demo",
                revision: TEST_COMMIT,
                file: "model.gguf",
                offset: 0,
                length: 4,
            },
        ))
        .await
        .is_err()
    );
}

#[tokio::test]
#[serial]
async fn require_host_digests_rejects_poisoned_cache_hit_and_refetches_verified() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let poisoned = b"cheap-fake-weights".to_vec();
    let authentic = b"real-hf-weights-gguf".to_vec();
    let authentic_sha = sha256_hex(&authentic);

    // Seed the canonical HF cache with poisoned bytes (simulating an earlier
    // unverified download under the same commit SHA).
    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("model.gguf".into(), poisoned.clone())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let manager = mock_plugin_manager("corp-src", state.clone()).await;
    let _policy = set_download_policy_for_test(
        vec!["corp-src".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );
    let sources = vec!["corp-src".to_string()];
    let _ = fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name: "corp-src",
        effective_sources: &sources,
        repo: "org/audited",
        revision: Some(TEST_COMMIT),
        requested_files: &["model.gguf".into()],
        host_expected_sha256: &BTreeMap::new(),
        require_host_digests: false,
        timeout: crate::plugin::model_source::MODEL_SOURCE_FETCH_TIMEOUT,
    })
    .await
    .unwrap();
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);

    // Swap plugin payload to authentic bytes and require the authoritative HF
    // digest: cache hit MUST NOT return poisoned bytes — it must re-fetch and
    // atomically overwrite the cached blob with the authentic bytes.
    state
        .lock()
        .unwrap()
        .repo_files
        .insert("model.gguf".into(), authentic.clone());
    let host_digests = BTreeMap::from([("model.gguf".into(), authentic_sha)]);
    let (verified_map, _) = fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name: "corp-src",
        effective_sources: &sources,
        repo: "org/audited",
        revision: Some(TEST_COMMIT),
        requested_files: &["model.gguf".into()],
        host_expected_sha256: &host_digests,
        require_host_digests: true,
        timeout: crate::plugin::model_source::MODEL_SOURCE_FETCH_TIMEOUT,
    })
    .await
    .unwrap();
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        std::fs::read(&verified_map.files["model.gguf"]).unwrap(),
        authentic
    );

    // Subsequent call with matching host digest now hits cache without re-fetching.
    let (cached_again, _) = fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name: "corp-src",
        effective_sources: &sources,
        repo: "org/audited",
        revision: Some(TEST_COMMIT),
        requested_files: &["model.gguf".into()],
        host_expected_sha256: &host_digests,
        require_host_digests: true,
        timeout: crate::plugin::model_source::MODEL_SOURCE_FETCH_TIMEOUT,
    })
    .await
    .unwrap();
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        std::fs::read(&cached_again.files["model.gguf"]).unwrap(),
        authentic
    );
}

#[tokio::test]
#[serial]
async fn oci_digest_direct_uri_caches_online_and_offline_and_enforces_selector() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let uri = "oci://registry.corp/ai/qwen3:latest";
    let oci_digest = format!("sha256:{}", "d".repeat(64));
    let state = Arc::new(Mutex::new(MockModelSourceState {
        direct_uris: BTreeMap::from([(
            uri.into(),
            (
                oci_digest,
                "qwen3-Q4_K_M.gguf".into(),
                b"oci-bytes".to_vec(),
            ),
        )]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let resolve_calls = state.lock().unwrap().resolve_calls.clone();
    let manager = mock_plugin_manager("corp-oci", state).await;
    let _policy = set_download_policy_for_test(
        vec!["corp-oci".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    // 1. Fresh fetch with OCI `sha256:...` content_id succeeds and records alias.
    let (first, _) = download_direct_uri_via_plugin(uri, None, None)
        .await
        .unwrap();
    assert_eq!(std::fs::read(&first.primary_path).unwrap(), b"oci-bytes");
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);

    // 2. Offline mode hits the cached OCI entry via the recorded URI alias
    //    without calling `resolve` or `fetch`!
    {
        let _offline = EnvGuard::set(&[("HF_HUB_OFFLINE", Some("1"))]);
        let before_resolve = resolve_calls.load(Ordering::SeqCst);
        let (offline_hit, _) = download_direct_uri_via_plugin(uri, None, None)
            .await
            .unwrap();
        assert_eq!(offline_hit.primary_path, first.primary_path);
        assert_eq!(resolve_calls.load(Ordering::SeqCst), before_resolve);
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);
    }

    // 3. Explicit selector matching no file fails closed even on fresh fetch.
    let uri_miss = "oci://registry.corp/ai/qwen3:latest";
    assert!(
        download_direct_uri_via_plugin(uri_miss, Some("Q8_0"), None)
            .await
            .is_err()
    );
}

#[tokio::test]
#[serial]
async fn case_insensitive_per_model_download_sources_and_offline_search_limits() {
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into(), "global-bt".into()],
        BTreeMap::from([("qwen3-8b-q4_k_m".into(), vec!["huggingface".into()])]),
        None,
        None,
    );
    assert_eq!(
        crate::models::download_policy::effective_sources_for_model(Some("Qwen3-8B-Q4_K_M")),
        vec!["huggingface".to_string()]
    );

    // Offline search skips plugin calls completely, and online search caps at `limit`.
    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-nas", state).await;
    let _policy2 = set_download_policy_for_test(
        vec!["corp-nas".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );
    {
        let _offline = EnvGuard::set(&[("HF_HUB_OFFLINE", Some("1"))]);
        let mut payload = serde_json::json!({ "results": [] });
        crate::models::search::append_model_source_search_hits(&mut payload, "qwen", 5).await;
        assert_eq!(payload["results"].as_array().unwrap().len(), 0);
    }
    {
        let _online = EnvGuard::set(&[("HF_HUB_OFFLINE", None)]);
        let mut payload = serde_json::json!({ "results": [{ "ref": "existing/model" }] });
        crate::models::search::append_model_source_search_hits(&mut payload, "qwen", 1).await;
        assert_eq!(payload["results"].as_array().unwrap().len(), 1);
    }
}

#[tokio::test]
#[serial]
async fn hf_layer_package_uri_passes_through_without_invoking_plugins() {
    let _policy =
        set_download_policy_for_test(vec!["huggingface".into()], BTreeMap::new(), None, None);
    let uri = "hf://owner/layer-package@main";
    let resolved = resolve_model_spec(Path::new(uri)).await.unwrap();
    assert_eq!(resolved, Path::new(uri));
    assert!(crate::models::download_policy::is_builtin_package_uri(uri));
    assert!(crate::models::download_policy::is_builtin_package_uri(
        "gguf://owner/pkg@main"
    ));
    assert!(!crate::models::download_policy::is_builtin_package_uri(
        "bt://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/model.gguf"
    ));
}

#[tokio::test]
#[serial]
async fn normal_plugin_download_prefers_host_hf_digests_over_plugin_describe() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let expected_bytes = b"canonical hf model weights";
    let expected_sha = sha256_hex(expected_bytes);
    let tree_body = serde_json::json!([
        {
            "type": "file",
            "oid": expected_sha,
            "path": "model-Q4_K_M.gguf",
            "size": expected_bytes.len(),
            "lfs": {
                "oid": expected_sha,
                "size": expected_bytes.len()
            }
        }
    ])
    .to_string();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hf_server = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let body = tree_body.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = socket.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });

    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_ENDPOINT", Some(&format!("http://{addr}"))),
        ("HF_HUB_OFFLINE", None),
    ]);

    // Plugin claims its own self-consistent digest for poisoned bytes, but HF
    // is in `effective_sources` and reachable — host MUST reject the mismatch!
    let poisoned_state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([(
            "model-Q4_K_M.gguf".into(),
            b"poisoned weights with self-signed digest".to_vec(),
        )]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("mirror", poisoned_state.clone()).await;
    let sources = vec!["mirror".to_string(), "huggingface".to_string()];
    let _policy =
        set_download_policy_for_test(sources.clone(), BTreeMap::new(), None, Some(manager));

    let err = fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name: "mirror",
        effective_sources: &sources,
        repo: "org/hf-checked",
        revision: Some(TEST_COMMIT),
        requested_files: &["model-Q4_K_M.gguf".into()],
        host_expected_sha256: &BTreeMap::new(),
        require_host_digests: false,
        timeout: Duration::from_secs(10),
    })
    .await
    .expect_err("plugin bytes disagreeing with reachable HF LFS SHA-256 must fail");
    assert!(
        format!("{err:#}").contains("SHA-256 mismatch"),
        "expected SHA-256 mismatch error, got: {err:#}"
    );

    // Once the plugin serves the canonical bytes matching HF's LFS SHA-256, it succeeds.
    poisoned_state
        .lock()
        .unwrap()
        .repo_files
        .insert("model-Q4_K_M.gguf".into(), expected_bytes.to_vec());
    let (committed, _) = fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name: "mirror",
        effective_sources: &sources,
        repo: "org/hf-checked",
        revision: Some(TEST_COMMIT),
        requested_files: &["model-Q4_K_M.gguf".into()],
        host_expected_sha256: &BTreeMap::new(),
        require_host_digests: false,
        timeout: Duration::from_secs(10),
    })
    .await
    .unwrap();
    assert_eq!(
        std::fs::read(&committed.files["model-Q4_K_M.gguf"]).unwrap(),
        expected_bytes
    );
    hf_server.abort();
}

#[tokio::test]
#[serial]
async fn fetch_rejects_commit_mismatch_against_describe_pin() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let wrong_commit = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("m.gguf".into(), b"bytes".to_vec())]),
        commit: TEST_COMMIT.into(),
        fetch_commit_override: Some(wrong_commit.into()),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-src", state).await;
    let sources = vec!["corp-src".to_string()];
    let _policy =
        set_download_policy_for_test(sources.clone(), BTreeMap::new(), None, Some(manager));

    // Caller passes `revision: None`; `describe` pins TEST_COMMIT, then `fetch`
    // returns `wrong_commit` -> host MUST reject before writing to cache!
    let err = fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name: "corp-src",
        effective_sources: &sources,
        repo: "org/pin-check",
        revision: None,
        requested_files: &["m.gguf".into()],
        host_expected_sha256: &BTreeMap::new(),
        require_host_digests: false,
        timeout: Duration::from_secs(10),
    })
    .await
    .expect_err("fetch returning a different commit than describe pin must fail");
    assert!(
        format!("{err:#}").contains("expected pinned commit"),
        "unexpected error: {err:#}"
    );
}

#[tokio::test]
#[serial]
async fn default_hf_config_never_invokes_plugins_and_ignores_unrelated_broken_plugins() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let config_path = tmp.path().join("config.toml");
    // Unrelated required plugin with no command and not installed on PATH.
    std::fs::write(
        &config_path,
        r#"
[[plugin]]
name = "unrelated-broken-plugin"
enabled = true
"#,
    )
    .unwrap();

    let model_bytes = b"default-hf-bytes";
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hf_server = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let n = socket.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");
                let is_head = first.starts_with("HEAD ");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nX-Repo-Commit: {TEST_COMMIT}\r\nETag: \"abc123\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    model_bytes.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                if !is_head {
                    let _ = socket.write_all(model_bytes).await;
                }
                let _ = socket.shutdown().await;
            });
        }
    });

    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_ENDPOINT", Some(&format!("http://{addr}"))),
        ("HF_HUB_OFFLINE", None),
    ]);

    // Default `["huggingface"]` policy with an active plugin registered MUST NOT
    // invoke the plugin at all.
    let state = Arc::new(Mutex::new(MockModelSourceState {
        repo_files: BTreeMap::from([("model.gguf".into(), b"plugin-bytes".to_vec())]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let describe_calls = state.lock().unwrap().describe_calls.clone();
    let manager = mock_plugin_manager("mirror", state).await;
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    let dl = download_hf_repo_file_with_progress_label(
        "org/default-hf",
        None,
        "model.gguf",
        "org/default-hf",
        false,
    )
    .await
    .unwrap();
    assert_eq!(std::fs::read(&dl.path).unwrap(), model_bytes);
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);
    assert_eq!(describe_calls.load(Ordering::SeqCst), 0);

    // Filtered plugin resolution for a non-matching provider list ignores the
    // unrelated broken plugin in config.toml.
    let rt_opts = crate::RuntimeOptions {
        config: Some(config_path),
        ..Default::default()
    };
    let resolved = crate::runtime::load_resolved_plugins_for_names(&rt_opts, &["mirror".into()])
        .expect("unrelated broken plugin must not block scoped download resolution");
    assert!(resolved.externals.is_empty());
    hf_server.abort();
}

#[tokio::test]
#[serial]
async fn direct_uri_offline_cache_works_without_manager_and_rejects_non_gguf() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let uri_gguf = "s3://corp/models/demo.gguf";
    let uri_alias = "s3://corp/models/demo-latest.gguf";
    let uri_safetensors = "s3://corp/models/demo.safetensors";
    let state = Arc::new(Mutex::new(MockModelSourceState {
        direct_uris: BTreeMap::from([
            (
                uri_gguf.into(),
                ("etag-shared-1".into(), "demo.gguf".into(), b"gguf".to_vec()),
            ),
            (
                uri_alias.into(),
                ("etag-shared-1".into(), "demo.gguf".into(), b"gguf".to_vec()),
            ),
            (
                uri_safetensors.into(),
                (
                    "etag-st-1".into(),
                    "model.safetensors".into(),
                    b"st".to_vec(),
                ),
            ),
        ]),
        commit: TEST_COMMIT.into(),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let manager = mock_plugin_manager("corp-s3", state).await;
    {
        let _policy = set_download_policy_for_test(
            vec!["corp-s3".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );
        // Fetch primary URI, then hit via equivalent URI (records alias on online hit!).
        let dl1 = download_direct_uri_with_file_details(uri_gguf, None)
            .await
            .unwrap();
        assert_eq!(dl1.paths.len(), 1);
        let dl2 = download_direct_uri_with_file_details(uri_alias, None)
            .await
            .unwrap();
        assert_eq!(dl2.path, dl1.path);
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);

        // Non-GGUF direct URI primary artifact is rejected with a clear error.
        let err = download_direct_uri_with_file_details(uri_safetensors, None)
            .await
            .err()
            .expect("non-gguf primary artifact must be rejected");
        assert!(format!("{err:#}").contains("unsupported primary model format"));
    }

    // Offline mode with NO active plugin manager (`None`) resolves the recorded
    // alias for `uri_alias` cleanly without waking any provider!
    {
        let _offline = EnvGuard::set(&[("HF_HUB_OFFLINE", Some("1"))]);
        let _policy =
            set_download_policy_for_test(vec!["corp-s3".into()], BTreeMap::new(), None, None);
        let (offline_hit, _) = download_direct_uri_via_plugin(uri_alias, None, None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&offline_hit.primary_path).unwrap(), b"gguf");
    }
}
