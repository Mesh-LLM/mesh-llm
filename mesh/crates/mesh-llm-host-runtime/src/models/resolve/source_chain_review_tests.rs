use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use mesh_llm_plugin::model_source::{
    ModelSourceAck, ModelSourceAvailability, ModelSourceDescription, ModelSourceFetchResult,
    ModelSourceFetchedFile, ModelSourceFileInfo, ModelSourceRangeResult, ModelSourceRequest,
    ModelSourceResponse, model_source,
};
use mesh_llm_plugin::models::AssetPlan;
use mesh_llm_plugin::{
    MeshVisibility, PluginError, PluginMetadata, PluginRuntime, SimplePlugin, plugin_manifest,
    plugin_server_info,
};
use serial_test::serial;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;

use super::download_model_ref_with_progress_details_direct;
use super::source_chain::{
    PluginRepoFetchOptions, fetch_repo_files_via_plugin, read_repo_range_via_plugin,
};
use super::source_chain_tests::{EnvGuard, MockModelSourceState, mock_plugin_manager};
use crate::RuntimeOptions;
use crate::models::download_policy::{
    set_download_policy_for_test, set_download_policy_with_options_for_test,
};
use crate::models::plugin_cache::{RepoCacheCommitRequest, commit_plugin_repo_files_to_hf_cache};
use crate::network::receipt_audit::claimed_models::{
    check_on_branch_and_open_claimed_file_via_sources, check_on_branch_via_sources,
};
use crate::plugin::model_assets::prepare_huggingface_for_test;
use crate::plugin::{
    BridgeFuture, ExternalPluginSpec, InProcessPluginRunner, InProcessPlugins, PluginHostMode,
    PluginManager, PluginRpcBridge, ResolvedPlugins, RpcResult, proto,
};
use crate::runtime::load_resolved_plugins_for_names;

const TEST_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const OTHER_COMMIT: &str = "fedcba9876543210fedcba9876543210fedcba98";

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Build a valid minimal GGUF v3 file with a `test.provider_tag` f64 metadata
/// entry so `skippy_receipts::weights::WeightFile` opens and distinguishes it.
fn minimal_gguf_bytes(provider_tag: f64) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes()); // version 3
    out.extend(0u64.to_le_bytes()); // tensor_count = 0
    out.extend(1u64.to_le_bytes()); // metadata_kv_count = 1
    let key = "test.provider_tag";
    out.extend((key.len() as u64).to_le_bytes());
    out.extend(key.as_bytes());
    out.extend(12u32.to_le_bytes()); // GGUF_TYPE_FLOAT64
    out.extend(provider_tag.to_le_bytes());
    let padded = out.len().div_ceil(32) * 32;
    out.resize(padded.max(64), 0);
    out
}

async fn spawn_counting_503_server() -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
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
            let response = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });
    (format!("http://{addr}"), hits, handle)
}

#[derive(Clone)]
struct MultiProviderState {
    commit: String,
    branch_contains_commit: Option<bool>,
    repo_files: BTreeMap<String, Vec<u8>>,
    describe_calls: Arc<AtomicUsize>,
    fetch_calls: Arc<AtomicUsize>,
    range_calls: Arc<AtomicUsize>,
    notify_calls: Arc<AtomicUsize>,
}

struct MultiProviderBridge {
    providers: BTreeMap<String, Arc<Mutex<MultiProviderState>>>,
}

impl PluginRpcBridge for MultiProviderBridge {
    fn handle_request(
        &self,
        plugin_name: String,
        method: String,
        params_json: String,
    ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
        let state = self.providers.get(&plugin_name).cloned();
        Box::pin(async move {
            assert_eq!(method, "model_source/invoke");
            let state = state.ok_or_else(|| proto::ErrorResponse {
                code: -32000,
                message: format!("unknown mock provider {plugin_name}"),
                data_json: String::new(),
            })?;
            let request: ModelSourceRequest = serde_json::from_str(&params_json).unwrap();
            let snap = state.lock().unwrap().clone();
            let response = match request {
                ModelSourceRequest::Availability { .. } => {
                    ModelSourceResponse::Availability(ModelSourceAvailability {
                        listed: true,
                        revision: Some(snap.commit.clone()),
                        ..Default::default()
                    })
                }
                ModelSourceRequest::Describe { .. } => {
                    snap.describe_calls.fetch_add(1, Ordering::SeqCst);
                    let files = snap
                        .repo_files
                        .iter()
                        .map(|(path, bytes)| ModelSourceFileInfo {
                            path: path.clone(),
                            size_bytes: Some(bytes.len() as u64),
                            sha256: Some(sha256_hex(bytes)),
                        })
                        .collect();
                    ModelSourceResponse::Describe(ModelSourceDescription {
                        revision: Some(snap.commit.clone()),
                        branch_contains_commit: snap.branch_contains_commit,
                        files,
                    })
                }
                ModelSourceRequest::Fetch(fetch) => {
                    snap.fetch_calls.fetch_add(1, Ordering::SeqCst);
                    let dest = PathBuf::from(&fetch.dest_dir);
                    let requested: Vec<String> = if fetch.expected_files.is_empty() {
                        fetch.file.into_iter().collect()
                    } else {
                        fetch.expected_files.into_iter().map(|f| f.path).collect()
                    };
                    let mut out_files = Vec::new();
                    let mut total_bytes = 0u64;
                    for rel in requested {
                        let Some(bytes) = snap.repo_files.get(&rel) else {
                            return Err(proto::ErrorResponse {
                                code: -32000,
                                message: format!("file {rel} missing in {plugin_name}"),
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
                            staged_path: rel,
                            size_bytes: Some(bytes.len() as u64),
                            sha256: Some(sha256_hex(bytes)),
                        });
                    }
                    ModelSourceResponse::Fetch(ModelSourceFetchResult {
                        revision: Some(snap.commit.clone()),
                        content_id: None,
                        primary_relative_path: None,
                        files: out_files,
                        total_bytes,
                        elapsed_ms: 5,
                    })
                }
                ModelSourceRequest::ReadRange {
                    file,
                    offset,
                    length,
                    ..
                } => {
                    snap.range_calls.fetch_add(1, Ordering::SeqCst);
                    let Some(bytes) = snap.repo_files.get(&file) else {
                        return Err(proto::ErrorResponse {
                            code: -32000,
                            message: format!("file {file} missing in {plugin_name}"),
                            data_json: String::new(),
                        });
                    };
                    let start = (offset as usize).min(bytes.len());
                    let end = start.saturating_add(length as usize).min(bytes.len());
                    use base64::Engine as _;
                    ModelSourceResponse::ReadRange(ModelSourceRangeResult {
                        data_base64: base64::engine::general_purpose::STANDARD
                            .encode(&bytes[start..end]),
                        total_size: Some(bytes.len() as u64),
                    })
                }
                ModelSourceRequest::NotifyCached { .. } => {
                    snap.notify_calls.fetch_add(1, Ordering::SeqCst);
                    ModelSourceResponse::NotifyCached(ModelSourceAck { accepted: true })
                }
                ModelSourceRequest::Cancel { .. } => {
                    ModelSourceResponse::Cancel(ModelSourceAck { accepted: true })
                }
                _ => {
                    return Err(proto::ErrorResponse {
                        code: -32601,
                        message: "unsupported mock op".into(),
                        data_json: String::new(),
                    });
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

async fn multi_provider_manager(
    entries: Vec<(&str, Arc<Mutex<MultiProviderState>>, bool)>,
) -> PluginManager {
    let names: Vec<&str> = entries.iter().map(|(name, _, _)| *name).collect();
    let providers: BTreeMap<String, Arc<Mutex<MultiProviderState>>> = entries
        .iter()
        .map(|(name, state, _)| ((*name).to_string(), state.clone()))
        .collect();
    let manager =
        PluginManager::for_test_bridge(&names, Arc::new(MultiProviderBridge { providers }));
    let mut manifests = BTreeMap::new();
    for (name, _, supports_range_read) in entries {
        manifests.insert(
            name.to_string(),
            plugin_manifest![
                model_source()
                    .supports_describe(true)
                    .supports_notify_cached(true)
                    .supports_range_read(supports_range_read)
            ],
        );
    }
    manager.set_test_manifests(manifests).await;
    manager
}

/// N1: When `org/demo:Q4_K_M` uses a mirror and `org/demo:Q8_0` uses Hugging
/// Face on the same repository, `download_model_ref_with_progress_details_direct`
/// must carry the Q4 model's selected sources through discovery, primary fetch,
/// and sidecars, making zero requests to `HF_ENDPOINT`.
#[tokio::test]
#[serial]
async fn per_model_mirror_quant_direct_download_makes_zero_huggingface_requests() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let (hf_endpoint, hf_hits, server_task) = spawn_counting_503_server().await;
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_ENDPOINT", Some(&hf_endpoint)),
        ("HF_HUB_OFFLINE", None),
        ("HF_TOKEN", None),
        ("HUGGING_FACE_HUB_TOKEN", None),
    ]);

    let q4_bytes = minimal_gguf_bytes(4.0);
    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        repo_files: BTreeMap::from([
            ("Demo-Q4_K_M.gguf".into(), q4_bytes.clone()),
            ("Demo-Q8_0.gguf".into(), minimal_gguf_bytes(8.0)),
        ]),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-mirror", state).await;

    let per_model = BTreeMap::from([
        ("org/demo:Q4_K_M".to_string(), vec!["corp-mirror".into()]),
        ("org/demo:Q8_0".to_string(), vec!["huggingface".into()]),
    ]);
    let _policy =
        set_download_policy_for_test(vec!["huggingface".into()], per_model, None, Some(manager));

    let downloaded =
        download_model_ref_with_progress_details_direct("org/demo:Q4_K_M", false, false)
            .await
            .expect("mirror-backed Q4 download should succeed without touching HF");
    assert_eq!(std::fs::read(&downloaded.path).unwrap(), q4_bytes);
    assert_eq!(
        hf_hits.load(Ordering::SeqCst),
        0,
        "Q4_K_M download configured for mirror-only must make zero requests to Hugging Face"
    );
    server_task.abort();
}

/// N2: A plugin-only audit must keep the branch-attesting provider, reject a
/// `describe` response whose commit revision differs from the claimed commit,
/// and verify every shard against the attesting provider's digests on cache
/// hits so another provider's cached bytes are never accepted.
#[tokio::test]
#[serial]
async fn plugin_only_audit_pins_branch_attesting_provider_and_verifies_cache_and_revision() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let audit_cache = tmp.path().join("audit-cache");
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let file_name = "Audit-Q4_K_M.gguf";
    let provider_a_bytes = minimal_gguf_bytes(11.0);
    let provider_b_bytes = minimal_gguf_bytes(22.0);

    // Pre-populate the shared local HF cache with provider-b's bytes under TEST_COMMIT.
    let staging_b = tmp.path().join("staging-b");
    std::fs::create_dir_all(&staging_b).unwrap();
    std::fs::write(staging_b.join(file_name), &provider_b_bytes).unwrap();
    commit_plugin_repo_files_to_hf_cache(RepoCacheCommitRequest {
        hf_cache_dir: &hf_cache,
        repo: "org/audit-model",
        requested_revision: Some("main"),
        commit_revision: TEST_COMMIT,
        expected_relative_files: &BTreeSet::from([file_name.to_string()]),
        dest_dir: &staging_b,
        fetched_files: &[ModelSourceFetchedFile {
            relative_path: file_name.into(),
            staged_path: file_name.into(),
            size_bytes: Some(provider_b_bytes.len() as u64),
            sha256: Some(sha256_hex(&provider_b_bytes)),
        }],
        host_expected_sha256: &BTreeMap::new(),
        require_host_digests: false,
    })
    .await
    .unwrap();

    let state_a = Arc::new(Mutex::new(MultiProviderState {
        commit: TEST_COMMIT.into(),
        branch_contains_commit: Some(true),
        repo_files: BTreeMap::from([(file_name.into(), provider_a_bytes.clone())]),
        describe_calls: Arc::new(AtomicUsize::new(0)),
        fetch_calls: Arc::new(AtomicUsize::new(0)),
        range_calls: Arc::new(AtomicUsize::new(0)),
        notify_calls: Arc::new(AtomicUsize::new(0)),
    }));
    let state_b = Arc::new(Mutex::new(MultiProviderState {
        commit: TEST_COMMIT.into(),
        branch_contains_commit: Some(true),
        repo_files: BTreeMap::from([(file_name.into(), provider_b_bytes)]),
        describe_calls: Arc::new(AtomicUsize::new(0)),
        fetch_calls: Arc::new(AtomicUsize::new(0)),
        range_calls: Arc::new(AtomicUsize::new(0)),
        notify_calls: Arc::new(AtomicUsize::new(0)),
    }));
    let manager = multi_provider_manager(vec![
        ("provider-a", state_a.clone(), true),
        ("provider-b", state_b.clone(), true),
    ])
    .await;
    let _policy = set_download_policy_for_test(
        vec!["provider-a".into(), "provider-b".into()],
        BTreeMap::new(),
        None,
        Some(manager),
    );

    let claimed_ref = skippy_receipt_audit::claimed_file::HfFile {
        repo: "org/audit-model".into(),
        revision: TEST_COMMIT.into(),
        file: file_name.into(),
    };

    // Run on a blocking thread just like the real audit worker does.
    let audit_cache_clone = audit_cache.clone();
    let claimed_ref_clone = claimed_ref.clone();
    let opened = tokio::task::spawn_blocking(move || {
        check_on_branch_and_open_claimed_file_via_sources(
            &claimed_ref_clone,
            "main",
            &audit_cache_clone,
        )
    })
    .await
    .unwrap()
    .expect("provider-a audit should succeed via sparse read instead of provider-b cache");

    // Provider-b's mismatched cache hit was rejected, provider-b was never called,
    // and provider-a's weights were opened sparsely (0 full fetches).
    assert_eq!(
        opened.weights.metadata_f64("test.provider_tag").unwrap(),
        11.0
    );
    assert_eq!(
        state_b
            .lock()
            .unwrap()
            .describe_calls
            .load(Ordering::SeqCst),
        0
    );
    assert_eq!(
        state_b.lock().unwrap().range_calls.load(Ordering::SeqCst),
        0
    );
    assert_eq!(
        state_b.lock().unwrap().fetch_calls.load(Ordering::SeqCst),
        0
    );
    assert_eq!(
        state_a.lock().unwrap().fetch_calls.load(Ordering::SeqCst),
        0
    );
    assert!(state_a.lock().unwrap().range_calls.load(Ordering::SeqCst) > 0);

    // If `describe` returns a different commit revision than the claimed commit,
    // branch verification must fail closed even when `branch_contains_commit == true`.
    state_a.lock().unwrap().commit = OTHER_COMMIT.into();
    state_b.lock().unwrap().commit = OTHER_COMMIT.into();
    let mismatched =
        tokio::task::spawn_blocking(move || check_on_branch_via_sources(&claimed_ref, "main"))
            .await
            .unwrap();
    let err = mismatched.expect_err("describe commit mismatch must fail closed");
    assert!(
        err.to_string().contains("described commit"),
        "unexpected error: {err:#}"
    );
}

/// N3: Ordinary cold plugin receipt audits use sparse `read_range` reads by
/// default (`fetch_calls == 0`), refuse full downloads when `read_range` is
/// unavailable and `allow_full_audit_downloads` is false, and only perform a
/// full verified download when `allow_full_audit_downloads = true`.
#[tokio::test]
#[serial]
async fn cold_plugin_audit_uses_sparse_reads_and_gates_full_downloads_behind_opt_in() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let audit_cache = tmp.path().join("audit-cache");
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let file_name = "SparseAudit.gguf";
    let gguf_bytes = minimal_gguf_bytes(33.0);
    let claimed_ref = skippy_receipt_audit::claimed_file::HfFile {
        repo: "org/sparse-model".into(),
        revision: TEST_COMMIT.into(),
        file: file_name.into(),
    };

    // 1. Plugin WITHOUT `supports_range_read` and default `allow_full_audit_downloads = false`
    //    must fail closed without issuing a full `fetch`.
    let no_range_state = Arc::new(Mutex::new(MultiProviderState {
        commit: TEST_COMMIT.into(),
        branch_contains_commit: Some(true),
        repo_files: BTreeMap::from([(file_name.into(), gguf_bytes.clone())]),
        describe_calls: Arc::new(AtomicUsize::new(0)),
        fetch_calls: Arc::new(AtomicUsize::new(0)),
        range_calls: Arc::new(AtomicUsize::new(0)),
        notify_calls: Arc::new(AtomicUsize::new(0)),
    }));
    let manager_no_range =
        multi_provider_manager(vec![("corp-nas", no_range_state.clone(), false)]).await;
    {
        let _policy = set_download_policy_with_options_for_test(
            vec!["corp-nas".into()],
            false,
            BTreeMap::new(),
            None,
            Some(manager_no_range.clone()),
        );
        let c_ref = claimed_ref.clone();
        let c_cache = audit_cache.clone();
        let err = tokio::task::spawn_blocking(move || {
            check_on_branch_and_open_claimed_file_via_sources(&c_ref, "main", &c_cache)
        })
        .await
        .unwrap()
        .err()
        .expect("cold audit without read_range must fail closed by default");
        assert!(
            err.to_string().contains("allow_full_audit_downloads"),
            "error should explain opt-in setting: {err:#}"
        );
        assert_eq!(
            no_range_state
                .lock()
                .unwrap()
                .fetch_calls
                .load(Ordering::SeqCst),
            0,
            "must not trigger a full fetch when allow_full_audit_downloads is false"
        );
    }

    // 2. Enabling `allow_full_audit_downloads = true` permits the full verified download.
    {
        let _policy = set_download_policy_with_options_for_test(
            vec!["corp-nas".into()],
            true,
            BTreeMap::new(),
            None,
            Some(manager_no_range),
        );
        let c_ref = claimed_ref.clone();
        let c_cache = audit_cache.clone();
        let opened = tokio::task::spawn_blocking(move || {
            check_on_branch_and_open_claimed_file_via_sources(&c_ref, "main", &c_cache)
        })
        .await
        .unwrap()
        .expect("opted-in full audit download should succeed");
        assert_eq!(
            opened.weights.metadata_f64("test.provider_tag").unwrap(),
            33.0
        );
        assert_eq!(
            no_range_state
                .lock()
                .unwrap()
                .fetch_calls
                .load(Ordering::SeqCst),
            1
        );
    }
}

/// N4: A model asset bundle populated in Run 1 by a private mirror must NOT
/// trigger `notify_cached` on an unrelated seeder plugin in Run 2 when Hugging
/// Face is listed first and hits the local cache anonymously.
#[tokio::test]
#[serial]
async fn private_mirror_cached_bundle_does_not_trigger_notify_cached_on_subsequent_hf_hit() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let empty_hf_home = tmp.path().join("empty-hf-home");
    std::fs::create_dir_all(&empty_hf_home).unwrap();
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("HF_HOME", Some(empty_hf_home.to_str().unwrap())),
        (
            "XDG_CACHE_HOME",
            Some(tmp.path().join("xdg").to_str().unwrap()),
        ),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
        ("HF_TOKEN", None),
        ("HUGGING_FACE_HUB_TOKEN", None),
        ("HF_TOKEN_PATH", None),
    ]);

    let private_state = Arc::new(Mutex::new(MultiProviderState {
        commit: TEST_COMMIT.into(),
        branch_contains_commit: Some(true),
        repo_files: BTreeMap::from([("config.json".into(), br#"{"private":true}"#.to_vec())]),
        describe_calls: Arc::new(AtomicUsize::new(0)),
        fetch_calls: Arc::new(AtomicUsize::new(0)),
        range_calls: Arc::new(AtomicUsize::new(0)),
        notify_calls: Arc::new(AtomicUsize::new(0)),
    }));
    let seeder_state = Arc::new(Mutex::new(MultiProviderState {
        commit: TEST_COMMIT.into(),
        branch_contains_commit: Some(true),
        repo_files: BTreeMap::new(),
        describe_calls: Arc::new(AtomicUsize::new(0)),
        fetch_calls: Arc::new(AtomicUsize::new(0)),
        range_calls: Arc::new(AtomicUsize::new(0)),
        notify_calls: Arc::new(AtomicUsize::new(0)),
    }));
    let manager = multi_provider_manager(vec![
        ("private-mirror", private_state.clone(), false),
        ("public-seeder", seeder_state.clone(), false),
    ])
    .await;

    let plan = AssetPlan {
        model: "corp/private-model".into(),
        repo: "corp/private-model".into(),
        revision: TEST_COMMIT.into(),
        files: vec!["config.json".into()],
    };

    // Run 1: populate the bundle via `private-mirror` only.
    {
        let _policy = set_download_policy_for_test(
            vec!["private-mirror".into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        let prepared = prepare_huggingface_for_test(&plan)
            .await
            .expect("private mirror should populate local HF cache");
        assert!(prepared.directory.join("config.json").is_file());
        assert_eq!(
            seeder_state
                .lock()
                .unwrap()
                .notify_calls
                .load(Ordering::SeqCst),
            0
        );
    }

    // Run 2: switch to `["huggingface", "public-seeder"]` with no HF token.
    // `prepare_huggingface_direct` serves the local cache hit and must NOT
    // notify `public-seeder` because no file was fetched from Hugging Face.
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "public-seeder".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );
        let prepared = prepare_huggingface_for_test(&plan)
            .await
            .expect("cached bundle should satisfy HF local-only lookup");
        assert!(prepared.directory.join("config.json").is_file());
        assert_eq!(
            seeder_state
                .lock()
                .unwrap()
                .notify_calls
                .load(Ordering::SeqCst),
            0,
            "local cache hit from an earlier private mirror must not notify unrelated seeders"
        );
    }
}

/// N6: A maximum 16 MiB `read_repo_range_via_plugin` call over the REAL framed
/// plugin transport (`MAX_FRAME_BYTES = 16 MiB`) must chunk cleanly below the
/// frame cap and complete alongside a concurrent `fetch_repo_files_via_plugin`
/// call on the same live plugin connection without tearing down the transport.
#[tokio::test]
#[serial]
async fn real_framed_plugin_transport_handles_max_16mib_range_read_alongside_concurrent_fetch() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    const MAX_READ: usize = 16 * 1024 * 1024;
    let big_blob: Arc<Vec<u8>> = Arc::new((0..MAX_READ).map(|i| (i % 251) as u8).collect());
    let fetch_bytes: Arc<Vec<u8>> =
        Arc::new(b"concurrent-fetch-payload-over-real-framing".to_vec());
    let chunk_calls = Arc::new(AtomicUsize::new(0));

    let plugin_name = "framed-source";
    let big_for_plugin = big_blob.clone();
    let fetch_for_plugin = fetch_bytes.clone();
    let chunk_calls_for_plugin = chunk_calls.clone();

    let runner: InProcessPluginRunner = Arc::new(move |stream| {
        let big = big_for_plugin.clone();
        let fetched = fetch_for_plugin.clone();
        let chunks = chunk_calls_for_plugin.clone();
        let plugin = SimplePlugin::new(
            PluginMetadata::new(
                plugin_name.to_string(),
                "0.1.0",
                plugin_server_info(
                    plugin_name,
                    "0.1.0",
                    "Framed Source",
                    "In-process real-transport model_source.v1 test plugin",
                    None::<String>,
                ),
            )
            .with_capabilities(vec!["model_source.v1".into()])
            .with_manifest(plugin_manifest![
                model_source()
                    .supports_describe(true)
                    .supports_range_read(true)
            ]),
        )
        .with_model_source(move |request, _ctx| {
            let big = big.clone();
            let fetched = fetched.clone();
            let chunks = chunks.clone();
            Box::pin(async move {
                match request {
                    ModelSourceRequest::ReadRange { offset, length, .. } => {
                        chunks.fetch_add(1, Ordering::SeqCst);
                        let start = (offset as usize).min(big.len());
                        let end = start.saturating_add(length as usize).min(big.len());
                        use base64::Engine as _;
                        Ok(ModelSourceResponse::ReadRange(ModelSourceRangeResult {
                            data_base64: base64::engine::general_purpose::STANDARD
                                .encode(&big[start..end]),
                            total_size: Some(big.len() as u64),
                        }))
                    }
                    ModelSourceRequest::Fetch(req) => {
                        // Brief yield so the concurrent 16 MiB range chunks interleave on the wire.
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        let dest = PathBuf::from(&req.dest_dir);
                        let rel = "small.gguf";
                        std::fs::write(dest.join(rel), fetched.as_slice())
                            .map_err(|e| PluginError::internal(e.to_string()))?;
                        Ok(ModelSourceResponse::Fetch(ModelSourceFetchResult {
                            revision: Some(TEST_COMMIT.into()),
                            content_id: None,
                            primary_relative_path: None,
                            files: vec![ModelSourceFetchedFile {
                                relative_path: rel.into(),
                                staged_path: rel.into(),
                                size_bytes: Some(fetched.len() as u64),
                                sha256: Some(sha256_hex(&fetched)),
                            }],
                            total_bytes: fetched.len() as u64,
                            elapsed_ms: 20,
                        }))
                    }
                    ModelSourceRequest::Describe { .. } => {
                        Ok(ModelSourceResponse::Describe(ModelSourceDescription {
                            revision: Some(TEST_COMMIT.into()),
                            branch_contains_commit: Some(true),
                            files: vec![ModelSourceFileInfo {
                                path: "small.gguf".into(),
                                size_bytes: Some(fetched.len() as u64),
                                sha256: Some(sha256_hex(&fetched)),
                            }],
                        }))
                    }
                    ModelSourceRequest::Cancel { .. } => {
                        Ok(ModelSourceResponse::Cancel(ModelSourceAck {
                            accepted: true,
                        }))
                    }
                    _ => Err(PluginError::method_not_found("unsupported")),
                }
            })
        });
        Box::pin(PluginRuntime::run_with_stream(plugin, stream))
    });

    let resolved = ResolvedPlugins {
        externals: vec![ExternalPluginSpec {
            operation_bindings: Vec::new(),
            openai_exchange_grant: None,
            name: plugin_name.into(),
            command: String::new(),
            args: Vec::new(),
            test_url: None,
            env: Default::default(),
            settings: Default::default(),
            startup: Default::default(),
            web_ui_enabled: None,
            web_ui_primary_tab: None,
            endpoint_models: None,
            installed_metadata: None,
        }],
        inactive: Vec::new(),
    };
    let (mesh_tx, mut mesh_rx) = mpsc::channel(16);
    let drain = tokio::spawn(async move { while mesh_rx.recv().await.is_some() {} });
    let manager = PluginManager::start_with_in_process(
        &resolved,
        PluginHostMode {
            mesh_visibility: MeshVisibility::Private,
        },
        mesh_tx,
        InProcessPlugins::default().with(plugin_name, runner),
    )
    .await
    .expect("in-process real-transport plugin should start");

    {
        let _policy = set_download_policy_for_test(
            vec![plugin_name.into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        let sources = vec![plugin_name.to_string()];
        let requested_files = vec!["small.gguf".to_string()];
        let empty_digests = BTreeMap::new();

        let (range_res, fetch_res) = tokio::join!(
            read_repo_range_via_plugin(
                plugin_name,
                crate::plugin::ModelSourceRangeRead {
                    repo: "org/framed",
                    revision: TEST_COMMIT,
                    file: "weights.gguf",
                    offset: 0,
                    length: MAX_READ as u64,
                },
            ),
            fetch_repo_files_via_plugin(PluginRepoFetchOptions {
                plugin_name,
                effective_sources: &sources,
                repo: "org/framed",
                revision: Some(TEST_COMMIT),
                requested_files: &requested_files,
                host_expected_sha256: &empty_digests,
                require_host_digests: false,
                timeout: std::time::Duration::from_secs(30),
            }),
        );

        let range = range_res.expect("16 MiB range read over real framing must succeed");
        use base64::Engine as _;
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(range.data_base64.as_bytes())
            .unwrap();
        assert_eq!(decoded.len(), MAX_READ);
        assert_eq!(decoded, *big_blob);
        assert_eq!(range.total_size, Some(MAX_READ as u64));
        assert!(
            chunk_calls.load(Ordering::SeqCst) >= 2,
            "16 MiB read must be split across multiple framed chunks"
        );

        let (committed, _) = fetch_res.expect("concurrent fetch on same connection must succeed");
        assert_eq!(
            std::fs::read(committed.files.get("small.gguf").unwrap()).unwrap(),
            *fetch_bytes
        );
    }

    manager.shutdown().await;
    drain.abort();
}

/// N8: `load_resolved_plugins_for_names` must scope managed-model validation to
/// the selected plugins so a valid managed model referencing an unrelated
/// local-command serving plugin does not block one-shot downloads.
#[test]
fn load_resolved_plugins_for_names_ignores_unrelated_local_command_serving_model() {
    let tmp = tempfile::tempdir().unwrap();
    let mirror_cmd = tmp.path().join("fake-mirror-bin");
    std::fs::write(&mirror_cmd, "#!/bin/sh\nexit 0\n").unwrap();
    let serving_cmd = tmp.path().join("fake-serving-bin");
    std::fs::write(&serving_cmd, "#!/bin/sh\nexit 0\n").unwrap();

    let config_path = tmp.path().join("config.toml");
    std::fs::write(
        &config_path,
        format!(
            r#"[downloads]
sources = ["corp-mirror"]

[[plugin]]
name = "corp-mirror"
command = "{}"

[[plugin]]
name = "local-serving"
command = "{}"

[[models]]
model = "custom-managed-model"
provider = "local-serving"
"#,
            mirror_cmd.display().to_string().replace('\\', "\\\\"),
            serving_cmd.display().to_string().replace('\\', "\\\\"),
        ),
    )
    .unwrap();

    let options = RuntimeOptions {
        config: Some(config_path),
        ..RuntimeOptions::default()
    };
    let resolved = load_resolved_plugins_for_names(&options, &["corp-mirror".to_string()])
        .expect("unrelated managed model using a local-command serving plugin must not block mirror resolution");
    assert_eq!(resolved.externals.len(), 1);
    assert_eq!(resolved.externals[0].name, "corp-mirror");
}

/// Virgile #1: `resolve_split_layer_package` must respect configured download
/// sources so a plugin-only or plugin-first policy does not bypass the plugin
/// chain with an `hf://...` layer-package substitution.
#[tokio::test]
#[serial]
async fn resolve_split_layer_package_respects_configured_download_sources() {
    use crate::models::remote_catalog::{
        CatalogCurated, CatalogEntry, CatalogPackage, CatalogSource, CatalogVariant,
        set_catalog_entries_for_test,
    };

    let mut variants = std::collections::HashMap::new();
    variants.insert(
        "Qwen3-235B-A22B-UD-Q4_K_XL".into(),
        CatalogVariant {
            source: CatalogSource {
                repo: "unsloth/Qwen3-235B-A22B-GGUF".into(),
                revision: Some("main".into()),
                file: Some("Qwen3-235B-A22B-UD-Q4_K_XL.gguf".into()),
            },
            curated: CatalogCurated {
                name: "Qwen3 235B A22B UD-Q4_K_XL".into(),
                size: None,
                description: None,
                draft: None,
                moe: None,
                extra_files: Vec::new(),
                mmproj: None,
            },
            packages: vec![CatalogPackage {
                package_type: "layer-package".into(),
                repo: "meshllm/Qwen3-235B-A22B-UD-Q4_K_XL-layers".into(),
                layer_count: Some(94),
                total_bytes: Some(42),
            }],
        },
    );
    let _catalog = set_catalog_entries_for_test(vec![CatalogEntry {
        schema_version: 1,
        source_repo: "unsloth/Qwen3-235B-A22B-GGUF".into(),
        variants,
    }]);

    let query = "unsloth/Qwen3-235B-A22B-GGUF:UD-Q4_K_XL";

    // Default Hugging Face primary resolves the cataloged layer package as before.
    {
        let _policy =
            set_download_policy_for_test(vec!["huggingface".into()], BTreeMap::new(), None, None);
        assert_eq!(
            crate::runtime::resolve_split_layer_package_for_test(
                query,
                std::path::Path::new(query)
            )
            .as_deref(),
            Some("hf://meshllm/Qwen3-235B-A22B-UD-Q4_K_XL-layers")
        );
    }

    // Plugin-only or plugin-first must NOT substitute `hf://...`.
    for sources in [
        vec!["corp-nas".to_string()],
        vec!["corp-nas".to_string(), "huggingface".to_string()],
    ] {
        let _policy = set_download_policy_for_test(sources, BTreeMap::new(), None, None);
        assert_eq!(
            crate::runtime::resolve_split_layer_package_for_test(
                query,
                std::path::Path::new(query)
            ),
            None
        );
        // Explicit `hf://...` refs still pass through directly.
        assert_eq!(
            crate::runtime::resolve_split_layer_package_for_test(
                "hf://meshllm/Qwen3-235B-A22B-UD-Q4_K_XL-layers",
                std::path::Path::new("hf://meshllm/Qwen3-235B-A22B-UD-Q4_K_XL-layers"),
            )
            .as_deref(),
            Some("hf://meshllm/Qwen3-235B-A22B-UD-Q4_K_XL-layers")
        );
    }
}

/// Virgile #2: Startup model resolution must carry the model's per-model
/// `download_sources` to its projector (`mmproj`) so `org/repo:Q4_K_M` on a
/// mirror with `org/repo:Q8_0` on HF resolves `mmproj` from the mirror too.
#[tokio::test]
#[serial]
async fn startup_model_resolution_carries_per_model_sources_to_mmproj() {
    let tmp = tempfile::tempdir().unwrap();
    let hf_cache = tmp.path().join("hf-cache");
    let xdg_cache = tmp.path().join("xdg-cache");
    let (hf_endpoint, hf_hits, server_task) = spawn_counting_503_server().await;
    let _env = EnvGuard::set(&[
        ("HF_HUB_CACHE", Some(hf_cache.to_str().unwrap())),
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_ENDPOINT", Some(&hf_endpoint)),
        ("HF_HUB_OFFLINE", None),
        ("HF_TOKEN", None),
        ("HUGGING_FACE_HUB_TOKEN", None),
    ]);

    fn startup_test_gguf_bytes(context_length: u32) -> Vec<u8> {
        fn push_string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        fn push_string_kv(bytes: &mut Vec<u8>, key: &str, value: &str) {
            push_string(bytes, key);
            bytes.extend_from_slice(&8_u32.to_le_bytes());
            push_string(bytes, value);
        }
        fn push_u32_kv(bytes: &mut Vec<u8>, key: &str, value: u32) {
            push_string(bytes, key);
            bytes.extend_from_slice(&4_u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&0_i64.to_le_bytes());
        bytes.extend_from_slice(&8_i64.to_le_bytes());
        push_string_kv(&mut bytes, "general.architecture", "llama");
        push_string_kv(&mut bytes, "tokenizer.ggml.model", "gpt2");
        push_u32_kv(&mut bytes, "llama.context_length", context_length);
        push_u32_kv(&mut bytes, "llama.embedding_length", 4096);
        push_u32_kv(&mut bytes, "llama.block_count", 24);
        push_u32_kv(&mut bytes, "llama.attention.head_count", 32);
        push_u32_kv(&mut bytes, "llama.attention.head_count_kv", 8);
        push_u32_kv(&mut bytes, "llama.attention.key_length", 128);
        bytes
    }

    let q4_bytes = startup_test_gguf_bytes(4096);
    let mmproj_bytes = startup_test_gguf_bytes(2048);
    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        repo_files: BTreeMap::from([
            ("Demo-Q4_K_M.gguf".into(), q4_bytes.clone()),
            ("Demo-Q8_0.gguf".into(), startup_test_gguf_bytes(8192)),
            ("mmproj-F16.gguf".into(), mmproj_bytes.clone()),
        ]),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-mirror", state).await;

    let per_model = BTreeMap::from([
        ("org/demo:Q4_K_M".to_string(), vec!["corp-mirror".into()]),
        ("org/demo:Q8_0".to_string(), vec!["huggingface".into()]),
    ]);
    let _policy =
        set_download_policy_for_test(vec!["huggingface".into()], per_model, None, Some(manager));

    let (model_path, mmproj_path) = crate::runtime::resolve_startup_model_with_mmproj_for_test(
        "org/demo:Q4_K_M",
        PathBuf::from("org/demo:Q4_K_M"),
        Some(PathBuf::from("org/demo/mmproj-F16.gguf")),
    )
    .await
    .expect("startup resolution for mirror-backed Q4 model and mmproj should succeed");

    assert_eq!(std::fs::read(&model_path).unwrap(), q4_bytes);
    assert_eq!(
        std::fs::read(mmproj_path.expect("mmproj resolved")).unwrap(),
        mmproj_bytes
    );
    assert_eq!(
        hf_hits.load(Ordering::SeqCst),
        0,
        "startup model and mmproj on mirror-only per-model policy must make zero HF requests"
    );
    server_task.abort();
}

/// Virgile #4: Private plugin search hits must still appear on common queries
/// even when Hugging Face already filled all `limit` result slots.
#[tokio::test]
#[serial]
async fn private_search_hits_surface_even_when_huggingface_fills_limit() {
    use mesh_llm_plugin::model_source::ModelSourceSearchHit;

    let _env = EnvGuard::set(&[("HF_HUB_OFFLINE", None)]);
    let state = Arc::new(Mutex::new(MockModelSourceState {
        commit: TEST_COMMIT.into(),
        search_hits: (1..=3)
            .map(|i| ModelSourceSearchHit {
                model_ref: format!("corp/private-llama-{i}:Q4_K_M"),
                name: Some(format!("Private Llama {i}")),
                description: Some("Internal NAS model".into()),
                size_bytes: Some(1_000_000),
                revision: Some(TEST_COMMIT.into()),
                metadata: BTreeMap::new(),
            })
            .collect(),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-nas", state).await;

    let make_hf_payload = || {
        let items: Vec<serde_json::Value> = (1..=20)
            .map(|i| serde_json::json!({ "ref": format!("hf-org/llama-{i}"), "source": "huggingface" }))
            .collect();
        serde_json::json!({ "results": items })
    };

    // HF-first (`["huggingface", "corp-nas"]`): all 3 private hits surface within limit=20.
    {
        let _policy = set_download_policy_for_test(
            vec!["huggingface".into(), "corp-nas".into()],
            BTreeMap::new(),
            None,
            Some(manager.clone()),
        );
        let mut payload = make_hf_payload();
        crate::models::append_model_source_search_hits(&mut payload, "llama", 20).await;
        let results = payload["results"].as_array().unwrap();
        assert_eq!(results.len(), 20);
        let private_count = results
            .iter()
            .filter(|item| item["source"] == "corp-nas")
            .count();
        assert_eq!(private_count, 3);
        assert_eq!(results[0]["source"], "huggingface");
    }

    // Plugin-first (`["corp-nas", "huggingface"]`): private hits appear first within limit=20.
    {
        let _policy = set_download_policy_for_test(
            vec!["corp-nas".into(), "huggingface".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );
        let mut payload = make_hf_payload();
        crate::models::append_model_source_search_hits(&mut payload, "llama", 20).await;
        let results = payload["results"].as_array().unwrap();
        assert_eq!(results.len(), 20);
        assert_eq!(results[0]["source"], "corp-nas");
        assert_eq!(results[1]["source"], "corp-nas");
        assert_eq!(results[2]["source"], "corp-nas");
        assert_eq!(results[3]["source"], "huggingface");
    }
}
