//! A local Hugging Face endpoint with an MTP companion, for tests that start a
//! model whose config names one.

use crate::models::resolve::source_chain_tests::EnvGuard;
use axum::body::Body;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use futures_util::{StreamExt, stream};
use mesh_llm_events::{OutputEvent, OutputSink, clear_output_sink, set_output_sink};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(crate) const MODEL: &str = "owner/target-GGUF:Q4_K_M";
/// The companion that the repository listing shows.
pub(crate) const LISTED: &str = "mtp-target-Q8_0.gguf";
/// A name that the Hub doesn't have.
pub(crate) const UNKNOWN: &str = "mtp-unknown-Q8_0.gguf";
const COMMIT: &str = "0123456789012345678901234567890123456789";

/// The GGUF header of a 24-block model, or of the MTP companion made for it.
pub(crate) fn gguf(companion: bool) -> Vec<u8> {
    gguf_of("llama", companion)
}

pub(crate) fn gguf_of(architecture: &str, companion: bool) -> Vec<u8> {
    let string = |value: &str| [&(value.len() as u64).to_le_bytes(), value.as_bytes()].concat();
    let values = [
        ("context_length", 8192),
        ("embedding_length", 4096),
        ("block_count", 24 + u32::from(companion)),
        ("attention.head_count", 32),
    ]
    .into_iter()
    .chain(companion.then_some(("nextn_predict_layers", 1)))
    .collect::<Vec<_>>();
    let tensor = if companion {
        "blk.24.nextn.eh_proj.weight"
    } else {
        "blk.0.attn_norm.weight"
    };
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend((1 + values.len() as u64).to_le_bytes());
    bytes.extend(string("general.architecture"));
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(string(architecture));
    for (key, value) in values {
        bytes.extend(string(&format!("{architecture}.{key}")));
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend(string(tensor));
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes
}

/// What the user sees of a load.
#[derive(Default)]
struct RecordingSink(Mutex<Vec<OutputEvent>>);

impl OutputSink for RecordingSink {
    fn emit_event(&self, event: OutputEvent) -> std::io::Result<()> {
        self.0.lock().unwrap().push(event);
        Ok(())
    }
}

/// A local Hugging Face endpoint that serves the companion under any
/// `.gguf` name and lists it as [`LISTED`], and an empty cache for it.
pub(crate) struct Hub {
    cache: tempfile::TempDir,
    requests: Arc<Mutex<Vec<String>>>,
    stalls: Arc<AtomicBool>,
    events: Arc<RecordingSink>,
    _env: EnvGuard,
    _policy: crate::models::download_policy::TestDownloadPolicyGuard,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for Hub {
    fn drop(&mut self) {
        self.server.abort();
        clear_output_sink();
    }
}

impl Hub {
    pub(crate) async fn start(offline: Option<&str>) -> Self {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = requests.clone();
        let stalls = Arc::new(AtomicBool::new(false));
        let stalled = stalls.clone();
        let serve = move |method: Method, uri: Uri, request: HeaderMap| async move {
            let range = request.get("range").map(|range| range.to_str().unwrap());
            let request = format!("{} {}", uri.path(), range.unwrap_or_default());
            seen.lock().unwrap().push(request.trim_end().to_string());
            let mut headers = HeaderMap::new();
            if uri.path().starts_with("/api/models/owner/companion-GGUF") {
                headers.insert("content-type", "application/json".parse().unwrap());
                let listing = serde_json::json!({
                    "id": "owner/companion-GGUF",
                    "sha": COMMIT,
                    "siblings": [{"rfilename": LISTED, "size": gguf(true).len()}],
                });
                return Ok((StatusCode::OK, headers, Body::from(listing.to_string())));
            }
            if !uri.path().ends_with(".gguf") || uri.path().ends_with(UNKNOWN) {
                return Err(StatusCode::NOT_FOUND);
            }
            // The cache, and the client's lock on it, go by the etag.
            let name = uri.path().rsplit('/').next().unwrap();
            headers.insert("etag", format!("\"{name}-blob\"").parse().unwrap());
            headers.insert("x-repo-commit", COMMIT.parse().unwrap());
            let file = gguf(true);
            let start = range.and_then(|range| range.strip_prefix("bytes=")?.strip_suffix('-'));
            let start = start.map_or(0, |start| start.parse::<usize>().unwrap());
            headers.insert("content-length", (file.len() - start).into());
            let status = if range.is_some() {
                let range = format!("bytes {start}-{}/{}", file.len() - 1, file.len());
                headers.insert("content-range", range.parse().unwrap());
                StatusCode::PARTIAL_CONTENT
            } else {
                StatusCode::OK
            };
            let body = if method == Method::GET && stalled.load(Ordering::SeqCst) {
                let half = std::io::Result::Ok(file[start..file.len() / 2].to_vec());
                Body::from_stream(stream::iter([half]).chain(stream::pending()))
            } else {
                Body::from(file[start..].to_vec())
            };
            Ok((status, headers, body))
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let app = axum::Router::new().fallback(serve);
            axum::serve(listener, app).await.unwrap();
        });
        let cache = tempfile::tempdir().unwrap();
        let root = cache.path().to_str().unwrap();
        let env = EnvGuard::set(&[
            ("MESH_LLM_TEST_USAGE_ROOT", Some(root)),
            ("HF_ENDPOINT", Some(&endpoint)),
            ("HF_HOME", Some(root)),
            ("HF_HUB_CACHE", Some(&format!("{root}/hub"))),
            ("HF_XET_CACHE", Some(&format!("{root}/xet"))),
            ("XDG_CACHE_HOME", Some(&format!("{root}/xdg"))),
            ("HOME", Some(root)),
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_HUB_OFFLINE", offline),
        ]);
        assert_eq!(
            crate::models::model_usage_cache_dir(),
            cache.path().join("model-usage")
        );
        let policy = crate::models::download_policy::set_download_policy_for_test(
            vec!["huggingface".into()],
            BTreeMap::new(),
            None,
            None,
        );
        let events = Arc::new(RecordingSink::default());
        set_output_sink(events.clone());
        Self {
            cache,
            requests,
            stalls,
            events,
            _env: env,
            _policy: policy,
            server,
        }
    }

    /// The model the companion is for, outside the cache.
    pub(crate) fn write_target(&self) -> PathBuf {
        let target = self.cache.path().join("target.gguf");
        std::fs::write(&target, gguf(false)).unwrap();
        target
    }

    fn companion_repo(&self) -> PathBuf {
        self.cache.path().join("hub/models--owner--companion-GGUF")
    }

    /// Where the cache holds the companion that [`companion_config`] names `file`.
    pub(crate) fn companion_path(&self, file: &str) -> PathBuf {
        self.companion_repo()
            .join("snapshots")
            .join(COMMIT)
            .join(file)
    }

    /// The Hub client's lock on the companion that [`companion_config`] names `file`.
    pub(crate) fn companion_lock(&self, file: &str) -> PathBuf {
        let locks = "hub/.locks/models--owner--companion-GGUF";
        self.cache.path().join(format!("{locks}/{file}-blob.lock"))
    }

    /// Whether downloads stop halfway, with the connection still open.
    pub(crate) fn stall(&self, stalls: bool) {
        self.stalls.store(stalls, Ordering::SeqCst);
    }

    /// Waits until half of `file` arrived. The bound only ends a failed test.
    pub(crate) async fn half_arrived(&self, file: &str) {
        let blob = format!("blobs/{file}-blob.incomplete");
        let partial = self.companion_repo().join(blob);
        let half = gguf(true).len() as u64 / 2;
        let arrived = async {
            while std::fs::metadata(&partial).map_or(0, |partial| partial.len()) < half {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let arrived = tokio::time::timeout(Duration::from_secs(60), arrived).await;
        assert!(arrived.is_ok(), "hub saw {:?}", self.requests());
    }

    pub(crate) fn has_companion(&self, file: &str) -> bool {
        self.companion_path(file).is_file()
    }

    /// Waits until the companion is cached. The bound only ends a failed test.
    pub(crate) async fn companion_downloaded(&self, file: &str) {
        let downloaded = async {
            while !self.has_companion(file) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let downloaded = tokio::time::timeout(Duration::from_secs(60), downloaded).await;
        assert!(downloaded.is_ok(), "hub saw {:?}", self.requests());
    }

    pub(crate) fn requests(&self) -> Vec<String> {
        std::mem::take(&mut self.requests.lock().unwrap())
    }

    /// Waits until the user sees `message`. The bound only ends a failed test.
    pub(crate) async fn said(&self, message: &str) {
        let said = async {
            while !self.messages().contains(message) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let said = tokio::time::timeout(Duration::from_secs(60), said).await;
        assert!(said.is_ok(), "{message}: {}", self.messages());
    }

    pub(crate) fn messages(&self) -> String {
        format!("{:?}", self.events.0.lock().unwrap())
    }
}

/// The model has no MTP blocks, so with `strategy = "mtp"` it needs the
/// companion to load.
pub(crate) fn companion_config(strategy: &str, file: &str) -> mesh_llm_config::MeshConfig {
    toml::from_str(&format!(
        r#"
[[models]]
model = "{MODEL}"

[models.speculative]
strategy = "{strategy}"
draft_hf_repo = "owner/companion-GGUF"
draft_hf_file = "{file}"
"#
    ))
    .unwrap()
}
