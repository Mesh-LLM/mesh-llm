//! A local Hugging Face endpoint with an MTP companion, for tests that start a
//! model whose config names one.

use crate::models::resolve::source_chain_tests::EnvGuard;
use axum::http::{HeaderMap, Uri};
use mesh_llm_events::{OutputEvent, OutputSink, clear_output_sink, set_output_sink};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(crate) const MODEL: &str = "owner/target-GGUF:Q4_K_M";
/// The companion that the repository listing shows.
pub(crate) const LISTED: &str = "mtp-target-Q8_0.gguf";
const COMMIT: &str = "0123456789012345678901234567890123456789";

/// The GGUF header of a 24-block model, or of the MTP companion made for it.
pub(crate) fn gguf(companion: bool) -> Vec<u8> {
    let string = |value: &str| [&(value.len() as u64).to_le_bytes(), value.as_bytes()].concat();
    let values = [
        ("llama.context_length", 8192),
        ("llama.embedding_length", 4096),
        ("llama.block_count", 24 + u32::from(companion)),
        ("llama.attention.head_count", 32),
    ]
    .into_iter()
    .chain(companion.then_some(("llama.nextn_predict_layers", 1)))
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
    bytes.extend(string("llama"));
    for (key, value) in values {
        bytes.extend(string(key));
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
        let serve = move |uri: Uri| async move {
            seen.lock().unwrap().push(uri.path().to_string());
            let mut headers = HeaderMap::new();
            if uri.path().starts_with("/api/models/owner/companion-GGUF") {
                headers.insert("content-type", "application/json".parse().unwrap());
                let listing = serde_json::json!({
                    "id": "owner/companion-GGUF",
                    "sha": COMMIT,
                    "siblings": [{"rfilename": LISTED, "size": gguf(true).len()}],
                });
                return Ok((headers, listing.to_string().into_bytes()));
            }
            if !uri.path().ends_with(".gguf") {
                return Err(axum::http::StatusCode::NOT_FOUND);
            }
            // The cache, and the client's lock on it, go by the etag.
            let name = uri.path().rsplit('/').next().unwrap();
            headers.insert("etag", format!("\"{name}-blob\"").parse().unwrap());
            headers.insert("x-repo-commit", COMMIT.parse().unwrap());
            Ok((headers, gguf(true)))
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

    /// Where the cache holds the companion that [`companion_config`] names `file`.
    fn companion_path(&self, file: &str) -> PathBuf {
        self.cache
            .path()
            .join("hub/models--owner--companion-GGUF/snapshots")
            .join(COMMIT)
            .join(file)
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
