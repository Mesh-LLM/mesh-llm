use super::*;
use axum::{Json, Router, http::StatusCode, routing::any};
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const COMMIT: &str = "0123456789012345678901234567890123456789";
const BLOB: &str = "00fe";

/// A Hub with one model, `owner/model`, whose `model.gguf` it describes but never sends.
pub(in crate::models) struct Hub {
    pub(in crate::models) client: HFClient,
    cache: tempfile::TempDir,
    file_requests: Arc<AtomicUsize>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for Hub {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl Hub {
    pub(in crate::models) async fn start(size: u64) -> Self {
        let info = json!({ "id": "owner/model", "sha": COMMIT });
        let files = json!([{
            "type": "file", "path": "model.gguf", "size": size, "oid": "pointer",
            "lfs": { "oid": BLOB, "size": size, "pointerSize": 100 },
        }]);
        let file_requests = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&file_requests);
        let app = Router::new()
            .route(
                "/api/models/owner/model/revision/main",
                any(move || async move { Json(info) }),
            )
            .route(
                &format!("/api/models/owner/model/paths-info/{COMMIT}"),
                any(move || async move { Json(files) }),
            )
            .fallback(move || {
                count.fetch_add(1, Ordering::Relaxed);
                async { StatusCode::NOT_FOUND }
            });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let cache = tempfile::tempdir().unwrap();
        let client = HFClient::builder()
            .endpoint(endpoint)
            .token("")
            .client_builder(mesh_llm_system::local_http::local_http_client_builder)
            // As on a first start: the cache folder doesn't exist yet.
            .cache_dir(cache.path().join("hub"))
            .retry_max_attempts(1)
            .build()
            .unwrap();
        Self {
            client,
            cache,
            file_requests,
            server,
        }
    }

    pub(in crate::models) fn file_requests(&self) -> usize {
        self.file_requests.load(Ordering::Relaxed)
    }

    fn keep(&self, path: &str, bytes: &[u8]) {
        let path = self
            .cache
            .path()
            .join("hub/models--owner--model")
            .join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    async fn needed(&self) -> u64 {
        let missing = BTreeMap::from([(("owner/model", "main"), vec!["model.gguf".to_string()])]);
        bytes_to_fetch(&self.client, missing).await.unwrap()
    }
}

#[tokio::test]
async fn only_what_is_left_to_download_needs_room() {
    let hub = Hub::start(10).await;
    assert_eq!(hub.needed().await, 10);
    hub.keep(&format!("blobs/{BLOB}.incomplete"), b"0123");
    assert_eq!(hub.needed().await, 6);
    hub.keep(&format!("blobs/{BLOB}"), b"0123456789");
    assert_eq!(hub.needed().await, 0);
}

/// Without developer mode, Windows refuses the link from the snapshot to the blob, and the file
/// itself is in the snapshot. It needs no room.
#[tokio::test]
async fn a_cached_file_without_a_blob_needs_no_room() {
    let hub = Hub::start(1 << 60).await;
    hub.keep("refs/main", COMMIT.as_bytes());
    hub.keep(&format!("snapshots/{COMMIT}/model.gguf"), b"GGUF");
    for revision in ["main", COMMIT] {
        let wanted = [("owner/model", revision, "model.gguf")];
        ensure_room(&hub.client, "owner/model", wanted.into_iter())
            .await
            .unwrap();
    }
    // For a commit, the cache alone is enough.
    assert_eq!(hub.file_requests(), 0);
}

#[tokio::test]
async fn a_branch_that_moved_needs_room_for_its_new_file() {
    let hub = Hub::start(1 << 60).await;
    let before = "9876543210987654321098765432109876543210";
    hub.keep("refs/main", before.as_bytes());
    hub.keep(&format!("snapshots/{before}/model.gguf"), b"GGUF");
    let wanted = [("owner/model", "main", "model.gguf")];
    let error = ensure_room(&hub.client, "owner/model", wanted.into_iter())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("not enough disk space"));
}

#[tokio::test]
async fn a_download_the_hub_does_not_describe_goes_ahead() {
    let hub = Hub::start(1 << 60).await;
    let wanted = [("owner/other", "main", "model.gguf")];
    ensure_room(&hub.client, "owner/other", wanted.into_iter())
        .await
        .unwrap();
}

#[test]
fn the_refusal_says_how_much_is_missing() {
    let cache = Path::new("cache");
    assert!(ensure_fits("org/model", 5, 5, cache).is_ok());
    let error = ensure_fits("org/model", 17_600_000_000, 4_200_000_000, cache).unwrap_err();
    assert_eq!(
        error.to_string(),
        "not enough disk space to download org/model: it needs 17.6 GB and the disk holding cache has 4.2 GB free"
    );
}
