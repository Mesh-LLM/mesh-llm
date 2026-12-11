use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use mesh_llm_torrent::cache::{
    commit_to_bt_cache, commit_to_hf_cache, file_sha256_hex, lookup_cached_bt_files,
};
use mesh_llm_torrent::index::direct::candidate_from_torrent_bytes;
use mesh_llm_torrent::index::json_index::GenericJsonTorrentIndex;
use mesh_llm_torrent::index::pirateface::PirateFaceIndex;
use mesh_llm_torrent::types::MAX_INDEX_JSON_BYTES;
use mesh_llm_torrent::{
    IndexRegistry, TorrentCandidate, TorrentDownloadOptions, TorrentIndex, TorrentRef,
    download_torrent_files,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Spawn a tiny offline loopback HTTP server serving fixed `(path, status, content_type, body)` routes.
async fn spawn_mock_http(
    routes: Vec<(String, &'static str, String, Vec<u8>)>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let routes = Arc::new(routes);
    let handle = tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let routes = Arc::clone(&routes);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 4096];
                let Ok(n) = socket.read(&mut buf).await else {
                    return;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/");
                if let Some((_, status, content_type, body)) =
                    routes.iter().find(|(route, _, _, _)| route == path)
                {
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = socket.write_all(head.as_bytes()).await;
                    let _ = socket.write_all(body).await;
                } else {
                    let _ = socket
                        .write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        )
                        .await;
                }
            });
        }
    });
    (addr, handle)
}

#[tokio::test]
async fn loopback_selective_file_download_via_json_and_pirateface_indexes() {
    let root = tempfile::tempdir().unwrap();
    let seed_dir = root.path().join("seed-repo");
    std::fs::create_dir_all(&seed_dir).unwrap();

    let wanted_bytes = vec![0x42u8; 256 * 1024];
    let skipped_bytes = vec![0x99u8; 256 * 1024];
    let wanted_path = seed_dir.join("Demo-Q4_K_M.gguf");
    let skipped_path = seed_dir.join("Demo-Q8_0.gguf");
    std::fs::write(&wanted_path, &wanted_bytes).unwrap();
    std::fs::write(&skipped_path, &skipped_bytes).unwrap();
    let wanted_sha = file_sha256_hex(&wanted_path).unwrap();
    let skipped_sha = file_sha256_hex(&skipped_path).unwrap();

    let spawner = librqbit::spawn_utils::BlockingSpawner::new(1);
    let created = librqbit::create_torrent(
        &seed_dir,
        librqbit::CreateTorrentOptions {
            name: Some("demo-repo"),
            piece_length: Some(32 * 1024),
            trackers: Vec::new(),
        },
        &spawner,
    )
    .await
    .unwrap();
    let torrent_bytes = created.as_bytes().unwrap().to_vec();
    let infohash = hex::encode(created.info_hash().0);

    let seeder = librqbit::Session::new_with_opts(
        root.path().to_path_buf(),
        librqbit::SessionOptions {
            dht: None,
            disable_trackers: true,
            disable_local_service_discovery: true,
            fastresume: false,
            persistence: None,
            listen: Some(librqbit::ListenerOptions {
                mode: librqbit::ListenerMode::TcpOnly,
                listen_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                ipv4_only: true,
                enable_upnp_port_forwarding: false,
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let seeder_addr = seeder.listen_addr().expect("seeder listening");
    let seed_handle = seeder
        .add_torrent(
            librqbit::AddTorrent::from_bytes(torrent_bytes.clone()),
            Some(librqbit::AddTorrentOptions {
                overwrite: true,
                output_folder: Some(seed_dir.to_string_lossy().into_owned()),
                disable_trackers: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .into_handle()
        .unwrap();
    seed_handle.wait_until_completed().await.unwrap();

    let revision = "a6adef130ffb23ddaf1a62fec9dced968c9bc482";
    let pf_json = serde_json::json!({
        "repoId": "org/demo-GGUF",
        "revision": revision,
        "status": "approved",
        "seeders": 3,
        "infohash": infohash,
        "torrent": format!("/api/torrents/{infohash}.torrent"),
        "files": [
            { "path": "Demo-Q4_K_M.gguf", "sha256": wanted_sha },
            { "path": "Demo-Q8_0.gguf", "sha256": skipped_sha }
        ],
        "quants": []
    });
    let generic_json = serde_json::json!({
        "torrents": [{
            "repo": "org/demo-GGUF",
            "revision": revision,
            "infohash_v1": infohash,
            "torrent_url": format!("/api/torrents/{infohash}.torrent"),
            "seeders": 2,
            "files": [
                { "path": "Demo-Q4_K_M.gguf", "size_bytes": wanted_bytes.len(), "sha256": wanted_sha },
                { "path": "Demo-Q8_0.gguf", "size_bytes": skipped_bytes.len(), "sha256": skipped_sha }
            ]
        }]
    });

    let (http_addr, http_task) = spawn_mock_http(vec![
        (
            "/api/torrents?repo=org%2Fdemo-GGUF".to_string(),
            "200 OK",
            "application/json".to_string(),
            serde_json::to_vec(&pf_json).unwrap(),
        ),
        (
            "/v1/repos/org/demo-GGUF.json".to_string(),
            "200 OK",
            "application/json".to_string(),
            serde_json::to_vec(&generic_json).unwrap(),
        ),
        (
            format!("/api/torrents/{infohash}.torrent"),
            "200 OK",
            "application/x-bittorrent".to_string(),
            torrent_bytes.clone(),
        ),
    ])
    .await;

    let mut registry = IndexRegistry::new();
    registry.push(Arc::new(
        GenericJsonTorrentIndex::new("mirror", format!("http://{http_addr}")).unwrap(),
    ));
    registry.push(Arc::new(
        PirateFaceIndex::new("pirateface", format!("http://{http_addr}")).unwrap(),
    ));
    let candidates = registry.resolve_repo("org/demo-GGUF", None).await;
    assert_eq!(candidates.len(), 2);
    assert!(candidates[0].trusted_manifest);
    assert!(candidates[1].trusted_manifest);

    // Download ONLY Demo-Q4_K_M.gguf via magnet (exercising two-step list_only + file_selector).
    let progress_seen = Arc::new(AtomicU64::new(0));
    let progress_counter = Arc::clone(&progress_seen);
    let mut magnet_opts = TorrentDownloadOptions::new(root.path().join("staging-magnet"));
    magnet_opts.file_selector = Some(Arc::new(|files| {
        let found = files
            .iter()
            .find(|f| f.path.contains("Q4_K_M"))
            .expect("Q4_K_M file in magnet metadata");
        Ok(vec![found.path.clone()])
    }));
    magnet_opts.enable_dht = false;
    magnet_opts.disable_trackers = true;
    magnet_opts.enable_lsd = false;
    magnet_opts.stall_timeout = Duration::from_secs(15);
    magnet_opts.initial_peers = vec![seeder_addr];
    magnet_opts.on_progress = Some(Arc::new(move |p| {
        progress_counter.fetch_max(p.bytes_completed, Ordering::Relaxed);
    }));

    let magnet_candidate = TorrentRef::parse(&format!("magnet:?xt=urn:btih:{infohash}"))
        .unwrap()
        .into_candidate();
    let downloaded_magnet = download_torrent_files(&magnet_candidate, &magnet_opts)
        .await
        .unwrap();
    assert_eq!(downloaded_magnet.files.len(), 1);
    assert_eq!(
        downloaded_magnet.files[0].relative_path,
        std::path::PathBuf::from("Demo-Q4_K_M.gguf")
    );
    assert!(progress_seen.load(Ordering::Relaxed) >= wanted_bytes.len() as u64);

    let bt_cache = root.path().join("bt-cache");
    let committed_bt = commit_to_bt_cache(&bt_cache, &downloaded_magnet, None).unwrap();
    assert_eq!(committed_bt.len(), 1);
    assert_eq!(std::fs::read(&committed_bt[0].path).unwrap(), wanted_bytes);
    let _ = std::fs::remove_dir_all(&downloaded_magnet.staging_dir);

    // Verify BT cache lookup hits without re-downloading.
    let cached = lookup_cached_bt_files(&bt_cache, &infohash).expect("bt cache hit");
    assert_eq!(cached[0].sha256, wanted_sha);

    // Download via Pirate Face candidate and commit verified file into HF cache.
    let mut hf_opts = TorrentDownloadOptions::new(root.path().join("staging-hf"));
    hf_opts.target_files = vec!["Demo-Q4_K_M.gguf".to_string()];
    hf_opts.enable_dht = false;
    hf_opts.disable_trackers = true;
    hf_opts.enable_lsd = false;
    hf_opts.stall_timeout = Duration::from_secs(15);
    hf_opts.initial_peers = vec![seeder_addr];

    let downloaded_hf = download_torrent_files(&candidates[1], &hf_opts)
        .await
        .unwrap();
    let hf_cache = root.path().join("hf-cache");
    let committed_hf =
        commit_to_hf_cache(&hf_cache, "org/demo-GGUF", revision, &downloaded_hf, true).unwrap();
    assert_eq!(committed_hf.len(), 1);
    assert_eq!(committed_hf[0].sha256, wanted_sha);
    assert_eq!(std::fs::read(&committed_hf[0].path).unwrap(), wanted_bytes);

    seeder.stop().await;
    http_task.abort();
}

#[tokio::test]
async fn dead_magnet_times_out_and_cleans_staging_dir() {
    let silent_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let silent_addr = silent_listener.local_addr().unwrap();
    let silent_task = tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((sock, _)) = silent_listener.accept().await {
            held.push(sock);
        }
    });

    let root = tempfile::tempdir().unwrap();
    let staging_root = root.path().join("staging");
    let candidate =
        TorrentRef::parse("magnet:?xt=urn:btih:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
            .unwrap()
            .into_candidate();

    let mut opts = TorrentDownloadOptions::new(staging_root.clone());
    opts.enable_dht = false;
    opts.disable_trackers = true;
    opts.enable_lsd = false;
    opts.initial_peers = vec![silent_addr];
    opts.stall_timeout = Duration::from_secs(1);

    let err = download_torrent_files(&candidate, &opts).await.unwrap_err();
    silent_task.abort();
    assert!(
        format!("{err:#}").contains("timed out"),
        "expected metadata timeout error, got: {err:#}"
    );
    let leftovers: Vec<_> = std::fs::read_dir(&staging_root)
        .map(|rd| rd.flatten().collect())
        .unwrap_or_default();
    assert!(
        leftovers.is_empty(),
        "dead magnet leaked staging dirs: {leftovers:?}"
    );
}

#[tokio::test]
async fn json_index_rejects_oversized_payload_and_cross_origin_torrent_url() {
    let oversized = vec![b' '; MAX_INDEX_JSON_BYTES + 128];
    let ssrf_json = serde_json::json!({
        "torrents": [{
            "repo": "org/ssrf",
            "revision": "a6adef130ffb23ddaf1a62fec9dced968c9bc482",
            "infohash_v1": "018f47fc28a3b1adec4295351b4f15415b9ebdb5",
            "magnet": "http://169.254.169.254/latest/meta-data",
            "torrent_url": "http://169.254.169.254/latest/meta-data.torrent",
            "files": []
        }]
    });

    let (addr, task) = spawn_mock_http(vec![
        (
            "/v1/repos/org/huge.json".to_string(),
            "200 OK",
            "application/json".to_string(),
            oversized,
        ),
        (
            "/v1/repos/org/ssrf.json".to_string(),
            "200 OK",
            "application/json".to_string(),
            serde_json::to_vec(&ssrf_json).unwrap(),
        ),
    ])
    .await;

    let index = GenericJsonTorrentIndex::new("mirror", format!("http://{addr}")).unwrap();
    let err = index.resolve_repo("org/huge", None).await.unwrap_err();
    assert!(
        format!("{err:#}").contains("bytes"),
        "expected size limit error, got: {err:#}"
    );

    let ssrf_candidates = index.resolve_repo("org/ssrf", None).await.unwrap();
    assert_eq!(ssrf_candidates.len(), 1);
    assert_eq!(
        ssrf_candidates[0].torrent_url, None,
        "cross-origin torrent_url must be dropped"
    );
    assert_eq!(
        ssrf_candidates[0].magnet, None,
        "non-magnet HTTP URL in magnet field must be dropped"
    );

    // Defense in depth: even a hand-constructed candidate with an HTTP URL in `magnet`
    // must be rejected before calling librqbit's `AddTorrent::from_url`.
    let root = tempfile::tempdir().unwrap();
    let bad_candidate = TorrentCandidate {
        source_index: "evil".to_string(),
        magnet: Some(format!("http://{addr}/v1/repos/org/ssrf.json")),
        ..Default::default()
    };
    let mut opts = TorrentDownloadOptions::new(root.path().join("staging"));
    opts.enable_dht = false;
    opts.disable_trackers = true;
    opts.enable_lsd = false;
    let err = download_torrent_files(&bad_candidate, &opts)
        .await
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("non-magnet URL"),
        "expected non-magnet URL rejection, got: {err:#}"
    );

    task.abort();
}

#[tokio::test]
async fn selective_download_does_not_collect_unselected_same_basename_files() {
    let root = tempfile::tempdir().unwrap();
    let seed_dir = root.path().join("seed-diffusers");
    std::fs::create_dir_all(seed_dir.join("vae")).unwrap();

    let root_cfg = vec![0x11u8; 64 * 1024];
    let vae_cfg = vec![0x22u8; 64 * 1024];
    std::fs::write(seed_dir.join("config.json"), &root_cfg).unwrap();
    std::fs::write(seed_dir.join("vae/config.json"), &vae_cfg).unwrap();

    let spawner = librqbit::spawn_utils::BlockingSpawner::new(1);
    let created = librqbit::create_torrent(
        &seed_dir,
        librqbit::CreateTorrentOptions {
            name: Some("diffusers-repo"),
            piece_length: Some(32 * 1024),
            trackers: Vec::new(),
        },
        &spawner,
    )
    .await
    .unwrap();
    let torrent_bytes = created.as_bytes().unwrap().to_vec();

    let seeder = librqbit::Session::new_with_opts(
        root.path().to_path_buf(),
        librqbit::SessionOptions {
            dht: None,
            disable_trackers: true,
            disable_local_service_discovery: true,
            fastresume: false,
            persistence: None,
            listen: Some(librqbit::ListenerOptions {
                mode: librqbit::ListenerMode::TcpOnly,
                listen_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                ipv4_only: true,
                enable_upnp_port_forwarding: false,
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let seeder_addr = seeder.listen_addr().expect("seeder listening");
    let seed_handle = seeder
        .add_torrent(
            librqbit::AddTorrent::from_bytes(torrent_bytes.clone()),
            Some(librqbit::AddTorrentOptions {
                overwrite: true,
                output_folder: Some(seed_dir.to_string_lossy().into_owned()),
                disable_trackers: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .into_handle()
        .unwrap();
    seed_handle.wait_until_completed().await.unwrap();

    let candidate = candidate_from_torrent_bytes(torrent_bytes, "direct").unwrap();
    let mut opts = TorrentDownloadOptions::new(root.path().join("staging"));
    opts.target_files = vec!["config.json".to_string()];
    opts.enable_dht = false;
    opts.disable_trackers = true;
    opts.enable_lsd = false;
    opts.stall_timeout = Duration::from_secs(15);
    opts.initial_peers = vec![seeder_addr];

    let downloaded = download_torrent_files(&candidate, &opts).await.unwrap();
    seeder.stop().await;

    assert_eq!(
        downloaded.files.len(),
        1,
        "unselected vae/config.json must not be collected alongside config.json: {:?}",
        downloaded.files
    );
    assert_eq!(
        downloaded.files[0].relative_path,
        std::path::PathBuf::from("config.json")
    );
    assert_eq!(
        std::fs::read(&downloaded.files[0].staged_path).unwrap(),
        root_cfg
    );
    let _ = std::fs::remove_dir_all(&downloaded.staging_dir);
}
