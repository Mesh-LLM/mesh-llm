use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use mesh_llm_config::{DownloadSourceKind, DownloadsConfig};
use mesh_llm_torrent::cache::{commit_to_bt_cache, commit_to_hf_cache, lookup_cached_bt};
use mesh_llm_torrent::{
    DownloadedTorrentFile, IndexRegistry, TorrentCandidate, TorrentDownloadResult,
    TorrentFileEntry, TorrentIndex,
};

use super::acquire::{
    DirectTorrentRequest, RepoTorrentRequest, build_index_registry, download_direct_torrent_ref,
    download_direct_torrent_ref_in, download_repo_with_registry, find_cached_hf_repo_download,
};
use super::selection::{select_candidate_files, select_matching_cached_files};
use crate::models::download_policy::{
    DownloadSourceOverride, effective_sources_with_override, is_direct_torrent_input,
};

#[test]
fn selects_single_quant_and_unambiguous_mmproj_from_multi_quant_torrent() {
    let files = vec![
        TorrentFileEntry {
            path: "Model-Q8_0.gguf".to_string(),
            size_bytes: Some(80_000),
            sha256: None,
            merkle_root: None,
        },
        TorrentFileEntry {
            path: "Model-Q4_K_M.gguf".to_string(),
            size_bytes: Some(40_000),
            sha256: None,
            merkle_root: None,
        },
        TorrentFileEntry {
            path: "mmproj-BF16.gguf".to_string(),
            size_bytes: Some(1_000),
            sha256: None,
            merkle_root: None,
        },
    ];

    let selected = select_candidate_files(&files, "Q4_K_M").unwrap();
    assert_eq!(selected.primary_file, "Model-Q4_K_M.gguf");
    assert_eq!(
        selected.all_files,
        vec!["Model-Q4_K_M.gguf", "mmproj-BF16.gguf"]
    );
}

#[test]
fn expands_mlx_safetensors_shards_and_sidecars() {
    let files = vec![
        TorrentFileEntry {
            path: "model.safetensors.index.json".to_string(),
            size_bytes: Some(1_000),
            sha256: None,
            merkle_root: None,
        },
        TorrentFileEntry {
            path: "model-00001-of-00002.safetensors".to_string(),
            size_bytes: Some(50_000),
            sha256: None,
            merkle_root: None,
        },
        TorrentFileEntry {
            path: "model-00002-of-00002.safetensors".to_string(),
            size_bytes: Some(50_000),
            sha256: None,
            merkle_root: None,
        },
        TorrentFileEntry {
            path: "tokenizer.json".to_string(),
            size_bytes: Some(2_000),
            sha256: None,
            merkle_root: None,
        },
    ];

    let selected = select_candidate_files(&files, "model.safetensors.index.json").unwrap();
    assert_eq!(selected.primary_file, "model.safetensors.index.json");
    assert!(
        selected
            .all_files
            .contains(&"model-00001-of-00002.safetensors".to_string())
    );
    assert!(
        selected
            .all_files
            .contains(&"model-00002-of-00002.safetensors".to_string())
    );
    assert!(selected.all_files.contains(&"tokenizer.json".to_string()));
}

#[test]
fn effective_sources_respect_override() {
    let default_cfg = DownloadsConfig::default();
    assert_eq!(
        effective_sources_with_override(&default_cfg, DownloadSourceOverride::Auto),
        vec![DownloadSourceKind::Huggingface]
    );
    assert_eq!(
        effective_sources_with_override(&default_cfg, DownloadSourceOverride::Bittorrent),
        vec![DownloadSourceKind::Bittorrent]
    );
}

#[test]
fn build_index_registry_auto_enables_pirateface_when_omitted() {
    let cfg = DownloadsConfig::default();
    let registry = build_index_registry(&cfg);
    assert_eq!(registry.names(), vec!["pirateface"]);
}

#[test]
fn direct_torrent_input_detects_bt_and_magnet_uris() {
    assert!(is_direct_torrent_input(
        "bt://018f47fc28a3b1adec4295351b4f15415b9ebdb5/model.gguf"
    ));
    assert!(is_direct_torrent_input(
        "magnet:?xt=urn:btih:018f47fc28a3b1adec4295351b4f15415b9ebdb5"
    ));
    assert!(!is_direct_torrent_input("org/repo:Q4_K_M"));
}

#[tokio::test]
async fn repo_download_rejects_untrusted_manifest_without_sha256() {
    struct UntrustedIndex;
    #[async_trait::async_trait]
    impl TorrentIndex for UntrustedIndex {
        fn name(&self) -> &str {
            "untrusted"
        }
        async fn resolve_repo(
            &self,
            _repo: &str,
            _revision: Option<&str>,
        ) -> Result<Vec<TorrentCandidate>> {
            Ok(vec![TorrentCandidate {
                source_index: "untrusted".to_string(),
                infohash_v1: Some("018f47fc28a3b1adec4295351b4f15415b9ebdb5".to_string()),
                revision: Some("a6adef130ffb23ddaf1a62fec9dced968c9bc482".to_string()),
                files: vec![TorrentFileEntry {
                    path: "Model-Q4_K_M.gguf".to_string(),
                    size_bytes: Some(1024),
                    sha256: None,
                    merkle_root: None,
                }],
                trusted_manifest: false,
                ..Default::default()
            }])
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let mut registry = IndexRegistry::new();
    registry.push(Arc::new(UntrustedIndex));
    let cfg = DownloadsConfig::default();
    let req = RepoTorrentRequest {
        repo: "org/demo",
        revision: None,
        file_or_selector: "Q4_K_M",
        label: "org/demo:Q4_K_M",
        config: &cfg,
        progress: false,
        hf_cache_dir: dir.path(),
        initial_peers: Vec::new(),
    };
    let err = download_repo_with_registry(&registry, &req)
        .await
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("missing complete SHA-256 manifest"),
        "expected fail-closed manifest rejection, got: {err:#}"
    );
}

#[tokio::test]
async fn direct_torrent_ref_hits_bt_cache_without_network() {
    let dir = tempfile::tempdir().unwrap();
    let staging = dir.path().join("staging");
    std::fs::create_dir_all(&staging).unwrap();
    let payload_a = b"GGUF-direct-cache-hit-payload-q4";
    let staged_a = staging.join("Model-Q4_K_M.gguf");
    std::fs::write(&staged_a, payload_a).unwrap();

    let bt_cache = dir.path().join("bt-cache");
    let infohash = "018f47fc28a3b1adec4295351b4f15415b9ebdb5";
    let result_a = TorrentDownloadResult {
        infohash_v1: infohash.to_string(),
        infohash_v2: None,
        staging_dir: staging.clone(),
        files: vec![DownloadedTorrentFile {
            relative_path: PathBuf::from("Model-Q4_K_M.gguf"),
            staged_path: staged_a,
            size_bytes: payload_a.len() as u64,
            expected_sha256: None,
        }],
        total_bytes: payload_a.len() as u64,
        elapsed: Duration::from_millis(10),
    };
    let committed_a = commit_to_bt_cache(&bt_cache, &result_a, None).unwrap();
    assert_eq!(committed_a.len(), 1);

    // Committing a second file from the same infohash preserves both in torrent-meta.json.
    let payload_b = b"GGUF-direct-cache-hit-payload-q8";
    let staged_b = staging.join("Model-Q8_0.gguf");
    std::fs::write(&staged_b, payload_b).unwrap();
    let result_b = TorrentDownloadResult {
        infohash_v1: infohash.to_string(),
        infohash_v2: None,
        staging_dir: staging,
        files: vec![DownloadedTorrentFile {
            relative_path: PathBuf::from("Model-Q8_0.gguf"),
            staged_path: staged_b,
            size_bytes: payload_b.len() as u64,
            expected_sha256: None,
        }],
        total_bytes: payload_b.len() as u64,
        elapsed: Duration::from_millis(10),
    };
    let committed_b = commit_to_bt_cache(&bt_cache, &result_b, None).unwrap();

    let mut cfg = DownloadsConfig::default();
    cfg.bittorrent.enabled = true;
    cfg.bittorrent.enable_dht = Some(false);

    // Both file A and file B hit cache without network, returning only the selected file in `paths`.
    let bt_uri_a = format!("bt://{infohash}/Model-Q4_K_M.gguf");
    let hit_a = download_direct_torrent_ref_in(&DirectTorrentRequest {
        input: &bt_uri_a,
        explicit_file: None,
        config: &cfg,
        progress: false,
        bt_cache_dir: &bt_cache,
        initial_peers: Vec::new(),
    })
    .await
    .unwrap();
    assert_eq!(hit_a.path, committed_a[0].path);
    assert_eq!(hit_a.paths, vec![committed_a[0].path.clone()]);
    assert!(hit_a.transfer_stats.is_none());

    let magnet = format!("magnet:?xt=urn:btih:{infohash}");
    let hit_b = download_direct_torrent_ref_in(&DirectTorrentRequest {
        input: &magnet,
        explicit_file: Some("Q8_0"),
        config: &cfg,
        progress: false,
        bt_cache_dir: &bt_cache,
        initial_peers: Vec::new(),
    })
    .await
    .unwrap();
    assert_eq!(hit_b.path, committed_b[0].path);
    assert_eq!(hit_b.paths, vec![committed_b[0].path.clone()]);

    // Bare magnet lookup without a recorded `default_primary_path` must NOT falsely hit
    // an arbitrary previously-requested `--file` entry.
    let lookup = lookup_cached_bt(&bt_cache, infohash).expect("bt cache present");
    assert_eq!(lookup.default_primary_path, None);
    assert!(
        select_matching_cached_files(&lookup.files, None, lookup.default_primary_path.as_deref())
            .is_none()
    );

    // Once a bare selection records `default_primary_path`, a subsequent bare magnet
    // call to `download_direct_torrent_ref_in` hits the cache end-to-end without peers.
    let staging_default = dir.path().join("staging-default");
    std::fs::create_dir_all(&staging_default).unwrap();
    let staged_default = staging_default.join("Model-Q4_K_M.gguf");
    std::fs::write(&staged_default, payload_a).unwrap();
    let result_default = TorrentDownloadResult {
        infohash_v1: infohash.to_string(),
        infohash_v2: None,
        staging_dir: staging_default,
        files: vec![DownloadedTorrentFile {
            relative_path: PathBuf::from("Model-Q4_K_M.gguf"),
            staged_path: staged_default,
            size_bytes: payload_a.len() as u64,
            expected_sha256: None,
        }],
        total_bytes: payload_a.len() as u64,
        elapsed: Duration::from_millis(10),
    };
    commit_to_bt_cache(&bt_cache, &result_default, Some("Model-Q4_K_M.gguf")).unwrap();

    let bare_hit = download_direct_torrent_ref_in(&DirectTorrentRequest {
        input: &magnet,
        explicit_file: None,
        config: &cfg,
        progress: false,
        bt_cache_dir: &bt_cache,
        initial_peers: Vec::new(),
    })
    .await
    .unwrap();
    assert_eq!(bare_hit.path, committed_a[0].path);
    assert_eq!(bare_hit.paths, vec![committed_a[0].path.clone()]);
    assert!(bare_hit.transfer_stats.is_none());
}

#[tokio::test]
async fn direct_torrent_ref_enforces_opt_in_gate() {
    let disabled_cfg = DownloadsConfig::default();
    let err = download_direct_torrent_ref(
        "magnet:?xt=urn:btih:018f47fc28a3b1adec4295351b4f15415b9ebdb5",
        None,
        &disabled_cfg,
        DownloadSourceOverride::Auto,
        false,
    )
    .await
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("BitTorrent downloads are disabled"),
        "expected opt-in gate error, got: {err:#}"
    );
}

#[tokio::test]
async fn repo_download_hits_existing_hf_cache_and_ignores_main_for_tags() {
    let dir = tempfile::tempdir().unwrap();
    let staging = dir.path().join("staging");
    std::fs::create_dir_all(&staging).unwrap();
    let payload = b"GGUF-hf-cache-hit-payload";
    let staged_file = staging.join("Demo-Q4_K_M.gguf");
    std::fs::write(&staged_file, payload).unwrap();

    let digest = {
        use sha2::{Digest, Sha256};
        hex::encode(Sha256::digest(payload))
    };
    let hf_cache = dir.path().join("hf-cache");
    let commit = "a6adef130ffb23ddaf1a62fec9dced968c9bc482";
    let fake_result = TorrentDownloadResult {
        infohash_v1: "018f47fc28a3b1adec4295351b4f15415b9ebdb5".to_string(),
        infohash_v2: None,
        staging_dir: staging,
        files: vec![DownloadedTorrentFile {
            relative_path: PathBuf::from("Demo-Q4_K_M.gguf"),
            staged_path: staged_file,
            size_bytes: payload.len() as u64,
            expected_sha256: Some(digest),
        }],
        total_bytes: payload.len() as u64,
        elapsed: Duration::from_millis(10),
    };
    let committed = commit_to_hf_cache(&hf_cache, "org/demo", commit, &fake_result, true).unwrap();

    // Commit SHA and `main` (or None) hit the local HF cache before querying indexes.
    let registry = IndexRegistry::new();
    let mut cfg = DownloadsConfig::default();
    cfg.bittorrent.enabled = true;
    for rev in [Some(commit), Some("main"), None] {
        let req = RepoTorrentRequest {
            repo: "org/demo",
            revision: rev,
            file_or_selector: "Q4_K_M",
            label: "org/demo:Q4_K_M",
            config: &cfg,
            progress: false,
            hf_cache_dir: &hf_cache,
            initial_peers: Vec::new(),
        };
        let hit = download_repo_with_registry(&registry, &req).await.unwrap();
        assert_eq!(hit.path, committed[0].path);
        assert!(hit.transfer_stats.is_none());
    }

    // Non-commit tags/branches (e.g., `v2` or `refs/pr/7`) must NOT fall back to `refs/main`.
    for rev in ["v2", "refs/pr/7", "dev"] {
        assert!(
            find_cached_hf_repo_download(&hf_cache, "org/demo", Some(rev), "Q4_K_M").is_none(),
            "non-commit revision '{rev}' must not return refs/main cached file"
        );
    }

    // Even if `refs/main` is absent, resolving an index candidate whose commit snapshot
    // already exists on disk hits cache without starting a BitTorrent download.
    let _ = std::fs::remove_file(hf_cache.join("models--org--demo").join("refs/main"));
    struct CachedCommitIndex {
        commit: String,
        digest: String,
    }
    #[async_trait::async_trait]
    impl TorrentIndex for CachedCommitIndex {
        fn name(&self) -> &str {
            "cached-commit-index"
        }
        async fn resolve_repo(
            &self,
            _repo: &str,
            _revision: Option<&str>,
        ) -> Result<Vec<TorrentCandidate>> {
            Ok(vec![TorrentCandidate {
                source_index: "cached-commit-index".to_string(),
                infohash_v1: Some("018f47fc28a3b1adec4295351b4f15415b9ebdb5".to_string()),
                revision: Some(self.commit.clone()),
                files: vec![TorrentFileEntry {
                    path: "Demo-Q4_K_M.gguf".to_string(),
                    size_bytes: Some(25),
                    sha256: Some(self.digest.clone()),
                    merkle_root: None,
                }],
                trusted_manifest: true,
                ..Default::default()
            }])
        }
    }
    let mut index_reg = IndexRegistry::new();
    index_reg.push(Arc::new(CachedCommitIndex {
        commit: commit.to_string(),
        digest: committed[0].sha256.clone(),
    }));
    let hit_after_index = download_repo_with_registry(
        &index_reg,
        &RepoTorrentRequest {
            repo: "org/demo",
            revision: None,
            file_or_selector: "Q4_K_M",
            label: "org/demo:Q4_K_M",
            config: &cfg,
            progress: false,
            hf_cache_dir: &hf_cache,
            initial_peers: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(hit_after_index.path, committed[0].path);
    assert!(hit_after_index.transfer_stats.is_none());
}
