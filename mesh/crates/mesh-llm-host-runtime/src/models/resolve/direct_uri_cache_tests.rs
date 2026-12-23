use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use serial_test::serial;

use super::source_chain::download_direct_uri_via_plugin;
use super::source_chain_tests::{
    EnvGuard, MockDirectUriRoute, MockModelSourceState, mock_plugin_manager,
};
use crate::models::download_policy::set_download_policy_for_test;

#[tokio::test]
#[serial]
async fn direct_uri_aliases_isolate_selectors_and_preserve_cache_hit_aliases_offline() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let uri_pack = "s3://corp/models/pack";
    let uri_pack_alias = "s3://corp/models/pack-latest";
    let state = Arc::new(Mutex::new(MockModelSourceState {
        direct_uri_routes: BTreeMap::from([
            (
                (uri_pack.into(), Some("Q4_K_M".into())),
                MockDirectUriRoute {
                    content_id: "cid-q4".into(),
                    resolve_primary: Some("model-Q4_K_M.gguf".into()),
                    fetched_rel: "model-Q4_K_M.gguf".into(),
                    bytes: b"q4-weights".to_vec(),
                },
            ),
            (
                (uri_pack.into(), Some("Q8_0".into())),
                MockDirectUriRoute {
                    content_id: "cid-q8".into(),
                    resolve_primary: Some("model-Q8_0.gguf".into()),
                    fetched_rel: "model-Q8_0.gguf".into(),
                    bytes: b"q8-weights".to_vec(),
                },
            ),
            (
                (uri_pack_alias.into(), Some("Q4_K_M".into())),
                MockDirectUriRoute {
                    content_id: "cid-q4".into(),
                    resolve_primary: Some("model-Q4_K_M.gguf".into()),
                    fetched_rel: "model-Q4_K_M.gguf".into(),
                    bytes: b"q4-weights".to_vec(),
                },
            ),
        ]),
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
        // Online fetch 1: Q4 from uri_pack -> cid-q4.
        let (q4, _) = download_direct_uri_via_plugin(uri_pack, Some("Q4_K_M"), None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&q4.primary_path).unwrap(), b"q4-weights");
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);

        // Online fetch 2: Q8 from the SAME uri_pack -> distinct cid-q8.
        let (q8, _) = download_direct_uri_via_plugin(uri_pack, Some("Q8_0"), None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&q8.primary_path).unwrap(), b"q8-weights");
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);

        // Online cache-hit alias path: uri_pack_alias + Q4_K_M resolves to cid-q4,
        // hits the cache without re-fetching, and records its own alias.
        let (q4_alias, _) = download_direct_uri_via_plugin(uri_pack_alias, Some("Q4_K_M"), None)
            .await
            .unwrap();
        assert_eq!(q4_alias.primary_path, q4.primary_path);
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);
    }

    // Offline mode with no active PluginManager: ALL THREE selector-scoped aliases
    // resolve to their exact cached files, and an unseen selector misses cleanly.
    {
        let _offline = EnvGuard::set(&[("HF_HUB_OFFLINE", Some("1"))]);
        let _policy =
            set_download_policy_for_test(vec!["corp-s3".into()], BTreeMap::new(), None, None);

        let (q4_off, _) = download_direct_uri_via_plugin(uri_pack, Some("Q4_K_M"), None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&q4_off.primary_path).unwrap(), b"q4-weights");

        let (q8_off, _) = download_direct_uri_via_plugin(uri_pack, Some("Q8_0"), None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&q8_off.primary_path).unwrap(), b"q8-weights");

        let (q4_alias_off, _) =
            download_direct_uri_via_plugin(uri_pack_alias, Some("Q4_K_M"), None)
                .await
                .unwrap();
        assert_eq!(
            std::fs::read(&q4_alias_off.primary_path).unwrap(),
            b"q4-weights"
        );

        assert!(
            download_direct_uri_via_plugin(uri_pack, Some("Q2_K"), None)
                .await
                .is_err(),
            "uncached selector on the same URI must miss offline"
        );
    }
}

#[tokio::test]
#[serial]
async fn direct_uri_shared_content_id_never_cross_contaminates_distinct_uris() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    // Two distinct URIs with no `--file` selector resolve to the SAME content_id
    // (`abc`) and omit `primary_relative_path` in `Resolve` (worst-case minimal
    // resolver). The second URI MUST NOT borrow the first URI's cached default.
    let uri_a = "bt://abc/a.gguf";
    let uri_b = "bt://abc/b.gguf";
    let uri_c = "bt://abc/c.gguf";
    let state = Arc::new(Mutex::new(MockModelSourceState {
        direct_uri_routes: BTreeMap::from([
            (
                (uri_a.into(), None),
                MockDirectUriRoute {
                    content_id: "abc".into(),
                    resolve_primary: None,
                    fetched_rel: "a.gguf".into(),
                    bytes: b"bytes-a".to_vec(),
                },
            ),
            (
                (uri_b.into(), None),
                MockDirectUriRoute {
                    content_id: "abc".into(),
                    resolve_primary: None,
                    fetched_rel: "b.gguf".into(),
                    bytes: b"bytes-b".to_vec(),
                },
            ),
        ]),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let manager = mock_plugin_manager("bt-plugin", state).await;

    {
        let _policy = set_download_policy_for_test(
            vec!["bt-plugin".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );

        let (a1, _) = download_direct_uri_via_plugin(uri_a, None, None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&a1.primary_path).unwrap(), b"bytes-a");
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);

        // Must fetch `b.gguf`, NOT return `a.gguf` from `abc`'s shared default!
        let (b1, _) = download_direct_uri_via_plugin(uri_b, None, None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&b1.primary_path).unwrap(), b"bytes-b");
        assert_ne!(b1.primary_path, a1.primary_path);
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);

        // Repeated online lookups hit their own recorded aliases (no extra fetches).
        let (a2, _) = download_direct_uri_via_plugin(uri_a, None, None)
            .await
            .unwrap();
        assert_eq!(a2.primary_path, a1.primary_path);
        let (b2, _) = download_direct_uri_via_plugin(uri_b, None, None)
            .await
            .unwrap();
        assert_eq!(b2.primary_path, b1.primary_path);
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);
    }

    // Offline lookups hit each URI's exact file and miss unseen `uri_c`.
    {
        let _offline = EnvGuard::set(&[("HF_HUB_OFFLINE", Some("1"))]);
        let _policy =
            set_download_policy_for_test(vec!["bt-plugin".into()], BTreeMap::new(), None, None);

        let (a_off, _) = download_direct_uri_via_plugin(uri_a, None, None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&a_off.primary_path).unwrap(), b"bytes-a");

        let (b_off, _) = download_direct_uri_via_plugin(uri_b, None, None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&b_off.primary_path).unwrap(), b"bytes-b");

        assert!(
            download_direct_uri_via_plugin(uri_c, None, None)
                .await
                .is_err(),
            "unfetched URI sharing content_id must miss offline"
        );
    }
}

#[tokio::test]
#[serial]
async fn direct_uri_resolved_and_persisted_primary_paths_require_exact_key() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    // First URI caches `nested/model.gguf` under content_id `abc`.
    // Second URI resolves to the SAME content_id `abc` with exact
    // `primary_relative_path = "model.gguf"` (no `--file` selector).
    // Because `"model.gguf"` is absent at the root, it MUST NOT match
    // `nested/model.gguf` by basename; it must fetch the root file instead.
    let uri_nested = "s3://corp/shared/nested";
    let uri_root = "s3://corp/shared/root";
    let state = Arc::new(Mutex::new(MockModelSourceState {
        direct_uri_routes: BTreeMap::from([
            (
                (uri_nested.into(), None),
                MockDirectUriRoute {
                    content_id: "abc".into(),
                    resolve_primary: Some("nested/model.gguf".into()),
                    fetched_rel: "nested/model.gguf".into(),
                    bytes: b"nested-weights".to_vec(),
                },
            ),
            (
                (uri_root.into(), None),
                MockDirectUriRoute {
                    content_id: "abc".into(),
                    resolve_primary: Some("model.gguf".into()),
                    fetched_rel: "model.gguf".into(),
                    bytes: b"root-weights".to_vec(),
                },
            ),
        ]),
        ..Default::default()
    }));
    let fetch_calls = state.lock().unwrap().fetch_calls.clone();
    let manager = mock_plugin_manager("corp-s3", state).await;

    let root_cached_path = {
        let _policy = set_download_policy_for_test(
            vec!["corp-s3".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );

        let (nested, _) = download_direct_uri_via_plugin(uri_nested, None, None)
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(&nested.primary_path).unwrap(),
            b"nested-weights"
        );
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);

        let (root, _) = download_direct_uri_via_plugin(uri_root, None, None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&root.primary_path).unwrap(), b"root-weights");
        assert_ne!(root.primary_path, nested.primary_path);
        assert_eq!(
            fetch_calls.load(Ordering::SeqCst),
            2,
            "resolver exact path 'model.gguf' must trigger a second fetch rather than basename-matching 'nested/model.gguf'"
        );

        // Repeated online lookups hit their own exact paths without extra fetches.
        let (nested_again, _) = download_direct_uri_via_plugin(uri_nested, None, None)
            .await
            .unwrap();
        assert_eq!(nested_again.primary_path, nested.primary_path);
        let (root_again, _) = download_direct_uri_via_plugin(uri_root, None, None)
            .await
            .unwrap();
        assert_eq!(root_again.primary_path, root.primary_path);
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 2);
        root.primary_path
    };

    // Offline mode returns each URI's distinct bytes, and removing the root file
    // causes `uri_root` to miss rather than falling back to `nested/model.gguf`.
    {
        let _offline = EnvGuard::set(&[("HF_HUB_OFFLINE", Some("1"))]);
        let _policy =
            set_download_policy_for_test(vec!["corp-s3".into()], BTreeMap::new(), None, None);

        let (nested_off, _) = download_direct_uri_via_plugin(uri_nested, None, None)
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(&nested_off.primary_path).unwrap(),
            b"nested-weights"
        );

        let (root_off, _) = download_direct_uri_via_plugin(uri_root, None, None)
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(&root_off.primary_path).unwrap(),
            b"root-weights"
        );

        std::fs::remove_file(&root_cached_path).unwrap();
        assert!(
            download_direct_uri_via_plugin(uri_root, None, None)
                .await
                .is_err(),
            "persisted alias primary path 'model.gguf' must miss when removed rather than basename-matching 'nested/model.gguf'"
        );
    }
}

#[tokio::test]
#[serial]
async fn concurrent_direct_uri_writers_sharing_content_id_preserve_both_files_and_offline_aliases()
{
    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let uri_a = "s3://corp/shared-pack/a.gguf";
    let uri_b = "s3://corp/shared-pack/b.gguf";
    let state = Arc::new(Mutex::new(MockModelSourceState {
        direct_uri_routes: BTreeMap::from([
            (
                (uri_a.into(), None),
                MockDirectUriRoute {
                    content_id: "shared-content-id".into(),
                    resolve_primary: Some("a.gguf".into()),
                    fetched_rel: "a.gguf".into(),
                    bytes: b"alpha-weights-payload".to_vec(),
                },
            ),
            (
                (uri_b.into(), None),
                MockDirectUriRoute {
                    content_id: "shared-content-id".into(),
                    resolve_primary: Some("b.gguf".into()),
                    fetched_rel: "b.gguf".into(),
                    bytes: b"beta-weights-payload".to_vec(),
                },
            ),
        ]),
        ..Default::default()
    }));
    let manager = mock_plugin_manager("corp-s3", state).await;

    {
        let _policy = set_download_policy_for_test(
            vec!["corp-s3".into()],
            BTreeMap::new(),
            None,
            Some(manager),
        );
        let (res_a, res_b) = tokio::join!(
            download_direct_uri_via_plugin(uri_a, None, None),
            download_direct_uri_via_plugin(uri_b, None, None),
        );
        let (a, _) = res_a.expect("writer A should succeed");
        let (b, _) = res_b.expect("writer B should succeed");
        assert_eq!(
            std::fs::read(&a.primary_path).unwrap(),
            b"alpha-weights-payload"
        );
        assert_eq!(
            std::fs::read(&b.primary_path).unwrap(),
            b"beta-weights-payload"
        );
    }

    // Both offline aliases must resolve to their distinct files after concurrent commits.
    {
        let _offline = EnvGuard::set(&[("HF_HUB_OFFLINE", Some("1"))]);
        let _policy =
            set_download_policy_for_test(vec!["corp-s3".into()], BTreeMap::new(), None, None);

        let (a_off, _) = download_direct_uri_via_plugin(uri_a, None, None)
            .await
            .expect("offline alias A should resolve");
        let (b_off, _) = download_direct_uri_via_plugin(uri_b, None, None)
            .await
            .expect("offline alias B should resolve");
        assert_eq!(
            std::fs::read(&a_off.primary_path).unwrap(),
            b"alpha-weights-payload"
        );
        assert_eq!(
            std::fs::read(&b_off.primary_path).unwrap(),
            b"beta-weights-payload"
        );
    }
}

#[tokio::test]
#[serial]
async fn concurrent_direct_uri_writer_failure_rollback_preserves_other_writers_committed_file() {
    use crate::models::plugin_cache::{
        DirectUriCommitRequest, commit_plugin_direct_uri_files_to_cache, record_direct_uri_alias,
    };
    use mesh_llm_plugin::model_source::ModelSourceFetchedFile;
    use sha2::{Digest, Sha256};

    let tmp = tempfile::tempdir().unwrap();
    let xdg_cache = tmp.path().join("xdg-cache");
    let _env = EnvGuard::set(&[
        ("XDG_CACHE_HOME", Some(xdg_cache.to_str().unwrap())),
        ("HOME", Some(tmp.path().to_str().unwrap())),
        ("HF_HUB_OFFLINE", None),
    ]);

    let mesh_cache = crate::models::mesh_llm_cache_dir();
    let plugin_name = "corp-s3";
    let content_id = "shared-rollback-cid";
    let uri_b = "s3://corp/shared-rollback/shared.gguf";

    // Pre-create a directory at `files/conflict.gguf` so writer A fails on its
    // second file (or pre-validation) while attempting to install `shared.gguf`
    // + `conflict.gguf`, and also run a concurrent succeeding writer B that
    // commits `shared.gguf` under the exact same `content_id`.
    let cid_hash = hex::encode(Sha256::digest(content_id.as_bytes()));
    let files_dir = mesh_cache
        .join("plugin-sources")
        .join(plugin_name)
        .join(format!("id-{cid_hash}"))
        .join("files");
    std::fs::create_dir_all(files_dir.join("conflict.gguf")).unwrap();

    let staging_a = tmp.path().join("staging-a");
    let staging_b = tmp.path().join("staging-b");
    std::fs::create_dir_all(&staging_a).unwrap();
    std::fs::create_dir_all(&staging_b).unwrap();

    let bytes_a = b"writer-a-should-fail-and-rollback";
    let bytes_b = b"writer-b-surviving-committed-bytes";
    std::fs::write(staging_a.join("shared.gguf"), bytes_a).unwrap();
    std::fs::write(staging_a.join("conflict.gguf"), b"cannot-overwrite-dir").unwrap();
    std::fs::write(staging_b.join("shared.gguf"), bytes_b).unwrap();

    let fetched_a = vec![
        ModelSourceFetchedFile {
            relative_path: "shared.gguf".into(),
            staged_path: "shared.gguf".into(),
            size_bytes: Some(bytes_a.len() as u64),
            sha256: Some(hex::encode(Sha256::digest(bytes_a))),
        },
        ModelSourceFetchedFile {
            relative_path: "conflict.gguf".into(),
            staged_path: "conflict.gguf".into(),
            size_bytes: Some(20),
            sha256: Some(hex::encode(Sha256::digest(b"cannot-overwrite-dir"))),
        },
    ];
    let fetched_b = vec![ModelSourceFetchedFile {
        relative_path: "shared.gguf".into(),
        staged_path: "shared.gguf".into(),
        size_bytes: Some(bytes_b.len() as u64),
        sha256: Some(hex::encode(Sha256::digest(bytes_b))),
    }];

    // Run multiple rounds of concurrent failing writer A vs succeeding writer B.
    for _ in 0..8 {
        let (res_a, res_b) = tokio::join!(
            commit_plugin_direct_uri_files_to_cache(DirectUriCommitRequest {
                mesh_cache_dir: &mesh_cache,
                plugin_name,
                content_id,
                dest_dir: &staging_a,
                fetched_files: &fetched_a,
                primary_relative_path: Some("shared.gguf"),
                requested_selector: None,
            }),
            commit_plugin_direct_uri_files_to_cache(DirectUriCommitRequest {
                mesh_cache_dir: &mesh_cache,
                plugin_name,
                content_id,
                dest_dir: &staging_b,
                fetched_files: &fetched_b,
                primary_relative_path: Some("shared.gguf"),
                requested_selector: None,
            }),
        );
        assert!(res_a.is_err(), "writer A must fail on directory conflict");
        let committed_b = res_b.expect("writer B must succeed");
        assert_eq!(std::fs::read(&committed_b.primary_path).unwrap(), bytes_b);
    }

    // Record writer B's alias and confirm offline lookup returns writer B's bytes.
    let request_key_b = format!(
        "req-{}",
        hex::encode(Sha256::digest(
            serde_json::to_vec(&(uri_b, Option::<&str>::None)).unwrap()
        ))
    );
    record_direct_uri_alias(
        &mesh_cache,
        plugin_name,
        &request_key_b,
        content_id,
        "shared.gguf",
    )
    .unwrap();
    {
        let _offline = EnvGuard::set(&[("HF_HUB_OFFLINE", Some("1"))]);
        let _policy =
            set_download_policy_for_test(vec![plugin_name.into()], BTreeMap::new(), None, None);
        let (b_off, _) = download_direct_uri_via_plugin(uri_b, None, None)
            .await
            .expect("writer B offline alias must stay intact after writer A failures");
        assert_eq!(std::fs::read(&b_off.primary_path).unwrap(), bytes_b);
    }
}
