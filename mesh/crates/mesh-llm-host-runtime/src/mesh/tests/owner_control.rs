fn make_test_peer_info(peer_id: EndpointId) -> PeerInfo {
    PeerInfo {
        peer_rtt_ms: Default::default(),
        id: peer_id,
        addr: EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        },
        mesh_id: None,
        mesh_policy_hash: None,
        genesis_policy: None,
        role: super::NodeRole::Worker,
        first_joined_mesh_ts: None,
        models: vec![],
        vram_bytes: 0,
        rtt_ms: None,
        model_source: None,
        admitted: true,
        serving_models: vec![],
        hosted_models: vec![],
        hosted_models_known: false,
        available_models: vec![],
        requested_models: vec![],
        explicit_model_interests: vec![],
        last_seen: std::time::Instant::now(),
        last_mentioned: std::time::Instant::now(),
        version: None,
        gpu_name: None,
        hostname: None,
        is_soc: None,
        gpu_vram: None,
        gpu_reserved_bytes: None,
        memory: None,
        gpu_mem_bandwidth_gbps: None,
        gpu_compute_tflops_fp32: None,
        gpu_compute_tflops_fp16: None,
        available_model_metadata: vec![],
        experts_summary: None,
        available_model_sizes: HashMap::new(),
        served_model_descriptors: vec![],
        served_model_runtime: vec![ModelRuntimeDescriptor {
            model_name: "Qwen3-8B-Q4_K_M".to_string(),
            identity_hash: Some("sha256:abc123".into()),
            context_length: Some(32768),
            ready: true,
        }],
        owner_attestation: None,
        release_attestation_summary: crate::ReleaseAttestationSummary::default(),
        artifact_transfer_supported: false,
        stage_protocol_generation_supported: false,
        stage_protocol_v17_supported: false,
        stage_status_list_supported: false,
        local_gguf_content_id_supported: false,
        decode_batch_policy_supported: false,
        plugin_origin_signature_supported: false,
        private_routing_supported: false,
        persistent_lane_marker_supported: false,
        refuses_peer_model_downloads: false,
        owner_summary: OwnershipSummary::default(),
        advertised_model_throughput: vec![],
        cache_affinity: None,
        inference_admission_state: None,

        display_rtt: None,
        selected_path: None,
        propagated_latency: None,
    }
}

fn make_test_endpoint_id(seed: u8) -> EndpointId {
    let mut bytes = [0u8; 32];
    bytes[0] = seed;
    EndpointId::from(SecretKey::from_bytes(&bytes).public())
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};

    hex::encode(Sha256::digest(bytes))
}

struct EnvVarGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: &std::path::Path) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: mesh tests that use this guard are annotated `#[serial]`, so
        // the process environment key is mutated only while that serial test
        // owns the guard.
        unsafe { std::env::set_var(key, value) };
        Self { key, previous }
    }

    fn set_str(key: &'static str, value: &str) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: mesh tests that use this guard are annotated `#[serial]`, so
        // the process environment key is mutated only while that serial test
        // owns the guard.
        unsafe { std::env::set_var(key, value) };
        Self { key, previous }
    }

    fn unset(key: &'static str) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: mesh tests that use this guard are annotated `#[serial]`, so
        // the process environment key is mutated only while that serial test
        // owns the guard.
        unsafe { std::env::remove_var(key) };
        Self { key, previous }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        if let Some(value) = self.previous.take() {
            // SAFETY: restoration runs during drop in the same `#[serial]` mesh
            // test that performed the mutation.
            unsafe { std::env::set_var(self.key, value) };
        } else {
            // SAFETY: restoration runs during drop in the same `#[serial]` mesh
            // test that performed the mutation.
            unsafe { std::env::remove_var(self.key) };
        }
    }
}

fn write_artifact_authorization_package(root: &std::path::Path) -> (String, String) {
    std::fs::create_dir_all(root.join("shared")).unwrap();
    std::fs::create_dir_all(root.join("layers")).unwrap();
    std::fs::create_dir_all(root.join("projectors")).unwrap();
    std::fs::write(root.join("shared/metadata.gguf"), b"metadata").unwrap();
    std::fs::write(root.join("shared/embeddings.gguf"), b"embed").unwrap();
    std::fs::write(root.join("shared/output.gguf"), b"output").unwrap();
    std::fs::write(root.join("layers/layer-000.gguf"), b"layer000").unwrap();
    std::fs::write(root.join("layers/layer-001.gguf"), b"layer001").unwrap();
    std::fs::write(root.join("projectors/mmproj.gguf"), b"projector").unwrap();
    let manifest = serde_json::json!({
        "shared": {
            "metadata": { "path": "shared/metadata.gguf", "sha256": sha256_hex(b"metadata"), "artifact_bytes": 8 },
            "embeddings": { "path": "shared/embeddings.gguf", "sha256": sha256_hex(b"embed"), "artifact_bytes": 5 },
            "output": { "path": "shared/output.gguf", "sha256": sha256_hex(b"output"), "artifact_bytes": 6 }
        },
        "layers": [
            { "layer_index": 0, "path": "layers/layer-000.gguf", "sha256": sha256_hex(b"layer000"), "artifact_bytes": 8 },
            { "layer_index": 1, "path": "layers/layer-001.gguf", "sha256": sha256_hex(b"layer001"), "artifact_bytes": 8 }
        ],
        "projectors": [
            { "kind": "mmproj", "path": "projectors/mmproj.gguf", "sha256": sha256_hex(b"projector"), "artifact_bytes": 9 }
        ]
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).unwrap();
    let manifest_sha = sha256_hex(&manifest_bytes);
    std::fs::write(root.join("model-package.json"), manifest_bytes).unwrap();
    ("hf://meshllm/auth-package@abc123".to_string(), manifest_sha)
}

fn write_hf_artifact_stream_package(
    root: &std::path::Path,
) -> (std::path::PathBuf, String, String) {
    let package_dir = root
        .join("models--meshllm--stream-package")
        .join("snapshots")
        .join("abc123");
    let (_package_ref, manifest_sha) = write_artifact_authorization_package(&package_dir);
    (
        package_dir,
        "hf://meshllm/stream-package@abc123".to_string(),
        manifest_sha,
    )
}

fn write_hf_package_v2_artifact_stream_package(
    root: &std::path::Path,
) -> (std::path::PathBuf, String, String, String) {
    let package_dir = root
        .join("models--meshllm--stream-package-v2")
        .join("snapshots")
        .join("abc123");
    let manifest = crate::inference::skippy::write_test_package_v2_fixture(
        &package_dir,
        "meshllm/stream-package-v2",
        &[
            ("primary", "artifacts/primary.gguf", "input.weight"),
            ("resident", "artifacts/resident.gguf", "resident-tensor"),
            ("unowned", "artifacts/unowned.gguf", "unowned-tensor"),
        ],
    )
    .unwrap();
    let package_id = manifest.package_id.clone();
    let manifest_bytes = std::fs::read(package_dir.join("model-package.json")).unwrap();
    let manifest_sha = sha256_hex(&manifest_bytes);

    (
        package_dir,
        "hf://meshllm/stream-package-v2@abc123".to_string(),
        manifest_sha,
        package_id,
    )
}

fn verified_owner_summary(owner_id: &str) -> OwnershipSummary {
    OwnershipSummary {
        owner_id: Some(owner_id.to_string()),
        status: OwnershipStatus::Verified,
        verified: true,
        ..OwnershipSummary::default()
    }
}

#[tokio::test]
async fn external_inference_endpoint_models_are_advertised_in_gossip() -> anyhow::Result<()> {
    let node = Node::new_for_tests(super::NodeRole::Worker).await?;
    let resolved_plugins = plugin::ResolvedPlugins {
        externals: vec![],
        inactive: vec![],
    };
    let (mesh_tx, _mesh_rx) = mpsc::channel(1);
    let plugin_manager = plugin::PluginManager::start(
        &resolved_plugins,
        plugin::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
    )
    .await?;
    plugin_manager
        .set_test_inference_endpoints(vec![plugin::InferenceEndpointRoute {
            plugin_name: "endpoint-plugin".into(),
            endpoint_id: "endpoint-plugin".into(),
            protocol: None,
            address: "http://127.0.0.1:8000/v1".into(),
            models: vec!["lemonade-small".into()],
            observe_local_inference: false,
        }])
        .await;
    node.set_plugin_manager(plugin_manager).await;

    let announcements = node.collect_announcements().await;
    let local = announcements.last().expect("local announcement");

    assert!(local.models.iter().any(|model| model == "lemonade-small"));
    assert!(
        local
            .serving_models
            .iter()
            .any(|model| model == "lemonade-small")
    );
    assert!(
        local
            .hosted_models
            .as_ref()
            .is_some_and(|models| models.iter().any(|model| model == "lemonade-small"))
    );
    Ok(())
}

#[tokio::test]
#[serial]
async fn failed_inventory_refresh_preserves_last_good_snapshot_and_advertisement() -> Result<()> {
    let server = Node::new_for_tests(super::NodeRole::Worker).await?;
    let seeded = crate::models::LocalModelInventorySnapshot {
        model_names: std::collections::HashSet::from(["last-good-model".to_string()]),
        ..Default::default()
    };
    server
        .runtime_data_collector()
        .coalesce_local_inventory_scan({
            let seeded = seeded.clone();
            move || seeded
        })
        .await?;
    server
        .set_available_models(vec!["last-good-model".to_string()])
        .await;

    let error = server
        .refresh_local_inventory_snapshot_with(|| {
            Err(crate::runtime_data::InventoryScanError::LoaderFailed(
                "forced failure".to_string(),
            ))
        })
        .await
        .expect_err("forced scan failure should reach the caller");

    assert!(error.to_string().contains("forced failure"));
    assert_eq!(
        server.runtime_data_collector().local_inventory_snapshot(),
        seeded
    );
    assert_eq!(
        server.available_models().await,
        vec!["last-good-model".to_string()]
    );

    server.close_endpoint().await;
    Ok(())
}

#[tokio::test]
async fn scan_timeout_releases_caller_while_reconciliation_finishes() -> Result<()> {
    let server = Node::new_for_tests(super::NodeRole::Worker).await?;
    server
        .set_available_models(vec!["last-good-model".to_string()])
        .await;
    let next = crate::models::LocalModelInventorySnapshot {
        model_names: std::collections::HashSet::from(["eventual-model".to_string()]),
        ..Default::default()
    };

    let timed_out = tokio::time::timeout(
        std::time::Duration::from_millis(20),
        server.refresh_local_inventory_snapshot_with({
            let next = next.clone();
            move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                Ok(next)
            }
        }),
    )
    .await;
    assert!(timed_out.is_err(), "slow scan should release its caller");

    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if server.available_models().await == vec!["eventual-model".to_string()] {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("detached scan reconciliation should finish");
    assert_eq!(
        server.runtime_data_collector().local_inventory_snapshot(),
        next
    );
    Ok(())
}

#[tokio::test]
#[serial]
async fn runtime_control_refusals_refresh_access_without_replacing_disk_edits() -> Result<()> {
    use crate::mesh::request_tier::InferenceRequestTier;
    use crate::runtime::config_state::{ApplyResult, ConfigState};

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("config.toml");
    let private_peer = make_test_endpoint_id(41);
    let tier_peer = make_test_endpoint_id(42);
    let owner = "11".repeat(32);
    std::fs::write(
        &path,
        format!(
            "[private]\nnodes = [\"{private_peer}\"]\n[request_tiers.owners]\n\"{owner}\" = \"trusted\"\n"
        ),
    )?;
    let mut node = Node::new_for_tests(super::NodeRole::Worker).await?;
    let state = ConfigState::load_fixture(&path)?;
    node.private_nodes = crate::mesh::private_nodes::PrivateNodes::manual(state.config(), &path);
    node.request_tier_owners =
        crate::mesh::request_tier::RequestTierOwners::manual(state.config(), &path);
    let hash = *state.config_hash();
    *node.config_state.lock().await = state;
    let mut peer = make_test_peer(tier_peer, None, 0);
    peer.owner_summary = verified_owner_summary(&owner);
    node.insert_test_peer_without_liveness(peer).await;
    assert!(node.is_private_node(private_peer));
    assert_eq!(
        node.peer_request_tier(tier_peer).await,
        InferenceRequestTier::Trusted
    );

    let edit = "[gpu]\nparallel = 2\n";
    std::fs::write(&path, edit)?;
    let mut invalid = plugin::MeshConfig::default();
    invalid.gpu.assignment = plugin::GpuAssignment::Pinned;
    invalid.models.push(plugin::ModelConfigEntry {
        model: "stale-test-model.gguf".into(),
        gpu_id: Some("pci:ffff:ff:1f.7".into()),
        ..Default::default()
    });
    let err = node
        .apply_runtime_config(invalid, None, 0)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("pinned GPU preflight"));
    assert!(!node.is_private_node(private_peer));
    assert_eq!(
        node.peer_request_tier(tier_peer).await,
        InferenceRequestTier::Mesh
    );
    assert_eq!(std::fs::read_to_string(&path)?, edit);

    let (result, revision, current_hash) = node
        .apply_runtime_config(plugin::MeshConfig::default(), None, 0)
        .await?;
    assert!(matches!(
        result,
        ApplyResult::RevisionConflict {
            current_revision: 0
        }
    ));
    assert_eq!((revision, current_hash), (0, hash));
    assert_eq!(std::fs::read_to_string(&path)?, edit);
    Ok(())
}
