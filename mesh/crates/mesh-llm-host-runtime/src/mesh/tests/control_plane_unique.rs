#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn control_plane_legacy_compat_new_client_prefers_control_alpn() -> Result<()> {
    use crate::proto::node::OwnerControlRequest;

    let owner_keypair = test_owner_keypair(0xa3, 0xa4);
    let tmp = std::env::temp_dir().join(format!(
        "mesh-llm-control-plane-prefers-control-{}",
        rand::random::<u64>()
    ));
    std::fs::create_dir_all(&tmp).ok();

    let (server, _secret_key, _config_path) =
        start_owner_control_test_server(&owner_keypair, &tmp).await?;
    let control_addr = Node::decode_invite_token(
        &server
            .control_endpoint()
            .await
            .expect("owner-controlled node should expose control endpoint"),
    )?;

    let wrong_alpn_client = Endpoint::builder(iroh::endpoint::presets::Minimal)
        .secret_key(SecretKey::generate())
        .alpns(vec![ALPN_CONTROL_V2.to_vec(), ALPN_V1.to_vec()])
        .relay_mode(iroh::endpoint::RelayMode::Disabled)
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))?
        .bind()
        .await?;
    assert!(
        wrong_alpn_client
            .connect(control_addr.clone(), ALPN_V1)
            .await
            .is_err()
    );

    let (_endpoint, mut send, mut recv, requester_id) =
        open_owner_control_stream(&server, &owner_keypair).await?;
    write_len_prefixed(
        &mut send,
        &crate::proto::node::OwnerControlEnvelope {
            r#gen: NODE_PROTOCOL_GENERATION,
            handshake: None,
            request: Some(OwnerControlRequest {
                request_id: 41,
                get_config: Some(crate::proto::node::OwnerControlGetConfigRequest {
                    requester_node_id: requester_id.as_bytes().to_vec(),
                    target_node_id: server.id().as_bytes().to_vec(),
                }),
                watch_config: None,
                apply_config: None,
                refresh_inventory: None,
                load_model: None,
                unload_model: None,
                ensure_model: None,
                drain_model: None,
                kv_cache: None,
                get_status: None,
                watch_status: None,
            }),
            response: None,
            error: None,
        }
        .encode_to_vec(),
    )
    .await?;

    let envelope = read_owner_control_envelope(&mut recv).await?;
    let snapshot = envelope
        .response
        .expect("owner-control request should receive response")
        .get_config
        .expect("response should carry get_config result")
        .snapshot
        .expect("get_config should return initial snapshot");
    assert_eq!(snapshot.node_id, server.id().as_bytes().to_vec());

    server.shutdown_control_listener().await;
    std::fs::remove_dir_all(&tmp).ok();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn control_plane_legacy_compat_control_alpn_rejects_legacy_frames() -> Result<()> {
    let owner_keypair = test_owner_keypair(0xa5, 0xa6);
    let tmp = std::env::temp_dir().join(format!(
        "mesh-llm-control-plane-legacy-json-{}",
        rand::random::<u64>()
    ));
    std::fs::create_dir_all(&tmp).ok();

    let (server, _secret_key, _config_path) =
        start_owner_control_test_server(&owner_keypair, &tmp).await?;
    let control_addr = Node::decode_invite_token(
        &server
            .control_endpoint()
            .await
            .expect("owner-controlled node should expose control endpoint"),
    )?;

    let client = Endpoint::builder(iroh::endpoint::presets::Minimal)
        .secret_key(SecretKey::generate())
        .alpns(vec![ALPN_CONTROL_V2.to_vec()])
        .relay_mode(iroh::endpoint::RelayMode::Disabled)
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))?
        .bind()
        .await?;
    let conn = client.connect(control_addr, ALPN_CONTROL_V2).await?;
    let (mut send, mut recv) = conn.open_bi().await?;
    write_len_prefixed(&mut send, br#"{"request_id":7,"command":"GetConfig"}"#).await?;

    let rejection = read_owner_control_envelope(&mut recv).await?;
    assert_eq!(
        crate::proto::node::OwnerControlErrorCode::try_from(
            rejection.error.expect("legacy json should be rejected").code,
        )
        .unwrap(),
        crate::proto::node::OwnerControlErrorCode::LegacyJsonUnsupported
    );

    server.shutdown_control_listener().await;
    std::fs::remove_dir_all(&tmp).ok();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn control_plane_validation_error_preserves_request_id() -> Result<()> {
    let owner_keypair = test_owner_keypair(0xb5, 0xb6);
    let tmp = std::env::temp_dir().join(format!(
        "mesh-llm-control-plane-invalid-command-{}",
        rand::random::<u64>()
    ));
    std::fs::create_dir_all(&tmp).ok();

    let (server, _secret_key, _config_path) =
        start_owner_control_test_server(&owner_keypair, &tmp).await?;
    let (_endpoint, mut send, mut recv, _endpoint_id) =
        open_owner_control_stream(&server, &owner_keypair).await?;
    write_len_prefixed(
        &mut send,
        &crate::proto::node::OwnerControlEnvelope {
            r#gen: NODE_PROTOCOL_GENERATION,
            handshake: None,
            request: Some(crate::proto::node::OwnerControlRequest {
                request_id: 7,
                get_config: None,
                watch_config: None,
                apply_config: None,
                refresh_inventory: None,
                load_model: None,
                unload_model: None,
                ensure_model: None,
                drain_model: None,
                kv_cache: None,
                get_status: None,
                watch_status: None,
            }),
            response: None,
            error: None,
        }
        .encode_to_vec(),
    )
    .await?;

    let rejection = read_owner_control_envelope(&mut recv).await?;
    let error = rejection
        .error
        .expect("invalid command should be rejected with an error envelope");
    assert_eq!(
        crate::proto::node::OwnerControlErrorCode::try_from(error.code).unwrap(),
        crate::proto::node::OwnerControlErrorCode::UnknownCommand
    );
    assert_eq!(error.request_id, Some(7));

    server.shutdown_control_listener().await;
    std::fs::remove_dir_all(&tmp).ok();
    Ok(())
}

#[test]
fn pinned_gpu_runtime_push_rejects_invalid_pushed_pinned_config_before_apply() {
    let config = crate::plugin::MeshConfig {
        gpu: crate::plugin::GpuConfig {
            assignment: crate::plugin::GpuAssignment::Pinned,
            ..Default::default()
        },
        models: vec![crate::plugin::ModelConfigEntry {
            model: "Qwen3-8B-Q4_K_M".into(),
            mmproj: None,
            ctx_size: Some(8192),
            gpu_id: Some("pci:0000:b3:00.0".into()),
            parallel: None,
            cache_type_k: None,
            cache_type_v: None,
            batch: None,
            ubatch: None,
            flash_attention: None,
            ..Default::default()
        }],
        ..crate::plugin::MeshConfig::default()
    };
    let gpus = vec![crate::system::hardware::GpuFacts {
        index: 0,
        display_name: "GPU 0".into(),
        backend_device: Some("CUDA0".into()),
        vram_bytes: 24_000_000_000,
        reserved_bytes: None,
        mem_bandwidth_gbps: None,
        compute_tflops_fp32: None,
        compute_tflops_fp16: None,
        unified_memory: false,
        stable_id: Some("pci:0000:65:00.0".into()),
        pci_bdf: None,
        vendor_uuid: None,
        metal_registry_id: None,
        dxgi_luid: None,
        pnp_instance_id: None,
    }];

    let err = preflight_pushed_config_for_current_node_with_gpus(&config, &[], &[], &gpus).unwrap_err();
    let message = format!("{err:#}");

    assert!(message.contains("failed pinned GPU preflight"));
    assert!(message.contains("did not match any available pinnable GPU"));
}

#[test]
fn pinned_gpu_runtime_push_accepts_valid_pushed_pinned_config() {
    let config = crate::plugin::MeshConfig {
        gpu: crate::plugin::GpuConfig {
            assignment: crate::plugin::GpuAssignment::Pinned,
            ..Default::default()
        },
        models: vec![crate::plugin::ModelConfigEntry {
            model: "Qwen3-8B-Q4_K_M".into(),
            mmproj: None,
            ctx_size: Some(8192),
            gpu_id: Some("uuid:GPU-123".into()),
            parallel: None,
            cache_type_k: None,
            cache_type_v: None,
            batch: None,
            ubatch: None,
            flash_attention: None,
            ..Default::default()
        }],
        ..crate::plugin::MeshConfig::default()
    };
    let gpus = vec![crate::system::hardware::GpuFacts {
        index: 3,
        display_name: "GPU 3".into(),
        backend_device: Some("CUDA3".into()),
        vram_bytes: 24_000_000_000,
        reserved_bytes: None,
        mem_bandwidth_gbps: None,
        compute_tflops_fp32: None,
        compute_tflops_fp16: None,
        unified_memory: false,
        stable_id: Some("uuid:GPU-123".into()),
        pci_bdf: None,
        vendor_uuid: None,
        metal_registry_id: None,
        dxgi_luid: None,
        pnp_instance_id: None,
    }];

    preflight_pushed_config_for_current_node_with_gpus(&config, &[], &[], &gpus).unwrap();
}

#[test]
fn pinned_gpu_runtime_push_rejects_resolved_gpu_without_backend_device() {
    let config = crate::plugin::MeshConfig {
        gpu: crate::plugin::GpuConfig {
            assignment: crate::plugin::GpuAssignment::Pinned,
            ..Default::default()
        },
        models: vec![crate::plugin::ModelConfigEntry {
            model: "Qwen3-8B-Q4_K_M".into(),
            mmproj: None,
            ctx_size: Some(8192),
            gpu_id: Some("uuid:GPU-123".into()),
            parallel: None,
            cache_type_k: None,
            cache_type_v: None,
            batch: None,
            ubatch: None,
            flash_attention: None,
            ..Default::default()
        }],
        ..crate::plugin::MeshConfig::default()
    };
    let gpus = vec![crate::system::hardware::GpuFacts {
        index: 3,
        display_name: "GPU 3".into(),
        backend_device: None,
        vram_bytes: 24_000_000_000,
        reserved_bytes: None,
        mem_bandwidth_gbps: None,
        compute_tflops_fp32: None,
        compute_tflops_fp16: None,
        unified_memory: false,
        stable_id: Some("uuid:GPU-123".into()),
        pci_bdf: None,
        vendor_uuid: None,
        metal_registry_id: None,
        dxgi_luid: None,
        pnp_instance_id: None,
    }];

    let err = preflight_pushed_config_for_current_node_with_gpus(&config, &[], &[], &gpus).unwrap_err();
    let message = format!("{err:#}");

    assert!(message.contains("failed pinned GPU preflight"));
    assert!(message.contains("without a backend_device"));
}

#[test]
fn a_pushed_config_with_an_unknown_approval_name_is_refused() {
    // An empty store, whatever the builder's environment names.
    let store = tempfile::tempdir().unwrap();
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::a_pushed_config_with_an_unknown_approval_name_is_refused"
        ),
        "MESH_LLM_PLUGIN_DIR",
        store.path().to_str().unwrap(),
    ) {
        return;
    }
    let config: crate::plugin::MeshConfig = serde_json::from_value(serde_json::json!({
        "plugin": [{"name": "rules", "approve_operations": ["wallet_pya"]}],
    }))
    .unwrap();
    let error = preflight_pushed_config_for_current_node_with_gpus(&config, &[], &[], &[]).unwrap_err();
    assert!(error.to_string().contains("'wallet_pya'"), "{error:#}");
}

#[test]
fn a_rule_still_enforced_can_be_put_back_while_the_store_is_unreadable() {
    use crate::mesh::node_requirements::preflight_pushed_config_for_current_node_with_gpus;
    use crate::plugin::{MeshConfig, PluginManager};
    let store = tempfile::tempdir().unwrap();
    let broken = store.path().join("broken");
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::write(broken.join("plugin-install.json"), "not json").unwrap();
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::a_rule_still_enforced_can_be_put_back_while_the_store_is_unreadable"
        ),
        "MESH_LLM_PLUGIN_DIR",
        store.path().to_str().unwrap(),
    ) {
        return;
    }
    // One rule and no binding: nothing but the node's own memory lists it.
    let rule = |approver: &str, operation: &str| -> MeshConfig {
        serde_json::from_value(serde_json::json!({"plugin": [
            {"name": approver, "command": "x", "approve_operations": [operation]},
        ]}))
        .unwrap()
    };
    let pushed = rule("rules", "wallet_pay");
    let manager = PluginManager::for_test_summaries(Vec::new());
    manager.require_operation_approvals(&pushed);
    manager.require_operation_approvals(&MeshConfig::default());
    let preflight = |config: &MeshConfig, enforced: &[(String, String)]| {
        preflight_pushed_config_for_current_node_with_gpus(config, &[], enforced, &[])
    };

    preflight(&pushed, &manager.enforced_approvals()).unwrap();
    preflight(&pushed, &[]).unwrap_err();
    for (approver, operation) in [("rules", "wallet_pya"), ("other", "wallet_pay")] {
        preflight(&rule(approver, operation), &manager.enforced_approvals()).unwrap_err();
    }
}

/// Pushes a config with one approval rule through the owner-control apply
/// handler of a node whose plugins enforce `enforced`.
async fn apply_approval_rule(enforced: &crate::plugin::MeshConfig) -> Result<Option<String>> {
    use crate::proto::node::{
        NodeConfigSnapshot, OwnerControlApplyConfigRequest, OwnerControlPluginArguments,
        OwnerControlPluginCommandApproval, OwnerControlRequest,
    };

    let owner_keypair = test_owner_keypair(0xa7, 0xa8);
    let tmp = tempfile::tempdir()?;
    let (server, _secret_key, _config_path) =
        start_owner_control_test_server(&owner_keypair, tmp.path()).await?;
    let manager = crate::plugin::PluginManager::for_test_summaries(Vec::new());
    manager.require_operation_approvals(enforced);
    server.set_plugin_manager(manager).await;

    let (_endpoint, mut send, mut recv, requester_id) =
        open_owner_control_stream(&server, &owner_keypair).await?;
    let config_toml =
        "[[plugin]]\nname = \"rules\"\ncommand = \"x\"\napprove_operations = [\"wallet_pay\"]\n";
    write_len_prefixed(
        &mut send,
        &crate::proto::node::OwnerControlEnvelope {
            r#gen: NODE_PROTOCOL_GENERATION,
            handshake: None,
            request: Some(OwnerControlRequest {
                apply_config: Some(OwnerControlApplyConfigRequest {
                    requester_node_id: requester_id.as_bytes().to_vec(),
                    target_node_id: server.id().as_bytes().to_vec(),
                    expected_revision: 0,
                    config: Some(NodeConfigSnapshot {
                        version: 1,
                        gpu: None,
                        models: vec![],
                        plugins: vec![],
                        config_toml: Some(config_toml.to_string()),
                        mesh_requirements: None,
                        lifecycle_log_parser: None,
                    }),
                    plugin_command_approvals: vec![OwnerControlPluginCommandApproval {
                        plugin: "rules".to_string(),
                        command: "x".to_string(),
                        invocation: Some(OwnerControlPluginArguments { args: vec![] }),
                    }],
                }),
                ..owner_control_request(31)
            }),
            response: None,
            error: None,
        }
        .encode_to_vec(),
    )
    .await?;
    let envelope = read_owner_control_envelope(&mut recv).await?;
    server.shutdown_control_listener().await;
    if let Some(error) = envelope.error {
        return Ok(Some(error.message));
    }
    let applied = envelope.response.and_then(|response| response.apply_config);
    assert!(applied.expect("apply should return apply_config").success);
    Ok(None)
}

#[test]
fn the_apply_handler_puts_back_a_rule_the_node_still_enforces() -> Result<()> {
    let store = tempfile::tempdir()?;
    let broken = store.path().join("broken");
    std::fs::create_dir_all(&broken)?;
    std::fs::write(broken.join("plugin-install.json"), "not json")?;
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::the_apply_handler_puts_back_a_rule_the_node_still_enforces"
        ),
        "MESH_LLM_PLUGIN_DIR",
        store.path().to_str().unwrap(),
    ) {
        return Ok(());
    }
    let enforced: crate::plugin::MeshConfig = serde_json::from_value(serde_json::json!({"plugin": [
        {"name": "rules", "command": "x", "approve_operations": ["wallet_pay"]},
    ]}))?;
    tokio::runtime::Runtime::new()?.block_on(async {
        assert_eq!(apply_approval_rule(&enforced).await?, None);
        let refused = apply_approval_rule(&crate::plugin::MeshConfig::default()).await?;
        let refused = refused.expect("an unknown name is refused");
        assert!(refused.contains("wallet_pay"), "{refused}");
        Ok(())
    })
}
