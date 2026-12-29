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

/// Apply through the same transaction as a runtime_control request.
async fn apply_approval_rule(enforced: &crate::plugin::MeshConfig) -> Result<Option<String>> {
    let server = Node::new_for_tests(NodeRole::Worker).await?;
    let tmp = tempfile::tempdir()?;
    server.replace_config_state_for_test(&tmp.path().join("config.toml")).await?;
    let manager = crate::plugin::PluginManager::for_test_summaries(Vec::new());
    manager.require_operation_approvals(enforced);
    server.set_plugin_manager(manager).await;
    let config = serde_json::from_value(serde_json::json!({"plugin": [
        {"name": "rules", "command": "x", "approve_operations": ["wallet_pay"]},
    ]}))?;
    let result = server.apply_runtime_config(config, None, 0).await;
    server.close_endpoint().await;
    match result {
        Ok((crate::runtime::config_state::ApplyResult::Applied { .. }
            | crate::runtime::config_state::ApplyResult::AppliedWithRestartRequired { .. }, _, _)) => Ok(None),
        Ok(_) => anyhow::bail!("approval was not applied"),
        Err(error) => Ok(Some(error.to_string())),
    }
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
