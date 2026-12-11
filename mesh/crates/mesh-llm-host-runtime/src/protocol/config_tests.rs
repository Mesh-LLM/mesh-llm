use super::*;
use crate::plugin::{
    GpuAssignment, GpuConfig, HardwareConfig, ModelConfigEntry, PluginConfigEntry,
};

#[test]
fn config_sync_full_config_roundtrip() {
    let config = crate::plugin::MeshConfig {
        source_directory: None,
        version: Some(1),
        gpu: GpuConfig {
            host_ram_offload: None,
            assignment: GpuAssignment::Pinned,
            parallel: None,
        },
        mesh_requirements: Default::default(),
        owner_control: Default::default(),
        private: Default::default(),
        request_tiers: Default::default(),
        telemetry: Default::default(),
        analytics: Default::default(),
        updates: mesh_llm_config::UpdatesConfig {
            check: Some(false),
            ..Default::default()
        },
        network: Default::default(),
        downloads: mesh_llm_config::DownloadsConfig {
            sources: vec![
                mesh_llm_config::DownloadSourceKind::Bittorrent,
                mesh_llm_config::DownloadSourceKind::Huggingface,
            ],
            bittorrent: mesh_llm_config::BitTorrentDownloadsConfig {
                enabled: true,
                enable_dht: Some(true),
                max_upload_bytes_per_sec: Some(1_048_576),
                stall_timeout_secs: Some(45),
                indexes: vec![mesh_llm_config::TorrentIndexConfig {
                    name: Some("corp-mirror".to_string()),
                    kind: mesh_llm_config::TorrentIndexKind::JsonIndex,
                    enabled: true,
                    url: Some("https://mirror.example.com/torrents.json".to_string()),
                }],
            },
        },
        defaults: None,
        runtime: Default::default(),
        models: vec![ModelConfigEntry {
            model: "Qwen3-8B.gguf".to_string(),
            mmproj: Some("mm.gguf".to_string()),
            ctx_size: Some(8192),
            gpu_id: None,
            parallel: None,
            cache_type_k: None,
            cache_type_v: None,
            batch: None,
            ubatch: None,
            flash_attention: None,
            hardware: Some(HardwareConfig {
                device: Some("pci:0000:65:00.0".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        }],
        plugins: vec![PluginConfigEntry {
            operation_bindings: Vec::new(),
            name: "demo".to_string(),
            enabled: Some(true),
            web_ui_enabled: Some(false),
            web_ui_primary_tab: Some(true),
            allow_peer_blocks: Some(true),
            allow_inference_observation: None,
            exclusive_gpu: None,
            openai_exchange_grant: None,
            command: Some("mesh-llm".to_string()),
            args: vec!["--plugin".to_string()],
            models: None,
            settings: Default::default(),
            startup: Default::default(),
        }],
        logging: Default::default(),
        receipts: mesh_llm_config::ReceiptsConfig {
            enabled: true,
            audit: true,
            require: true,
            offline: true,
            audit_one_in: Some(3),
            audit_threads: Some(4),
        },
        extra: Default::default(),
    };
    let snapshot = mesh_config_to_proto(&config);
    let restored = proto_config_to_mesh(&snapshot);
    assert_eq!(restored.receipts, config.receipts);
    assert_eq!(restored.downloads, config.downloads);
    assert_eq!(restored.updates.check, Some(false));
    assert_eq!(restored.version, config.version);
    assert_eq!(restored.models.len(), 1);
    assert_eq!(restored.models[0].model, "Qwen3-8B.gguf");
    assert_eq!(restored.models[0].mmproj.as_deref(), Some("mm.gguf"));
    assert_eq!(restored.models[0].ctx_size, Some(8192));
    assert_eq!(
        restored.models[0].gpu_id.as_deref(),
        Some("pci:0000:65:00.0")
    );
    assert_eq!(
        restored.models[0]
            .hardware
            .as_ref()
            .and_then(|hardware| hardware.device.as_deref()),
        Some("pci:0000:65:00.0")
    );
    assert_eq!(restored.plugins.len(), 1);
    assert_eq!(restored.plugins[0].name, "demo");
    assert_eq!(restored.plugins[0].enabled, Some(true));
    assert_eq!(restored.plugins[0].web_ui_enabled, Some(false));
    assert_eq!(restored.plugins[0].web_ui_primary_tab, Some(true));
    assert_eq!(restored.plugins[0].allow_peer_blocks, Some(true));
    assert_eq!(restored.plugins[0].command.as_deref(), Some("mesh-llm"));
    assert_eq!(restored.plugins[0].args, vec!["--plugin"]);
}

#[test]
fn config_sync_snapshot_leaves_out_the_update_check_override() {
    let mut config = crate::plugin::MeshConfig::default();
    config.updates.check_override = Some(false);

    let restored = proto_config_to_mesh(&mesh_config_to_proto(&config));

    assert_eq!(restored.updates.check, None);
    assert_eq!(restored.updates.check_override, None);
    assert!(restored.updates.check_enabled());
}
