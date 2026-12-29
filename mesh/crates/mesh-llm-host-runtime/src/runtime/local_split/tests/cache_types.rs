use super::*;
use crate::models::gguf::{GgufCompactMeta, GgufKvCacheQuant};
use crate::runtime::startup_models::chosen_cache_types;

/// What an on-demand load does with `[defaults.model_fit]` and a model's row:
/// the types it plans with must be the ones Skippy loads.
#[test]
fn an_on_demand_load_plans_with_the_cache_types_it_starts_with() {
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("model.gguf");
    write_fake_gguf_model(&model_path);
    let meta = GgufCompactMeta {
        architecture: "llama".to_string(),
        context_length: 8192,
        embedding_size: 4096,
        head_count: 32,
        kv_head_count: 8,
        layer_count: 32,
        key_length: 128,
        value_length: 128,
        ..Default::default()
    };
    let types = |k: Option<&str>, v: Option<&str>| {
        [("cache_type_k", k), ("cache_type_v", v)]
            .into_iter()
            .filter_map(|(key, value)| Some(format!("{key} = \"{}\"\n", value?)))
            .collect::<String>()
    };

    for (defaults, row, expected) in [
        // The case of a model on `auto` under node-wide types.
        (
            (Some("q8_0"), Some("q8_0")),
            (Some("auto"), Some("auto")),
            ("q8_0", "q8_0"),
        ),
        ((Some("q8_0"), Some("q4_0")), (None, None), ("q8_0", "q4_0")),
        (
            (Some("q8_0"), Some("q8_0")),
            (Some("q4_0"), Some("AUTO")),
            ("q4_0", "q8_0"),
        ),
        (
            (Some("auto"), None),
            (Some("auto"), Some("auto")),
            ("f16", "f16"),
        ),
    ] {
        let config: plugin::MeshConfig = toml::from_str(&format!(
            "[defaults.model_fit]\n{}[[models]]\nmodel = \"org/model\"\n[models.model_fit]\n{}",
            types(defaults.0, defaults.1),
            types(row.0, row.1),
        ))
        .unwrap();

        // Planning, which has the last word on what is launched.
        let (k, v) = chosen_cache_types(config.models.first(), config.defaults.as_ref());
        let planned = split_runtime_kv_bytes_per_token(&package(32), &meta, k, v).unwrap();
        // Skippy, which reads the same settings by itself.
        let loaded = skippy::resolve_skippy_config_for_selector(
            skippy::SkippyConfigResolveRequest {
                mesh_config: &config,
                model_id: "org/model",
                model_path: &model_path,
                model_bytes: 1,
                allocatable_memory_bytes: None,
                request_defaults: None,
                package_generation: None,
                compact_meta: Some(&meta),
            },
            Some("org/model"),
        )
        .unwrap()
        .model_fit;

        assert_eq!(
            (loaded.cache_type_k.as_str(), loaded.cache_type_v.as_str()),
            expected
        );
        assert_eq!((k.unwrap_or("f16"), v.unwrap_or("f16")), expected);
        assert_eq!(
            Some(planned),
            GgufKvCacheQuant::from_llama_args(expected.0, expected.1)
                .unwrap()
                .kv_cache_bytes_per_token(&meta)
        );
    }
}

/// The SDK sets a model's types in memory, where no file is read that would
/// also copy them to the flat fields.
#[test]
fn a_models_types_set_in_memory_win_over_the_node_wide_ones() {
    let config: plugin::MeshConfig =
        toml::from_str("[defaults.model_fit]\ncache_type_k = \"q8_0\"\ncache_type_v = \"q8_0\"\n")
            .unwrap();
    let mut editor = plugin::ConfigEditor::new(config);
    editor
        .upsert_model("org/model", String::new())
        .unwrap()
        .cache_types("q4_0", "f16");
    let config = editor.into_config();

    assert_eq!(
        chosen_cache_types(config.models.first(), config.defaults.as_ref()),
        (Some("q4_0"), Some("f16"))
    );
}
