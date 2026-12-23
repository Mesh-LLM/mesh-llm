use std::io::Write;
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

use crate::SkippyPackageIdentity;
use mesh_llm_config::MeshConfig;

pub(super) fn push_gguf_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

pub(super) fn push_u32_kv(bytes: &mut Vec<u8>, key: &str, value: u32) {
    push_gguf_string(bytes, key);
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&value.to_le_bytes());
}

pub(super) fn push_string_kv(bytes: &mut Vec<u8>, key: &str, value: &str) {
    push_gguf_string(bytes, key);
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_string(bytes, value);
}

/// A DFlash draft header with a string array and a scalar array ahead of
/// `dflash.block_size`, as converters write the tokenizer first.
pub(super) fn temp_dflash_draft_file(block_size: Option<u32>) -> NamedTempFile {
    temp_draft_file(block_size, None, &[])
}

/// A DSpark draft: a DFlash draft header with a Markov head after one other
/// tensor, and `dflash.sample_from_anchor` when given.
pub(super) fn temp_dspark_draft_file(
    block_size: u32,
    sample_from_anchor: Option<bool>,
) -> NamedTempFile {
    temp_draft_file(
        Some(block_size),
        sample_from_anchor,
        &["token_embd.weight", "markov_w1.weight"],
    )
}

fn temp_draft_file(
    block_size: Option<u32>,
    sample_from_anchor: Option<bool>,
    tensor_names: &[&str],
) -> NamedTempFile {
    const BOOL: u32 = 7;
    const STRING: u32 = 8;
    const ARRAY: u32 = 9;
    let entries = 3 + u64::from(block_size.is_some()) + u64::from(sample_from_anchor.is_some());
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&entries.to_le_bytes());
    push_string_kv(&mut bytes, "general.architecture", "dflash");
    push_gguf_string(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&ARRAY.to_le_bytes());
    bytes.extend_from_slice(&STRING.to_le_bytes());
    bytes.extend_from_slice(&2u64.to_le_bytes());
    push_gguf_string(&mut bytes, "<mask>");
    push_gguf_string(&mut bytes, "hello");
    push_gguf_string(&mut bytes, "dflash.target_layers");
    bytes.extend_from_slice(&ARRAY.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&2u64.to_le_bytes());
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&30u32.to_le_bytes());
    if let Some(block_size) = block_size {
        push_u32_kv(&mut bytes, "dflash.block_size", block_size);
    }
    if let Some(sample_from_anchor) = sample_from_anchor {
        push_gguf_string(&mut bytes, "dflash.sample_from_anchor");
        bytes.extend_from_slice(&BOOL.to_le_bytes());
        bytes.push(u8::from(sample_from_anchor));
    }
    for name in tensor_names {
        push_gguf_string(&mut bytes, name);
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
    }
    let mut file = NamedTempFile::new().expect("temp draft file");
    file.write_all(&bytes).expect("write fake draft");
    file.flush().expect("flush fake draft");
    file
}

pub(super) fn temp_model_file() -> NamedTempFile {
    temp_model_file_with_tensor_names(&[], None)
}

pub(super) fn temp_model_file_with_architecture(architecture: &str) -> NamedTempFile {
    temp_model_file_with_architecture_and_tensor_names(architecture, &[], None)
}

pub(super) fn temp_model_file_with_tensor_names(
    tensor_names: &[&str],
    nextn_predict_layers: Option<u32>,
) -> NamedTempFile {
    temp_model_file_with_architecture_and_tensor_names("llama", tensor_names, nextn_predict_layers)
}

pub(super) fn temp_model_file_with_architecture_and_tensor_names(
    architecture: &str,
    tensor_names: &[&str],
    nextn_predict_layers: Option<u32>,
) -> NamedTempFile {
    let mut file = NamedTempFile::new().expect("temp model file");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&(tensor_names.len() as i64).to_le_bytes());
    bytes.extend_from_slice(&(8 + i64::from(nextn_predict_layers.is_some())).to_le_bytes());
    push_string_kv(&mut bytes, "general.architecture", architecture);
    push_string_kv(&mut bytes, "tokenizer.ggml.model", "gpt2");
    push_u32_kv(&mut bytes, "llama.context_length", 8192);
    push_u32_kv(&mut bytes, "llama.embedding_length", 4096);
    push_u32_kv(&mut bytes, "llama.block_count", 24);
    push_u32_kv(&mut bytes, "llama.attention.head_count", 32);
    push_u32_kv(&mut bytes, "llama.attention.head_count_kv", 8);
    push_u32_kv(&mut bytes, "llama.attention.key_length", 128);
    if let Some(value) = nextn_predict_layers {
        push_u32_kv(&mut bytes, "llama.nextn_predict_layers", value);
    }
    for name in tensor_names {
        push_gguf_string(&mut bytes, name);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
    }
    file.write_all(&bytes).expect("write fake gguf");
    file.flush().expect("flush fake gguf");
    file
}

/// Header metadata of a target model, as the GGUF scanner reports it.
pub(super) fn target_meta(
    architecture: &str,
    block_count: u32,
    embedding: u32,
    experts: u32,
) -> skippy_model_artifact::gguf::GgufCompactMeta {
    skippy_model_artifact::gguf::GgufCompactMeta {
        architecture: architecture.to_string(),
        layer_count: block_count,
        embedding_size: embedding,
        expert_count: experts,
        ..Default::default()
    }
}

/// `meta` with `general.basename` and `general.name` set to `name`.
pub(super) fn named(
    mut meta: skippy_model_artifact::gguf::GgufCompactMeta,
    name: &str,
) -> skippy_model_artifact::gguf::GgufCompactMeta {
    meta.basename = Some(name.to_string());
    meta.name = Some(name.to_string());
    meta
}

pub(super) fn parse_config(toml: &str) -> MeshConfig {
    toml::from_str(toml).expect("config should parse")
}

pub(super) fn toml_path(path: &Path) -> String {
    toml::Value::String(path.to_string_lossy().into_owned()).to_string()
}

pub(super) fn fake_package_identity(layer_count: u32) -> SkippyPackageIdentity {
    SkippyPackageIdentity {
        package_ref: "gguf:///models/qwen.gguf".to_string(),
        manifest_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            .to_string(),
        source_model_path: PathBuf::from("/models/qwen.gguf"),
        source_model_sha256: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
            .to_string(),
        source_model_bytes: 1234,
        source_files: Vec::new(),
        layer_weight_bytes: Vec::new(),
        layer_count,
        activation_width: 4096,
        tensor_count: 100,
        generation: None,
        publisher_defaults: None,
    }
}

pub(super) fn fake_hf_package_identity(layer_count: u32) -> SkippyPackageIdentity {
    let mut package = fake_package_identity(layer_count);
    package.package_ref = "hf://meshllm/Qwen3-8B-Q4_K_M-layers".to_string();
    package
}

/// JSON representation of a stage config with time-varying identifiers
/// removed, so two configs built moments apart can be compared for
/// deterministic content differences.
pub(super) fn stage_config_stable_json(config: &skippy_protocol::StageConfig) -> serde_json::Value {
    let mut json = serde_json::to_value(config).expect("stage config json");
    if let Some(object) = json.as_object_mut() {
        object.remove("run_id");
        object.remove("topology_id");
    }
    json
}
