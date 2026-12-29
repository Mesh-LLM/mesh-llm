pub use mesh_llm_types::models::capabilities::{
    CapabilityLevel, ModelCapabilities, merge_config_signals, merge_name_signals,
    merge_sibling_signals,
};

use super::build_hf_tokio_api;
use super::remote_catalog;
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RuntimeMediaCapabilityEvidence {
    pub vision_projector_loaded: bool,
    pub audio_projector_loaded: bool,
}

pub async fn runtime_media_capability_evidence(
    projector_path: Option<PathBuf>,
) -> RuntimeMediaCapabilityEvidence {
    match tokio::task::spawn_blocking(move || {
        scan_runtime_media_capability_evidence(projector_path)
    })
    .await
    {
        Ok(evidence) => evidence,
        Err(error) => {
            tracing::warn!(%error, "projector metadata scan task failed");
            RuntimeMediaCapabilityEvidence::default()
        }
    }
}

fn scan_runtime_media_capability_evidence(
    projector_path: Option<PathBuf>,
) -> RuntimeMediaCapabilityEvidence {
    let Some(projector_path) = projector_path else {
        return RuntimeMediaCapabilityEvidence::default();
    };
    let projector_meta =
        skippy_model_artifact::gguf::scan_gguf_projector_meta(Path::new(&projector_path));
    RuntimeMediaCapabilityEvidence {
        vision_projector_loaded: projector_meta
            .and_then(|meta| meta.has_vision_encoder)
            .unwrap_or(true),
        audio_projector_loaded: projector_meta
            .and_then(|meta| meta.has_audio_encoder)
            .unwrap_or(false),
    }
}

pub fn infer_remote_catalog_capabilities(
    model: &remote_catalog::RemoteCatalogModel,
) -> ModelCapabilities {
    let mut caps = ModelCapabilities::default();
    if model.mmproj.is_some() {
        caps.vision = CapabilityLevel::Supported;
        caps.multimodal = true;
    }
    caps = merge_name_signals(
        caps,
        &[
            model.name.as_str(),
            model.file.as_str(),
            model.description.as_deref().unwrap_or_default(),
        ],
    );
    caps.normalize()
}

pub fn infer_local_model_capabilities(model_name: &str, path: &Path) -> ModelCapabilities {
    let mut caps = ModelCapabilities::default();
    caps = merge_name_signals(
        caps,
        &[
            model_name,
            path.file_name()
                .and_then(|value| value.to_str())
                .unwrap_or_default(),
        ],
    );
    for config in read_local_metadata_jsons(path) {
        caps = merge_config_signals(caps, &config);
    }
    caps.normalize()
}

pub fn runtime_verified_model_capabilities(
    model_name: &str,
    path: &Path,
    evidence: RuntimeMediaCapabilityEvidence,
) -> ModelCapabilities {
    let mut caps = infer_local_model_capabilities(model_name, path);
    if super::gguf::scan_gguf_chat_template(path)
        .is_some_and(|template| chat_template_signals_reasoning(&template))
    {
        caps.upgrade_reasoning(CapabilityLevel::Supported);
    }
    runtime_verified_capabilities_from_static(caps, evidence)
}

/// Markers a chat template only carries for a model that can open a thinking
/// block: `<think>` (Qwen3, DeepSeek-R1), the `enable_thinking` switch (Qwen3,
/// Gemma 4), `reasoning_content` round-tripping, Gemma 4's `<|think|>` and
/// Harmony's `<|channel|>`. A bare GGUF's name and sidecars may say nothing,
/// so the template it embeds is the evidence left.
const REASONING_TEMPLATE_MARKERS: [&str; 5] = [
    "<think>",
    "enable_thinking",
    "reasoning_content",
    "<|think|>",
    "<|channel|>",
];

fn chat_template_signals_reasoning(template: &str) -> bool {
    REASONING_TEMPLATE_MARKERS
        .iter()
        .any(|marker| template.contains(marker))
}

pub fn runtime_verified_capabilities_from_static(
    mut caps: ModelCapabilities,
    evidence: RuntimeMediaCapabilityEvidence,
) -> ModelCapabilities {
    if evidence.vision_projector_loaded {
        caps.vision = CapabilityLevel::Supported;
        caps.multimodal = true;
    } else {
        caps.vision = CapabilityLevel::None;
        if caps.audio == CapabilityLevel::None {
            caps.multimodal = false;
        }
    }
    if evidence.audio_projector_loaded {
        caps.audio = CapabilityLevel::Supported;
        caps.multimodal = true;
    }
    caps.normalize()
}

pub async fn infer_remote_hf_capabilities(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    siblings: Option<&[String]>,
) -> ModelCapabilities {
    let metadata = fetch_remote_hf_metadata_jsons(repo, revision).await;
    infer_remote_hf_capabilities_with_metadata(repo, file, siblings, &metadata)
}

pub fn infer_remote_hf_capabilities_with_metadata(
    repo: &str,
    file: &str,
    siblings: Option<&[String]>,
    metadata: &[Value],
) -> ModelCapabilities {
    let mut caps = ModelCapabilities::default();
    caps = merge_name_signals(caps, &[repo, file]);
    if let Some(files) = siblings {
        caps = merge_sibling_signals(caps, files.iter().map(String::as_str));
    }
    for config in metadata {
        caps = merge_config_signals(caps, config);
    }
    caps.normalize()
}

fn read_local_metadata_jsons(path: &Path) -> Vec<Value> {
    let mut values = Vec::new();
    for dir in path.ancestors().skip(1).take(6) {
        for name in ["config.json", "tokenizer_config.json", "chat_template.json"] {
            let candidate = dir.join(name);
            if !candidate.is_file() {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&candidate) else {
                continue;
            };
            if let Ok(value) = serde_json::from_str(&text) {
                values.push(value);
            }
        }
    }
    values
}

pub async fn fetch_remote_hf_metadata_jsons(repo: &str, revision: Option<&str>) -> Vec<Value> {
    let Some(api) = build_hf_tokio_api(false).ok() else {
        return Vec::new();
    };
    let revision = revision.unwrap_or("main").to_string();
    let config = fetch_remote_json_with_api(
        api.clone(),
        repo.to_string(),
        revision.clone(),
        "config.json",
    );
    let tokenizer = fetch_remote_json_with_api(
        api.clone(),
        repo.to_string(),
        revision.clone(),
        "tokenizer_config.json",
    );
    let chat_template =
        fetch_remote_json_with_api(api, repo.to_string(), revision, "chat_template.json");

    let (config, tokenizer, chat_template) = tokio::join!(config, tokenizer, chat_template);
    let mut values = Vec::new();
    for value in [config, tokenizer, chat_template].into_iter().flatten() {
        values.push(value);
    }
    values
}

async fn fetch_remote_json_with_api(
    api: hf_hub::HFClient,
    repo: String,
    revision: String,
    file: &'static str,
) -> Option<Value> {
    let (owner, name) = repo.split_once('/').unwrap_or(("", repo.as_str()));
    let path = api
        .model(owner, name)
        .download_file()
        .filename(file.to_string())
        .revision(revision)
        .send()
        .await
        .ok()?;
    let text = tokio::fs::read_to_string(path).await.ok()?;
    serde_json::from_str(&text).ok()
}

#[cfg(test)]
mod tests {
    use super::{
        CapabilityLevel, ModelCapabilities, RuntimeMediaCapabilityEvidence,
        chat_template_signals_reasoning, runtime_verified_capabilities_from_static,
        runtime_verified_model_capabilities,
    };
    use std::path::Path;

    // Excerpts of the templates embedded in real GGUFs.
    const QWEN3_TEMPLATE_TAIL: &str = r"{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}";
    const QWEN3_HISTORY_LINE: &str = r"{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}";
    const GEMMA4_SYSTEM_TURN: &str = r"{%- if enable_thinking is defined and enable_thinking -%}
        {{- '<|think|>' -}}";
    const HARMONY_ANALYSIS: &str = r#"{{- "<|start|>assistant<|channel|>analysis<|message|>" + message.thinking + "<|end|>" }}"#;
    const QWEN25_TEMPLATE: &str = r#"{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}
    {%- endif %}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query." }}
{%- endif %}
        {{- '\n</tool_response>' }}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"#;
    const LLAMA31_TAIL: &str = r#"        {{- "<|eot_id|>" }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}"#;
    const SMOLLM2_TEMPLATE: &str = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

    #[test]
    fn thinking_templates_signal_reasoning() {
        for template in [
            QWEN3_TEMPLATE_TAIL,
            QWEN3_HISTORY_LINE,
            GEMMA4_SYSTEM_TURN,
            HARMONY_ANALYSIS,
        ] {
            assert!(chat_template_signals_reasoning(template), "{template}");
        }
    }

    #[test]
    fn plain_chat_templates_do_not_signal_reasoning() {
        for template in [QWEN25_TEMPLATE, LLAMA31_TAIL, SMOLLM2_TEMPLATE] {
            assert!(!chat_template_signals_reasoning(template), "{template}");
        }
    }

    #[test]
    fn a_bare_gguf_with_a_thinking_template_is_served_as_reasoning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let qwen3 = dir.path().join("Qwen3-0.6B-Q8_0.gguf");
        let qwen25 = dir.path().join("qwen2.5-0.5b-instruct-q8_0.gguf");
        std::fs::write(&qwen3, gguf_with_template(QWEN3_TEMPLATE_TAIL)).expect("write");
        std::fs::write(&qwen25, gguf_with_template(QWEN25_TEMPLATE)).expect("write");
        let served = |name: &str, path: &Path| {
            runtime_verified_model_capabilities(
                name,
                path,
                RuntimeMediaCapabilityEvidence::default(),
            )
            .reasoning
        };

        assert_eq!(
            served("Qwen3-0.6B-Q8_0", &qwen3),
            CapabilityLevel::Supported
        );
        assert_eq!(
            served("qwen2.5-0.5b-instruct-q8_0", &qwen25),
            CapabilityLevel::None
        );
    }

    /// A metadata-only GGUF whose one key is the embedded chat template.
    fn gguf_with_template(template: &str) -> Vec<u8> {
        let key = "tokenizer.chat_template";
        let mut bytes = Vec::from(*b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key.as_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(template.len() as u64).to_le_bytes());
        bytes.extend_from_slice(template.as_bytes());
        bytes
    }

    #[test]
    fn runtime_media_verification_downgrades_name_only_vision_without_loaded_projector() {
        let caps = runtime_verified_model_capabilities(
            "Qwen3VL-2B-Instruct-Q4_K_M",
            Path::new("/models/Qwen3VL-2B-Instruct-Q4_K_M.gguf"),
            RuntimeMediaCapabilityEvidence {
                vision_projector_loaded: false,
                audio_projector_loaded: false,
            },
        );

        assert_eq!(caps.vision, CapabilityLevel::None);
        assert_eq!(caps.audio, CapabilityLevel::None);
        assert!(!caps.multimodal);
        assert!(!caps.supports_vision_runtime());
        assert!(!caps.supports_multimodal_runtime());
    }

    #[test]
    fn runtime_media_verification_promotes_loaded_projector_to_supported_vision() {
        let caps = runtime_verified_model_capabilities(
            "Qwen3VL-2B-Instruct-Q4_K_M",
            Path::new("/models/Qwen3VL-2B-Instruct-Q4_K_M.gguf"),
            RuntimeMediaCapabilityEvidence {
                vision_projector_loaded: true,
                audio_projector_loaded: false,
            },
        );

        assert_eq!(caps.vision, CapabilityLevel::Supported);
        assert_eq!(caps.audio, CapabilityLevel::None);
        assert!(caps.multimodal);
        assert!(caps.supports_vision_runtime());
        assert!(caps.supports_multimodal_runtime());
    }

    #[test]
    fn runtime_media_verification_promotes_loaded_audio_encoder() {
        let caps = runtime_verified_model_capabilities(
            "inkling-UD-Q2_K_XL",
            Path::new("/models/inkling-UD-Q2_K_XL.gguf"),
            RuntimeMediaCapabilityEvidence {
                vision_projector_loaded: true,
                audio_projector_loaded: true,
            },
        );

        assert_eq!(caps.vision, CapabilityLevel::Supported);
        assert_eq!(caps.audio, CapabilityLevel::Supported);
        assert!(caps.supports_multimodal_runtime());
        assert!(caps.supports_audio_runtime());
    }

    #[test]
    fn runtime_media_verification_preserves_audio_and_non_media_traits() {
        let caps = ModelCapabilities {
            multimodal: true,
            vision: CapabilityLevel::Supported,
            audio: CapabilityLevel::Supported,
            reasoning: CapabilityLevel::Likely,
            tool_use: CapabilityLevel::Supported,
            moe: true,
            system_one: CapabilityLevel::Likely,
        };

        let verified = runtime_verified_capabilities_from_static(
            caps,
            RuntimeMediaCapabilityEvidence {
                vision_projector_loaded: false,
                audio_projector_loaded: false,
            },
        );

        assert_eq!(verified.vision, CapabilityLevel::None);
        assert_eq!(verified.audio, CapabilityLevel::Supported);
        assert!(verified.multimodal);
        assert_eq!(verified.reasoning, CapabilityLevel::Likely);
        assert_eq!(verified.tool_use, CapabilityLevel::Supported);
        assert!(verified.moe);
        assert_eq!(verified.system_one, CapabilityLevel::Likely);
        assert!(verified.supports_audio_runtime());
    }
}
