//! Build a catalog from scoped provider observations. The caller resolves public names and local runtime state.

use super::{MeshModel, MeshModelAvailability, MeshModelKind, MeshModelProvider};
use crate::mesh::{ModelRuntimeDescriptor, ModelWorkloadClass, ServedModelDescriptor};
use std::collections::{BTreeMap, BTreeSet};

pub struct ProviderContext<'a> {
    pub provider_id: &'a str,
    pub local: bool,
    pub available: bool,
    pub endpoint: Option<(&'a str, &'a str)>,
}

pub fn insert_observations(
    catalog: &mut BTreeMap<String, MeshModel>,
    name: &str,
    descriptors: &[ServedModelDescriptor],
    runtimes: &[ModelRuntimeDescriptor],
    context: &ProviderContext<'_>,
    public_id: impl Fn(&str, Option<&ServedModelDescriptor>) -> String,
    thinking: Option<serde_json::Value>,
) {
    let matching: Vec<_> = descriptors
        .iter()
        .filter(|descriptor| {
            descriptor.identity.model_name == name
                || descriptor.identity.model_name
                    == name.rsplit_once('#').map_or(name, |(base, _)| base)
        })
        .collect();
    if matching.is_empty() {
        insert_provider(
            catalog,
            name,
            public_id(name, None),
            None,
            runtimes,
            context,
            thinking,
        );
    } else {
        // A profile-specific descriptor overrides the base observation for
        // the same artifact and workload, including its channel requirements.
        let workload =
            |d: &ServedModelDescriptor| d.metadata.as_ref().and_then(|m| m.workload_class);
        let overrides: Vec<_> = matching
            .iter()
            .filter(|d| name.contains('#') && d.identity.model_name == name)
            .map(|d| (public_id(name, Some(d)), workload(d)))
            .collect();
        for descriptor in matching {
            let id = public_id(name, Some(descriptor));
            if descriptor.identity.model_name != name
                && overrides
                    .iter()
                    .any(|(key, class)| *key == id && *class == workload(descriptor))
            {
                continue;
            }
            insert_provider(
                catalog,
                name,
                id,
                Some(descriptor),
                runtimes,
                context,
                thinking.clone(),
            );
        }
    }
}

fn insert_provider(
    catalog: &mut BTreeMap<String, MeshModel>,
    name: &str,
    id: String,
    descriptor: Option<&ServedModelDescriptor>,
    runtimes: &[ModelRuntimeDescriptor],
    context: &ProviderContext<'_>,
    thinking: Option<serde_json::Value>,
) {
    if super::query::validate_id(&id).is_err() {
        return;
    }
    let ProviderContext {
        provider_id,
        local,
        available,
        endpoint,
    } = *context;
    let class = descriptor
        .and_then(|descriptor| descriptor.metadata.as_ref())
        .and_then(|metadata| metadata.workload_class);
    let runtime = runtimes
        .iter()
        .find(|runtime| {
            class != Some(ModelWorkloadClass::DocumentOcr)
                && runtime.model_name == name
                && descriptor.is_none_or(|descriptor| {
                    runtime.identity_hash.is_none()
                        || runtime.identity_hash == descriptor.identity.identity_hash
                })
        })
        .cloned()
        .map(|mut runtime| {
            runtime.model_name = id.clone();
            runtime
        });
    let available = available && runtime.as_ref().is_none_or(|runtime| runtime.ready);
    let provider = MeshModelProvider {
        provider_id: provider_id.to_string(),
        local,
        endpoint_id: endpoint.map(|(_, endpoint)| endpoint.to_string()),
        plugin: endpoint.map(|(plugin, _)| plugin.to_string()),
        workload_class: class,
        available,
        operations: descriptor_operations(descriptor),
        capabilities: descriptor
            .filter(|descriptor| descriptor.capabilities_known)
            .map(|descriptor| descriptor.capabilities),
        metadata: descriptor.and_then(|descriptor| descriptor.metadata.clone()),
        runtime,
        thinking,
        requires: descriptor.and_then(|descriptor| model_requirements_json(&descriptor.requires)),
    };
    let model = catalog.entry(id.clone()).or_insert_with(|| MeshModel {
        display_name: id.clone(),
        id,
        kind: MeshModelKind::Model,
        workload_class: class,
        availability: MeshModelAvailability::Unavailable,
        operations: Vec::new(),
        metadata: None,
        providers: Vec::new(),
        virtual_model: None,
    });
    if class == Some(ModelWorkloadClass::CausalGeneration) {
        model.kind = MeshModelKind::Llm;
    }
    if !model.providers.contains(&provider) {
        model.providers.push(provider);
    }
}

/// List a mixed quant/filename group once, under the ID that reaches both
/// providers. Exact file lookups use the original observations instead.
pub fn group_replicas(models: Vec<MeshModel>) -> Vec<MeshModel> {
    use crate::mesh::model_names::quant_replicas;
    let pairs = quant_replicas(
        models
            .iter()
            .filter(|m| matches!(m.kind, MeshModelKind::Llm | MeshModelKind::Model))
            .map(|m| m.id.as_str()),
    );
    if pairs.is_empty() {
        return models;
    }
    let pairs: Vec<_> = pairs
        .into_iter()
        .map(|(short, file)| (short.to_owned(), file.to_owned()))
        .collect();
    let mut by_id: BTreeMap<_, _> = models.into_iter().map(|m| (m.id.clone(), m)).collect();
    for (short, file) in pairs {
        let Some(replica) = by_id.remove(&file) else {
            continue;
        };
        let Some(mut model) = by_id.remove(&short) else {
            continue;
        };
        if replica.kind == MeshModelKind::Llm {
            model.kind = MeshModelKind::Llm;
        }
        for mut provider in replica.providers {
            if let Some(runtime) = &mut provider.runtime {
                runtime.model_name.clone_from(&short);
            }
            if !model.providers.contains(&provider) {
                model.providers.push(provider);
            }
        }
        by_id.insert(short, finish_model(model));
    }
    by_id.into_values().collect()
}

pub fn finish_model(mut model: MeshModel) -> MeshModel {
    model.providers.sort_by(|a, b| {
        a.provider_id
            .cmp(&b.provider_id)
            .then_with(|| a.endpoint_id.cmp(&b.endpoint_id))
            .then_with(|| format!("{:?}", a.workload_class).cmp(&format!("{:?}", b.workload_class)))
    });
    model.availability = availability(model.providers.iter().any(|provider| provider.available));
    model.operations = model
        .providers
        .iter()
        .flat_map(|provider| provider.operations.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if let Some(first) = model.providers.first() {
        model.workload_class = model
            .providers
            .iter()
            .all(|provider| provider.workload_class == first.workload_class)
            .then_some(first.workload_class)
            .flatten();
        model.metadata = model
            .providers
            .iter()
            .all(|provider| provider.metadata == first.metadata)
            .then(|| first.metadata.clone())
            .flatten();
    }
    model
}

pub fn availability(available: bool) -> MeshModelAvailability {
    if available {
        MeshModelAvailability::Available
    } else {
        MeshModelAvailability::Unavailable
    }
}

pub fn operations(class: Option<ModelWorkloadClass>) -> Vec<String> {
    let names: &[&str] = match class {
        Some(ModelWorkloadClass::CausalGeneration) => &["chat", "completions", "responses"],
        Some(ModelWorkloadClass::Embedding) => &["embedding"],
        Some(ModelWorkloadClass::Rerank) => &["rerank"],
        Some(ModelWorkloadClass::SpeechSynthesis) => &["speech"],
        Some(ModelWorkloadClass::SpeechRecognition) => &["live_transcription"],
        Some(ModelWorkloadClass::DocumentOcr) => &["document_ocr"],
        Some(ModelWorkloadClass::ImageTextSimilarity) => &["image_text_similarity"],
        Some(ModelWorkloadClass::DepthEstimation) => &["depth_estimation"],
        Some(ModelWorkloadClass::ImageClassification) => &["image_classification"],
        Some(ModelWorkloadClass::Transcription | ModelWorkloadClass::Decision) => &[],
        Some(ModelWorkloadClass::EncoderDecoder | ModelWorkloadClass::Unknown) | None => &[],
    };
    names.iter().map(|name| (*name).to_string()).collect()
}

/// Operations advertised by a provider, including its verified runtime capabilities.
pub fn descriptor_operations(descriptor: Option<&ServedModelDescriptor>) -> Vec<String> {
    let metadata = descriptor.and_then(|descriptor| descriptor.metadata.as_ref());
    let class = metadata.and_then(|metadata| metadata.workload_class);
    let mut names = metadata
        .filter(|metadata| !metadata.operations.is_empty())
        .map(|metadata| metadata.operations.clone())
        .unwrap_or_else(|| operations(class));
    if let Some(descriptor) = descriptor {
        for (path, operation) in [
            ("/v1/audio/transcriptions", "transcription"),
            ("/v1/audio/translations", "translation"),
        ] {
            if descriptor_supports_audio_upload(descriptor, path) {
                names.push(operation.to_string());
            }
        }
        if descriptor_supports_system_one(descriptor) {
            names.push("system_one".to_string());
        }
    }
    names.sort();
    names.dedup();
    names
}

/// File-only transcription runtimes cannot translate audio, even with audio input support.
pub fn descriptor_supports_audio_upload(descriptor: &ServedModelDescriptor, path: &str) -> bool {
    if !descriptor.capabilities_known || !descriptor.capabilities.supports_audio_runtime() {
        return false;
    }
    match descriptor
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.workload_class)
    {
        Some(ModelWorkloadClass::Transcription) => {
            path.split('?').next() == Some("/v1/audio/transcriptions")
        }
        Some(
            ModelWorkloadClass::CausalGeneration
            | ModelWorkloadClass::EncoderDecoder
            | ModelWorkloadClass::SpeechRecognition,
        ) => true,
        _ => false,
    }
}

/// System One is a runtime-verified endpoint capability, independent of the
/// model's primary workload class.
pub fn descriptor_supports_system_one(descriptor: &ServedModelDescriptor) -> bool {
    descriptor.capabilities_known && descriptor.capabilities.supports_system_one_runtime()
}

/// The plugin channels a model requires, with the terms its provider's plugin
/// attached, republished verbatim so clients and plugins can list and compare
/// what the mesh is offering. The host does not interpret the terms: they are
/// UTF-8 text when the plugin wrote text, otherwise base64 with
/// `terms_encoding: "base64"`. Absent when the model is ungated.
fn model_requirements_json(
    requires: &[crate::mesh::ChannelRequirement],
) -> Option<serde_json::Value> {
    use base64::Engine as _;
    if requires.is_empty() {
        return None;
    }
    let entries: Vec<serde_json::Value> = requires
        .iter()
        .map(|requirement| {
            let mut entry = serde_json::Map::new();
            entry.insert("channel".into(), requirement.channel.clone().into());
            if !requirement.terms.is_empty() {
                match std::str::from_utf8(&requirement.terms) {
                    Ok(text) => {
                        entry.insert("terms".into(), text.into());
                    }
                    Err(_) => {
                        entry.insert(
                            "terms".into(),
                            base64::engine::general_purpose::STANDARD
                                .encode(&requirement.terms)
                                .into(),
                        );
                        entry.insert("terms_encoding".into(), "base64".into());
                    }
                }
            }
            serde_json::Value::Object(entry)
        })
        .collect();
    Some(serde_json::Value::Array(entries))
}

pub const AUTOMATIC_MODEL: &str = "mesh";

/// List the automatic directive (`mesh`) like any other chat model, as it was
/// when the built-in committee registered it. Core serves it from one model,
/// so it is available whenever an LLM is. A plugin that registered `mesh`
/// keeps its own entry. The deprecated `auto` alias stays unlisted.
pub fn insert_automatic_directive(catalog: &mut BTreeMap<String, MeshModel>, node_id: &str) {
    let id = AUTOMATIC_MODEL;
    if catalog.contains_key(id) {
        return;
    }
    let available = catalog.values().any(MeshModel::is_available_llm);
    let class = Some(ModelWorkloadClass::CausalGeneration);
    let provider = MeshModelProvider {
        provider_id: node_id.to_string(),
        local: true,
        endpoint_id: None,
        plugin: None,
        workload_class: class,
        available,
        operations: operations(class),
        capabilities: None,
        metadata: None,
        runtime: None,
        thinking: None,
        requires: None,
    };
    catalog.insert(
        id.to_string(),
        MeshModel {
            id: id.to_string(),
            display_name: id.to_string(),
            kind: MeshModelKind::Virtual,
            workload_class: class,
            availability: availability(available),
            operations: provider.operations.clone(),
            metadata: None,
            providers: vec![provider],
            virtual_model: Some(serde_json::json!({ "automatic": true })),
        },
    );
}

#[cfg(test)]
mod tests {
    use super::{ModelWorkloadClass, ServedModelDescriptor, descriptor_operations};

    #[test]
    fn artifact_catalog_round_trips_exact_files_and_only_unique_quant_aliases() {
        use super::*;
        use crate::mesh::{ModelSourceKind, ServedModelIdentity, model_names::advertised_id};
        use crate::models::discovery::query::lookup;
        let mut catalog = BTreeMap::new();
        let mut insert = |name: &str, file: Option<&str>, provider_id: &str| {
            let descriptor = ServedModelDescriptor {
                identity: ServedModelIdentity {
                    model_name: name.into(),
                    source_kind: ModelSourceKind::HuggingFace,
                    repository: Some("org/model".into()),
                    revision: Some("v1".into()),
                    artifact: file.map(String::from),
                    ..Default::default()
                },
                ..Default::default()
            };
            insert_observations(
                &mut catalog,
                name,
                &[descriptor],
                &[],
                &ProviderContext {
                    provider_id,
                    local: false,
                    available: true,
                    endpoint: None,
                },
                |name, descriptor| advertised_id(descriptor).unwrap_or_else(|| name.into()),
                None,
            );
        };
        insert("   ", None, "ignored");
        insert("base", Some("base-Q4_K_M.gguf"), "p1");
        insert("base", Some("base-Q4_K_M.gguf"), "p2");
        insert("instruct", Some("instruct-Q4_K_M.gguf"), "p3");
        let models: Vec<_> = catalog.into_values().map(finish_model).collect();
        assert_eq!(models.len(), 2);
        let base = lookup(models.clone(), "org/model@v1:base-Q4_K_M.gguf").unwrap();
        assert_eq!(base.providers.len(), 2);
        assert_eq!(
            lookup(models.clone(), "org/model@v1:instruct-Q4_K_M.gguf")
                .unwrap()
                .providers[0]
                .provider_id,
            "p3"
        );
        assert!(lookup(models, "org/model@v1:Q4_K_M").is_err());
        assert_eq!(
            lookup(vec![base.clone()], "org/model@v1:Q4_K_M").unwrap(),
            base
        );
    }

    #[test]
    fn llm_context_length_only_counts_available_generation_providers() {
        use super::*;
        let mut catalog = BTreeMap::new();
        insert_automatic_directive(&mut catalog, "node");
        let mut model = catalog.into_values().next().unwrap();
        let provider = model.providers[0].clone();
        model.providers.clear();
        for (class, available, length) in [
            (ModelWorkloadClass::CausalGeneration, true, 4096),
            (ModelWorkloadClass::Embedding, true, 512),
            (ModelWorkloadClass::CausalGeneration, false, 128),
        ] {
            model.providers.push(MeshModelProvider {
                workload_class: Some(class),
                available,
                runtime: Some(ModelRuntimeDescriptor {
                    model_name: "test".into(),
                    identity_hash: None,
                    context_length: Some(length),
                    ready: true,
                }),
                ..provider.clone()
            });
        }
        assert_eq!(model.llm_context_length(), Some(4096));
    }

    #[test]
    fn advertised_operations_use_the_same_runtime_evidence_as_endpoint_admission() {
        use crate::models::CapabilityLevel;
        let descriptor = |class| ServedModelDescriptor {
            metadata: Some(crate::mesh::ServedModelMetadata {
                workload_class: Some(class),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut decision = descriptor(ModelWorkloadClass::Decision);
        assert!(!descriptor_operations(Some(&decision)).contains(&"system_one".to_string()));
        decision.capabilities.system_one = CapabilityLevel::Supported;
        assert!(!descriptor_operations(Some(&decision)).contains(&"system_one".to_string()));
        decision.capabilities_known = true;
        assert!(descriptor_operations(Some(&decision)).contains(&"system_one".to_string()));

        let mut speech = descriptor(ModelWorkloadClass::SpeechRecognition);
        assert_eq!(descriptor_operations(Some(&speech)), ["live_transcription"]);
        speech.capabilities_known = true;
        speech.capabilities.audio = CapabilityLevel::Supported;
        assert_eq!(
            descriptor_operations(Some(&speech)),
            ["live_transcription", "transcription", "translation"]
        );

        let mut causal = descriptor(ModelWorkloadClass::CausalGeneration);
        causal.capabilities_known = true;
        causal.capabilities.audio = CapabilityLevel::Supported;
        causal.capabilities.system_one = CapabilityLevel::Supported;
        assert_eq!(
            descriptor_operations(Some(&causal)),
            [
                "chat",
                "completions",
                "responses",
                "system_one",
                "transcription",
                "translation"
            ]
        );
    }

    use super::model_requirements_json;
    use crate::mesh::ChannelRequirement;

    /// Channel requirements and the terms a plugin attached are republished
    /// verbatim per provider, so a client or plugin can list and compare offers
    /// without the host knowing what the terms mean. Ungated models carry none.
    #[test]
    fn requirements_are_republished_verbatim_and_absent_when_ungated() {
        let requires = model_requirements_json(&[
            ChannelRequirement {
                channel: "example.offer.v1".into(),
                terms: br#"{"unit":"token","rate":3}"#.to_vec(),
            },
            ChannelRequirement {
                channel: "example.binary.v1".into(),
                terms: vec![0xff, 0x00, 0x01],
            },
        ])
        .unwrap();
        assert_eq!(requires[0]["channel"], "example.offer.v1");
        assert_eq!(requires[0]["terms"], r#"{"unit":"token","rate":3}"#);
        assert!(requires[0].get("terms_encoding").is_none());
        assert_eq!(requires[1]["channel"], "example.binary.v1");
        assert_eq!(requires[1]["terms"], "/wAB");
        assert_eq!(requires[1]["terms_encoding"], "base64");
        assert!(model_requirements_json(&[]).is_none());
    }
}
