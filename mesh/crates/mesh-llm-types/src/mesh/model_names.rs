//! Round-trippable public model names derived from advertised identities.

use super::{ModelSourceKind, ServedModelDescriptor, ServedModelIdentity};

/// Expose only remotely resolvable model identities as public catalog IDs.
pub fn public_model_id_from_identity(identity: &ServedModelIdentity) -> Option<String> {
    match identity.source_kind {
        ModelSourceKind::HuggingFace => identity
            .repository
            .as_deref()
            .map(|repo| {
                let selector = identity
                    .artifact
                    .as_deref()
                    .and_then(skippy_model_ref::quant_selector_from_gguf_file)
                    .or_else(|| identity.artifact.clone());
                skippy_model_ref::format_model_ref(
                    repo,
                    identity.revision.as_deref(),
                    selector.as_deref(),
                )
            })
            .or_else(|| {
                identity
                    .canonical_ref
                    .as_deref()
                    .and_then(|model_ref| skippy_model_ref::ModelRef::parse(model_ref).ok())
                    .map(|model_ref| model_ref.display_id())
            }),
        ModelSourceKind::Catalog => identity
            .canonical_ref
            .as_deref()
            .and_then(|model_ref| skippy_model_ref::ModelRef::parse(model_ref).ok())
            .map(|model_ref| model_ref.display_id()),
        ModelSourceKind::LocalGguf | ModelSourceKind::DirectUrl | ModelSourceKind::Unknown => None,
    }
}

/// A descriptor identity carries enough information for
/// `public_model_id_from_identity` to produce an ID that round-trips
/// to the same model. For HuggingFace that means the `artifact` field
/// (the GGUF file name) is present so the quant selector can be
/// derived. Catalog identities always carry a `canonical_ref` with the
/// selector baked in.
fn descriptor_can_produce_lossless_id(identity: &ServedModelIdentity) -> bool {
    match identity.source_kind {
        ModelSourceKind::HuggingFace => identity.artifact.is_some(),
        ModelSourceKind::Catalog => identity.canonical_ref.is_some(),
        ModelSourceKind::LocalGguf | ModelSourceKind::DirectUrl | ModelSourceKind::Unknown => false,
    }
}

pub fn advertised_id(descriptor: Option<&ServedModelDescriptor>) -> Option<String> {
    let identity = &descriptor?.identity;
    descriptor_can_produce_lossless_id(identity)
        .then(|| public_model_id_from_identity(identity))
        .flatten()
}
