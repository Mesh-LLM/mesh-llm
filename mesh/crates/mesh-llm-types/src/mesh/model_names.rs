//! Round-trippable public model names derived from advertised identities.

use super::{ModelSourceKind, ServedModelDescriptor, ServedModelIdentity};

/// Expose only remotely resolvable model identities as public catalog IDs.
pub fn public_model_id_from_identity(identity: &ServedModelIdentity) -> Option<String> {
    match identity.source_kind {
        ModelSourceKind::HuggingFace => identity
            .repository
            .as_deref()
            .map(|repo| {
                skippy_model_ref::format_model_ref(
                    repo,
                    identity.revision.as_deref(),
                    identity.artifact.as_deref(),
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
/// (the GGUF file or ONNX graph) is present so the exact artifact can be
/// selected. Catalog identities always carry a `canonical_ref` with the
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

/// Exact file selectors can be mapped back to the selected peer's runtime name.
pub fn is_artifact_id(id: &str) -> bool {
    let file = id.rsplit_once('#').map_or(id, |(base, _)| base);
    file.ends_with(".gguf") || file.ends_with(".onnx")
}

/// Previous clients used a quant-only selector. The caller must check that
/// exactly one advertised artifact matches before routing an inference request.
pub fn quant_alias(id: &str) -> Option<String> {
    let (base, profile) = id.rsplit_once('#').unwrap_or((id, ""));
    let (repo, file) = base.split_once(':')?;
    let quant = skippy_model_ref::quant_selector_from_gguf_file(file)?;
    let mut alias = format!("{repo}:{quant}");
    if !profile.is_empty() {
        alias.push('#');
        alias.push_str(profile);
    }
    Some(alias)
}

pub fn matches_advertised_identity(identity: &ServedModelIdentity, name: &str) -> bool {
    let (runtime, runtime_profile) = identity
        .model_name
        .rsplit_once('#')
        .unwrap_or((&identity.model_name, ""));
    let (requested, requested_profile) = name.rsplit_once('#').unwrap_or((name, ""));
    if !requested_profile.is_empty() && runtime_profile != requested_profile {
        return false;
    }
    runtime == requested
        || public_model_id_from_identity(identity)
            .is_some_and(|id| id == requested || quant_alias(&id).as_deref() == Some(requested))
}

/// An exact name takes precedence. A short quant alias can identify several
/// replicas of the same artifact, but never two different artifacts.
pub fn resolve_public_id<T, S: AsRef<str>>(
    requested: &str,
    candidates: impl IntoIterator<Item = (T, S)>,
) -> Option<T> {
    let mut matched = None;
    let mut ambiguous = false;
    for (item, id) in candidates {
        if id.as_ref() == requested {
            return Some(item);
        }
        if quant_alias(id.as_ref()).as_deref() == Some(requested) {
            if let Some((previous, _)) = &matched {
                ambiguous |= previous != id.as_ref();
            } else {
                matched = Some((id.as_ref().to_owned(), item));
            }
        }
    }
    if ambiguous {
        None
    } else {
        matched.map(|(_, item)| item)
    }
}
