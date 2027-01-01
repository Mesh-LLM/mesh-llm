//! Identify companion pairs in a remote listing, before GGUF headers are available.

use skippy_model_ref::{
    has_mtp_companion_name, is_gguf_weights_name, normalize_gguf_distribution_id,
};

/// A full model can also start with `mtp-`. Only hide a file if the same
/// model is listed without the prefix, possibly at a different quantization.
pub(super) fn is_companion_of_a_sibling(file: &str, siblings: &[(String, Option<u64>)]) -> bool {
    if !has_mtp_companion_name(file) {
        return false;
    }
    let Some(name) = model_name(file) else {
        return false;
    };
    let Some(target) = name.strip_prefix("mtp-").filter(|name| !name.is_empty()) else {
        return false;
    };
    siblings.iter().any(|(other, _)| {
        is_gguf_weights_name(other)
            && !has_mtp_companion_name(other)
            && model_name(other).as_deref() == Some(target)
    })
}

fn model_name(file: &str) -> Option<String> {
    let basename = file.rsplit('/').next()?.to_ascii_lowercase();
    let mut stem = normalize_gguf_distribution_id(&basename)?;
    if let Some(quant) = skippy_model_ref::quant_selector_from_gguf_file(&basename) {
        // The selector parser also matches a name like "my-qwen". Only
        // strip a Q/IQ suffix when it actually starts with a bit width.
        let bits = quant.strip_prefix("ud-").unwrap_or(&quant);
        let bits = bits.strip_prefix("iq").or_else(|| bits.strip_prefix('q'));
        if matches!(quant.as_str(), "bf16" | "f16" | "f32")
            || bits.is_some_and(|s| s.as_bytes().first().is_some_and(u8::is_ascii_digit))
        {
            stem.truncate(stem.len() - quant.len() - 1);
        }
    }
    Some(stem)
}

#[cfg(test)]
mod tests {
    use super::super::{
        collect_show_gguf_variants_from_siblings, select_default_hf_file_fit_aware,
    };
    use super::is_companion_of_a_sibling;

    #[tokio::test]
    async fn an_unrelated_model_does_not_hide_a_prefixed_model() {
        let prefixed = ("mtp-alpha-Q4_K_M.gguf".to_string(), Some(1));
        let other = ("beta-BF16.gguf".to_string(), Some(1 << 60));
        let siblings = [other.clone(), prefixed.clone()];
        let variants = collect_show_gguf_variants_from_siblings(&siblings, 1 << 30);
        assert_eq!(variants, [prefixed.clone(), other]);
        let picked = select_default_hf_file_fit_aware("org/mixed", None, &siblings, None).await;
        assert_eq!(picked, Some(prefixed.0));
    }

    #[test]
    fn pairs_ignore_quantization_and_sharding_but_keep_the_model_name() {
        let siblings = [("Q4_K_M/Zeta-UD-Q4_K_M-00001-of-00002.gguf".into(), None)];
        assert!(is_companion_of_a_sibling("MTP-ZETA-BF16.gguf", &siblings));
        assert!(!is_companion_of_a_sibling("mtp-zeta-qwen.gguf", &siblings));
    }

    /// Only the companion fits any machine, and only the model can be served.
    #[tokio::test]
    async fn a_repository_without_a_quantization_means_its_model_not_the_mtp_companion() {
        let model = ("zeta-BF16.gguf".to_string(), Some(1 << 60));
        let companion = ("mtp-zeta-Q4_K_M.gguf".to_string(), Some(1));
        let both = [companion.clone(), model.clone()];

        let picked = select_default_hf_file_fit_aware("org/zeta", None, &both, None).await;
        assert_eq!(picked.as_ref(), Some(&model.0));
        for available_bytes in [0, 1 << 30] {
            let variants = collect_show_gguf_variants_from_siblings(&both, available_bytes);
            assert_eq!(variants, std::slice::from_ref(&model));
        }

        // Without another model, a file of that name is the model.
        let alone = [companion.clone()];
        let picked = select_default_hf_file_fit_aware("org/zeta", None, &alone, None).await;
        assert_eq!(picked, Some(companion.0));
    }
}
