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
    stem.truncate(without_quantization(&stem).len());
    Some(stem)
}

fn without_quantization(stem: &str) -> &str {
    // The last quantization can follow a name like Qwen3 or carry a
    // qualifier like Q4_K_M-imatrix. A bare "-q" is not enough.
    for (start, _) in stem.rmatch_indices(['-', '.']) {
        let name = &stem[..start];
        let suffix = &stem[start + 1..];
        if matches!(suffix, "bf16" | "f16" | "f32") {
            return name;
        }
        let bits = suffix
            .strip_prefix("iq")
            .or_else(|| suffix.strip_prefix('q'));
        if bits.is_some_and(|s| s.as_bytes().first().is_some_and(u8::is_ascii_digit)) {
            return name
                .strip_suffix("-ud")
                .or_else(|| name.strip_suffix(".ud"))
                .unwrap_or(name);
        }
    }
    stem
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

        let imatrix = [("Zeta-Q4_K_M-imatrix.gguf".into(), None)];
        assert!(is_companion_of_a_sibling("mtp-Zeta-BF16.gguf", &imatrix));
        let named = [("Zeta-imatrix.gguf".into(), None)];
        assert!(!is_companion_of_a_sibling("mtp-Zeta-BF16.gguf", &named));
    }

    #[test]
    fn a_q_in_the_model_name_does_not_mask_the_final_quantization() {
        let siblings = [("Qwen3-Q4_K_M.gguf".into(), None)];
        for companion in [
            "mtp-Qwen3-BF16.gguf",
            "mtp-Qwen3.F16.gguf",
            "mtp-Qwen3-UD-IQ2_XS-00001-of-00003.gguf",
        ] {
            assert!(
                is_companion_of_a_sibling(companion, &siblings),
                "{companion}"
            );
        }
        assert!(!is_companion_of_a_sibling(
            "mtp-Qwen3-32B-BF16.gguf",
            &siblings
        ));
    }

    /// Only the companion fits any machine, and only the model can be served.
    #[tokio::test]
    async fn a_repository_without_a_quantization_means_its_model_not_the_mtp_companion() {
        for (repo, weights, draft) in [
            ("org/zeta", "zeta-BF16.gguf", "mtp-zeta-Q4_K_M.gguf"),
            ("org/Qwen3", "Qwen3-Q4_K_M.gguf", "mtp-Qwen3-BF16.gguf"),
        ] {
            let model = (weights.to_string(), Some(1 << 60));
            let companion = (draft.to_string(), Some(1));
            let both = [companion.clone(), model.clone()];

            let picked = select_default_hf_file_fit_aware(repo, None, &both, None).await;
            assert_eq!(picked.as_ref(), Some(&model.0));
            for available_bytes in [0, 1 << 30] {
                let variants = collect_show_gguf_variants_from_siblings(&both, available_bytes);
                assert_eq!(variants, std::slice::from_ref(&model));
            }

            // Without another model, a file of that name is the model.
            let alone = [companion.clone()];
            let picked = select_default_hf_file_fit_aware(repo, None, &alone, None).await;
            assert_eq!(picked, Some(companion.0));
        }
    }
}
