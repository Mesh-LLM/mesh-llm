//! Auto model pack selection for Nostr smart-auto.

/// Model tiers by VRAM requirement (approximate loaded size × 1.1 headroom).
/// Model tiers for auto-selection, ordered largest-first.
/// min_vram = file_size * 1.1 rounded up. Prefer Qwen3 over 2.5 at same tier.
/// Parse a size string like "2.5GB" to GB as f64.
fn parse_size_gb(s: &str) -> f64 {
    mesh_llm_types::models::parse_gb_suffix_size(s)
}

/// Build model tiers from the catalog, sorted largest first.
/// Each entry is (model_ref, min_vram_gb) where min_vram = file_size * 1.1.
/// Excludes draft models (< 1GB). The small-node default is a separate policy
/// choice and may be smaller than the catalog cutoff.
fn model_tiers() -> Vec<(String, f64)> {
    let _ = crate::models::remote_catalog::ensure_catalog();
    let mut tiers: Vec<_> = crate::models::remote_catalog::loaded_models()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|m| {
            let size = m.size.as_deref()?;
            if parse_size_gb(size) < 1.0 {
                return None;
            }
            (
                crate::models::remote_catalog_model_ref(&m),
                parse_size_gb(size) * 1.1,
            )
                .into()
        })
        .collect();
    tiers.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    tiers
}

fn catalog_ref(name: &str) -> String {
    crate::models::find_remote_catalog_model_exact(name)
        .map(|model| crate::models::remote_catalog_model_ref(&model))
        .unwrap_or_else(|| name.to_string())
}

struct SmallNodeAutoTier {
    model_ref: &'static str,
    min_fit_gb: f64,
    max_fit_gb: f64,
}

/// The current model needs about 0.91 GB including its largest-read reserve
/// and fit headroom. Keep the fit bounds with the model when updating this tier.
///
/// The fit budget is in decimal GB, but an "8 GB" card has 8 GiB of device
/// memory, which reads as about 8.59 GB. The upper bound is 8 GiB so that card
/// stays in the tier it is named for.
const SMALL_NODE_AUTO_TIER: SmallNodeAutoTier = SmallNodeAutoTier {
    model_ref: "meshllm/laya-multilingual-F16-GGUF",
    min_fit_gb: 1.0,
    max_fit_gb: EIGHT_GIB_IN_GB,
};

/// 8 GiB expressed in decimal GB (8 * 2^30 / 1e9).
const EIGHT_GIB_IN_GB: f64 = 8.0 * 1_073_741_824.0 / 1e9;

pub(crate) fn small_node_default_model(capacity_gb: f64) -> Option<&'static str> {
    (SMALL_NODE_AUTO_TIER.min_fit_gb..=SMALL_NODE_AUTO_TIER.max_fit_gb)
        .contains(&capacity_gb)
        .then_some(SMALL_NODE_AUTO_TIER.model_ref)
}

fn auto_model_pack_with<F>(
    vram_gb: f64,
    local_models: &[String],
    tiers: &[(String, f64)],
    catalog_ref: &F,
) -> Vec<String>
where
    F: Fn(&str) -> String,
{
    if let Some(model) = small_node_default_model(vram_gb) {
        return vec![model.to_string()];
    }

    // Helper: check if a model is on disk
    let on_disk = |name: &str| local_models.contains(&name.to_string());
    // Helper: model size from tiers
    let size_of = |name: &str| -> f64 {
        tiers
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, s)| *s)
            .unwrap_or(0.0)
    };
    let usable = vram_gb * 0.85; // 15% headroom for KV cache

    // Opinionated packs — each is (generalist, optional specialist(s))
    // The order within a tier prefers: on-disk first, then opinionated default.
    struct Pack {
        min_vram: f64,
        models: Vec<String>,
    }
    let packs: Vec<Pack> = vec![
        // One model per tier. Node serves one model at a time.
        Pack {
            min_vram: 179.0,
            models: vec![catalog_ref("MiniMax-M2.5-Q4_K_M")],
        },
        Pack {
            min_vram: 63.0,
            models: vec![catalog_ref("Qwen3-Coder-Next-Q4_K_M")],
        },
        Pack {
            min_vram: 50.0,
            models: vec![catalog_ref("GLM-4.7-Flash-Q4_K_M")],
        },
        Pack {
            min_vram: 24.0,
            models: vec![catalog_ref("Qwen3.5-27B-Q4_K_M")],
        },
        Pack {
            min_vram: 8.0,
            models: vec![catalog_ref("Gemma-4-E4B-it-Q4_K_M")],
        },
        Pack {
            min_vram: 0.0,
            models: vec![catalog_ref("Qwen3-4B-Q4_K_M")],
        },
    ];

    // Find the best pack that fits
    for pack in packs {
        if vram_gb < pack.min_vram {
            continue;
        }
        // Check all models in the pack actually fit within usable VRAM
        let total: f64 = pack.models.iter().map(|m| size_of(m)).sum();
        if total <= usable {
            return pack.models.clone();
        }
    }

    // Fallback: largest single model that fits, prefer on-disk
    let on_disk_fit = tiers
        .iter()
        .find(|(name, min_vram)| *min_vram <= usable && on_disk(name));
    let any_fit = tiers.iter().find(|(_, min_vram)| *min_vram <= usable);

    let primary = on_disk_fit
        .or(any_fit)
        .map(|(name, _)| catalog_ref(name))
        .unwrap_or_else(|| catalog_ref("Qwen3-4B-Q4_K_M"));

    vec![primary]
}

/// Build the model refs advertised as demand hints for every VRAM tier.
fn demand_seed_models_with<F>(catalog_ref: &F) -> Vec<String>
where
    F: Fn(&str) -> String,
{
    [
        "Qwen3-Coder-Next-Q4_K_M",
        "Qwen3.5-27B-Q4_K_M",
        "GLM-4.7-Flash-Q4_K_M",
        "Qwen3-8B-Q4_K_M",
        "Qwen3-4B-Q4_K_M",
        "Qwen3-0.6B-Q4_K_M",
    ]
    .into_iter()
    .map(catalog_ref)
    .collect()
}

/// Legacy wrapper — returns serving models + demand seeds combined.
/// Used by `smart_auto` for the StartNew decision.
pub fn default_models_for_vram(vram_gb: f64) -> Vec<String> {
    let local_models = crate::models::scan_local_models();
    let tiers = model_tiers();
    default_models_for_vram_with(vram_gb, &local_models, &tiers, &catalog_ref)
}

fn default_models_for_vram_with<F>(
    vram_gb: f64,
    local_models: &[String],
    tiers: &[(String, f64)],
    catalog_ref: &F,
) -> Vec<String>
where
    F: Fn(&str) -> String,
{
    let mut models = auto_model_pack_with(vram_gb, local_models, tiers, catalog_ref);
    for m in demand_seed_models_with(catalog_ref) {
        if !models.contains(&m) {
            models.push(m);
        }
    }
    models
}

#[cfg(test)]
mod auto_pack_tests {
    use super::*;

    fn identity_ref(name: &str) -> String {
        name.to_string()
    }

    fn test_tiers() -> Vec<(String, f64)> {
        [
            ("MiniMax-M2.5-Q4_K_M", 151.8),
            ("Qwen3-Coder-Next-Q4_K_M", 52.8),
            ("GLM-4.7-Flash-Q4_K_M", 19.8),
            ("Qwen3.5-27B-Q4_K_M", 18.7),
            ("Gemma-4-E4B-it-Q4_K_M", 5.1),
            ("Qwen3-4B-Q4_K_M", 2.75),
        ]
        .into_iter()
        .map(|(name, size)| (name.to_string(), size))
        .collect()
    }

    fn test_auto_model_pack(vram_gb: f64) -> Vec<String> {
        auto_model_pack_with(vram_gb, &[], &test_tiers(), &identity_ref)
    }

    fn assert_single_pack_model(pack: &[String], alias: &str) {
        assert_eq!(pack.len(), 1);
        assert_eq!(pack[0], alias);
    }

    fn assert_contains_catalog_alias(models: &[String], alias: &str) {
        assert!(models.iter().any(|model| model == alias));
    }

    #[test]
    fn pack_4gb_uses_small_node_default() {
        let pack = test_auto_model_pack(4.0);
        assert_single_pack_model(&pack, SMALL_NODE_AUTO_TIER.model_ref);
    }

    #[test]
    fn pack_8gb_uses_small_node_default() {
        let pack = test_auto_model_pack(8.0);
        assert_single_pack_model(&pack, SMALL_NODE_AUTO_TIER.model_ref);
    }

    #[test]
    fn small_node_tier_respects_fit_floor_and_upper_boundary() {
        assert_eq!(small_node_default_model(0.99), None);
        assert_eq!(
            small_node_default_model(1.0),
            Some(SMALL_NODE_AUTO_TIER.model_ref)
        );
        assert_eq!(
            small_node_default_model(8.0),
            Some(SMALL_NODE_AUTO_TIER.model_ref)
        );
        assert_eq!(small_node_default_model(8.6), None);
    }

    #[test]
    fn an_8_gib_card_is_a_small_node() {
        // An 8 GiB RX 6600 XT with no driver reserve reports 8,589,934,592
        // bytes of device memory (#3336).
        let eight_gib_card_gb = 8_589_934_592_f64 / 1e9;
        assert_eq!(
            small_node_default_model(eight_gib_card_gb),
            Some(SMALL_NODE_AUTO_TIER.model_ref)
        );
        let pack = test_auto_model_pack(eight_gib_card_gb);
        assert_single_pack_model(&pack, SMALL_NODE_AUTO_TIER.model_ref);
    }

    #[test]
    fn new_small_mesh_starts_with_default_before_demand_seeds() {
        let models = default_models_for_vram_with(4.0, &[], &test_tiers(), &identity_ref);
        assert_eq!(
            models.first().map(String::as_str),
            Some(SMALL_NODE_AUTO_TIER.model_ref)
        );
        assert_contains_catalog_alias(&models, "Qwen3-4B-Q4_K_M");
    }

    #[test]
    fn pack_16gb_single() {
        let pack = test_auto_model_pack(16.0);
        assert_single_pack_model(&pack, "Gemma-4-E4B-it-Q4_K_M");
    }

    #[test]
    fn pack_24gb_vision() {
        let pack = test_auto_model_pack(24.0);
        assert_single_pack_model(&pack, "Qwen3.5-27B-Q4_K_M");
    }

    #[test]
    fn pack_50gb_glm_flash() {
        let pack = test_auto_model_pack(50.0);
        assert_single_pack_model(&pack, "GLM-4.7-Flash-Q4_K_M");
    }

    #[test]
    fn pack_63gb_frontier_coder() {
        let pack = test_auto_model_pack(63.0);
        assert_single_pack_model(&pack, "Qwen3-Coder-Next-Q4_K_M");
    }

    #[test]
    fn pack_85gb_frontier_coder() {
        let pack = test_auto_model_pack(85.0);
        assert_single_pack_model(&pack, "Qwen3-Coder-Next-Q4_K_M");
    }

    #[test]
    fn pack_206gb_minimax() {
        let pack = test_auto_model_pack(206.0);
        assert_single_pack_model(&pack, "MiniMax-M2.5-Q4_K_M");
    }

    #[test]
    fn pack_between_tiers_falls_through() {
        // 40GB: below 50GB tier, falls to 24GB tier (Qwen3.5-27B)
        let pack = test_auto_model_pack(40.0);
        assert_single_pack_model(&pack, "Qwen3.5-27B-Q4_K_M");
    }

    #[test]
    fn demand_seeds_are_separate() {
        let seeds = demand_seed_models_with(&identity_ref);
        assert!(seeds.len() >= 4);
        assert_contains_catalog_alias(&seeds, "Qwen3-0.6B-Q4_K_M");
        assert_contains_catalog_alias(&seeds, "Qwen3-Coder-Next-Q4_K_M");
    }

    #[test]
    fn default_models_includes_both() {
        let pack = test_auto_model_pack(30.0);
        let seeds = demand_seed_models_with(&identity_ref);
        let all = default_models_for_vram_with(30.0, &[], &test_tiers(), &identity_ref);
        // Pack models come first
        for m in &pack {
            assert!(
                all.contains(m),
                "pack model {m} missing from default_models"
            );
        }
        // Seeds are also present
        for m in &seeds {
            assert!(
                all.contains(m),
                "seed model {m} missing from default_models"
            );
        }
        // No duplicates
        let mut deduped = all.clone();
        deduped.sort();
        deduped.dedup();
        assert_eq!(all.len(), deduped.len());
    }
}
