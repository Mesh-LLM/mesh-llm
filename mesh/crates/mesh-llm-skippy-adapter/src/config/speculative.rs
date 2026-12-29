use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use skippy_api::speculative::{incompatible_draft_pair_reason, scan_model_metadata};
use skippy_config::speculative::validate_draft_min_max;
use skippy_runtime::package::{
    PackageExtensionPolicyInfo, PackageGenerationInfo, PackageSpeculativeDecodingInfo,
    PackageSpeculativeProposerInfo, PackageSpeculativeStrategyInfo, PackageWindowPolicyInfo,
};
use skippy_serving::{
    DFLASH_STRATEGY, NativeMtpProposalConfig, NgramExtensionConfig, NgramProposalConfig,
    NgramProposerKind, SpeculativeDecodeConfig, VerifyWindowConfig,
};

use super::dflash::{
    DFlashDefaultSelection, DFlashSelection, choose_dflash_draft, dflash_decode_config,
    dflash_max_draft_tokens, draft_context_available,
};
use super::draft_source::{choose_draft_model_path, take_split_companion};
use super::support::{
    non_auto_string, pick_owned, pick_string, pick_string_owned, resolve_bool_or_auto,
};
use super::types::ResolvedSpeculativeConfig;
use mesh_llm_config::{BoolOrAuto, SpeculativeConfig};
use skippy_model_artifact::gguf::{GgufCompactMeta, is_mtp_companion};

pub(super) fn resolve_speculative_config(
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
    _model_id: &str,
    model_path: &Path,
    package_generation: Option<&PackageGenerationInfo>,
    target_meta: Option<&GgufCompactMeta>,
    split: bool,
) -> Result<ResolvedSpeculativeConfig> {
    let resolve = |dflash_over_auto_mtp| {
        resolve_speculative(
            model_config,
            global_config,
            model_path,
            package_generation,
            target_meta,
            split,
            dflash_over_auto_mtp,
        )
    };
    let mut resolved = resolve(true)?;
    if resolved.default_dflash.is_some() {
        // The plan this default replaced, if it replaced automatic native MTP.
        let without = resolve(false)?;
        if without.default_dflash.is_none() {
            resolved.native_mtp_fallback = Some(Box::new(without));
        }
    }
    Ok(resolved)
}

/// The configured N-gram `(min, max)` lengths, model settings over global ones.
fn pick_ngram_range(
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
) -> (u32, u32) {
    let ngram_min = super::support::pick_value(
        model_config.and_then(|config| config.ngram_min),
        global_config.and_then(|config| config.ngram_min),
        0,
    );
    let ngram_max = super::support::pick_value(
        model_config.and_then(|config| config.ngram_max),
        global_config.and_then(|config| config.ngram_max),
        0,
    );
    (ngram_min, ngram_max)
}

/// Whether speculation may default on: `spec_default = false` turns that off
/// unless the config names a strategy.
fn auto_defaults_enabled(
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
) -> bool {
    let spec_default = pick_owned(
        model_config.and_then(|config| config.spec_default.as_ref()),
        global_config.and_then(|config| config.spec_default.as_ref()),
    );
    let has_explicit_strategy = model_config
        .and_then(|config| config.strategy.as_ref())
        .is_some()
        || global_config
            .and_then(|config| config.strategy.as_ref())
            .is_some();
    !matches!(spec_default, Some(BoolOrAuto::Bool(false))) || has_explicit_strategy
}

/// Whether native MTP runs, and with which draft.
struct NativeMtpChoice {
    strategy: String,
    native_mtp_enabled: bool,
    draft_model_path: Option<PathBuf>,
    ignored_companion: Option<(PathBuf, String)>,
    /// The config or the model's directory has a companion that isn't used.
    companion_dropped: bool,
}

fn choose_native_mtp(
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
    model_path: &Path,
    package_generation: Option<&PackageGenerationInfo>,
    split: bool,
    auto_defaults_enabled: bool,
) -> Result<NativeMtpChoice> {
    let strategy = pick_string_owned(
        model_config.and_then(|config| config.strategy.as_deref()),
        global_config.and_then(|config| config.strategy.as_deref()),
        Some("auto"),
    );
    let mut draft_model_path =
        choose_draft_model_path(model_config, global_config, model_path, &strategy, split);
    let ignored_companion = split
        .then(|| take_split_companion(&mut draft_model_path, &strategy))
        .flatten()
        .map(|companion| (companion, "a split does not use one".to_string()));
    let split_drops_companion = ignored_companion.is_some();
    let has_mtp_companion = draft_model_path.as_deref().is_some_and(is_mtp_companion);
    let supports_native_mtp = package_generation_supports_native_mtp(package_generation)
        || direct_gguf_supports_native_mtp(model_path)
        || draft_model_path
            .as_ref()
            .is_some_and(|path| path.is_file() && direct_gguf_supports_native_mtp(path));
    // Only a direct GGUF load retries without a companion that cannot attach. A
    // package, a directory, takes one only for `strategy = "mtp"`.
    let native_mtp_by_default = auto_defaults_enabled
        && (package_generation_or_direct_default_supports_native_mtp(
            package_generation,
            model_path,
        ) || (has_mtp_companion && !model_path.is_dir()));
    // A split ignores the companion, so it must not fail for want of one.
    let strategy = if split_drops_companion && strategy == "mtp" && !supports_native_mtp {
        "disabled".to_string()
    } else {
        strategy
    };
    let (strategy, native_mtp_enabled) = resolve_native_mtp_strategy(
        strategy,
        native_mtp_by_default,
        supports_native_mtp,
        draft_model_path.as_deref(),
        package_generation,
    )?;
    // A companion has no trunk, so it cannot run as an ordinary draft.
    let companion_dropped = split_drops_companion || (has_mtp_companion && !native_mtp_enabled);
    if companion_dropped {
        draft_model_path = None;
    }
    Ok(NativeMtpChoice {
        strategy,
        native_mtp_enabled,
        draft_model_path,
        ignored_companion,
        companion_dropped,
    })
}

/// `dflash_over_auto_mtp` lets a known DFlash pairing replace native MTP that
/// is on only by default.
fn resolve_speculative(
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
    model_path: &Path,
    package_generation: Option<&PackageGenerationInfo>,
    target_meta: Option<&GgufCompactMeta>,
    split: bool,
    dflash_over_auto_mtp: bool,
) -> Result<ResolvedSpeculativeConfig> {
    let auto_defaults_enabled = auto_defaults_enabled(model_config, global_config);
    let NativeMtpChoice {
        strategy,
        mut native_mtp_enabled,
        mut draft_model_path,
        mut ignored_companion,
        companion_dropped,
    } = choose_native_mtp(
        model_config,
        global_config,
        model_path,
        package_generation,
        split,
        auto_defaults_enabled,
    )?;
    let mtp_yields = mtp_yields(dflash_over_auto_mtp, &strategy, model_config, global_config);
    let mut mode = pick_string_owned(
        model_config.and_then(|config| config.mode.as_deref()),
        global_config.and_then(|config| config.mode.as_deref()),
        Some("auto"),
    );
    if companion_dropped && mode == "draft" {
        mode = "disabled".to_string();
    }
    let configured_draft_max_tokens = super::support::pick_value(
        model_config.and_then(|config| config.draft_max_tokens),
        global_config.and_then(|config| config.draft_max_tokens),
        0,
    );
    let mut draft_max_tokens = configured_draft_max_tokens;
    if (mode == "draft" || (mode == "auto" && draft_model_path.is_some())) && draft_max_tokens == 0
    {
        draft_max_tokens = skippy_config::local_serving::DRAFT_MODEL_TOKENS as u32;
    }
    let mut draft_min_tokens = super::support::pick_value(
        model_config.and_then(|config| config.draft_min_tokens),
        global_config.and_then(|config| config.draft_min_tokens),
        0,
    );
    let draft_n_gpu_layers = pick_owned(
        model_config.and_then(|config| config.draft_gpu_layers),
        global_config.and_then(|config| config.draft_gpu_layers),
    );
    let (ngram_min, ngram_max) = pick_ngram_range(model_config, global_config);
    let pairing_fault = normalize_pairing_fault(pick_string(
        model_config.and_then(|config| config.pairing_fault.as_deref()),
        global_config.and_then(|config| config.pairing_fault.as_deref()),
        Some("warn_disable"),
    ));
    if let Some((dflash_draft, default_dflash)) = choose_dflash_draft(
        &DFlashSelection {
            strategy: &strategy,
            mode: &mode,
            draft_model_path: draft_model_path.as_deref(),
        },
        &DFlashDefaultSelection {
            auto_defaults_enabled,
            draft_context_available: draft_context_available(),
            native_mtp_decides: native_mtp_enabled && !mtp_yields,
            has_ngram_settings: ngram_min > 0 || ngram_max > 0,
            package_generation,
            target_meta,
            model_path,
        },
    )? {
        let draft_max_tokens = dflash_max_draft_tokens(
            configured_draft_max_tokens,
            default_dflash.as_ref(),
            &dflash_draft,
        );
        let base = resolve_decode_config(DecodeResolutionInput {
            requested_strategy: "disabled",
            native_mtp_enabled: false,
            draft_max_tokens: 0,
            draft_min_tokens: 0,
            model_config,
            global_config,
            package_generation,
            has_draft_model: false,
            package_default_allowed: true,
        })?;
        let decode = dflash_decode_config(base, &strategy, &dflash_draft, draft_max_tokens);
        decode.validate()?;
        return Ok(ResolvedSpeculativeConfig {
            strategy,
            native_mtp_enabled: false,
            // The draft travels in the plan; the separate draft runner stays off.
            mode: "disabled".to_string(),
            draft_model_path: None,
            ignored_companion,
            pairing_fault,
            draft_max_tokens,
            draft_max_tokens_configured: configured_draft_max_tokens > 0,
            draft_min_tokens: 0,
            explicit: default_dflash.is_none(),
            draft_n_gpu_layers,
            decode,
            default_dflash,
            native_mtp_fallback: None,
        });
    }
    let explicit = mode != "auto"
        || draft_model_path.is_some()
        || draft_max_tokens > 0
        || draft_min_tokens > 0
        || draft_n_gpu_layers.is_some()
        || ngram_min > 0
        || ngram_max > 0;
    if mode == "disabled" && draft_model_path.is_some() {
        bail!("skippy speculative draft source cannot be set when speculative.mode = \"disabled\"");
    }
    let effective_draft_max_tokens = resolved_draft_max_tokens(
        native_mtp_enabled,
        draft_max_tokens,
        package_native_mtp_draft_tokens(&strategy, package_generation),
    );
    if companion_dropped {
        // The minimum was set for the companion, whose default maximum is higher.
        draft_min_tokens = draft_min_tokens.min(effective_draft_max_tokens);
    }
    validate_draft_min_max(draft_min_tokens, effective_draft_max_tokens)
        .map_err(anyhow::Error::msg)?;
    let native_mtp_sidecar_disabled = if native_mtp_enabled && draft_model_path.is_some() {
        let unfit =
            take_unfit_companion(&mut draft_model_path, pairing_fault.as_str(), model_path)?;
        native_mtp_enabled = unfit.is_none();
        ignored_companion = ignored_companion.or(unfit);
        mode = "disabled".to_string();
        !native_mtp_enabled
    } else if mode == "draft" || (mode == "auto" && draft_model_path.is_some()) {
        resolve_draft_speculative_mode(
            &mut mode,
            &mut draft_model_path,
            draft_max_tokens,
            pairing_fault.as_str(),
            model_path,
        )?;
        false
    } else {
        mode = "disabled".to_string();
        draft_model_path = None;
        false
    };
    let decode_strategy = if native_mtp_sidecar_disabled {
        "disabled"
    } else {
        strategy.as_str()
    };
    let mut decode = resolve_decode_config(DecodeResolutionInput {
        requested_strategy: decode_strategy,
        native_mtp_enabled,
        draft_max_tokens: effective_draft_max_tokens,
        draft_min_tokens,
        model_config,
        global_config,
        package_generation,
        has_draft_model: mode == "draft" && draft_model_path.is_some(),
        package_default_allowed: auto_defaults_enabled,
    })?;
    decode.requested_strategy.clone_from(&strategy);
    // Skippy names a plain draft-model plan "draft-model"; keep the label the same.
    if mode == "draft" && draft_model_path.is_some() && decode.effective_strategy == "disabled" {
        decode.effective_strategy = "draft-model".to_string();
    }
    // A standalone N-gram plan (no native MTP, no draft model) runs in the
    // legacy `ngram` mode so the embedded frontend derives its window from the
    // proposer's proposal limit.
    if !native_mtp_enabled && mode != "draft" && decode.ngram.is_some() {
        mode = "ngram".to_string();
    }
    Ok(ResolvedSpeculativeConfig {
        strategy: strategy.clone(),
        native_mtp_enabled,
        mode,
        draft_model_path,
        ignored_companion,
        pairing_fault,
        draft_max_tokens: effective_draft_max_tokens,
        draft_max_tokens_configured: configured_draft_max_tokens > 0,
        draft_min_tokens,
        explicit,
        draft_n_gpu_layers,
        decode,
        default_dflash: None,
        native_mtp_fallback: None,
    })
}

/// Whether native MTP may yield to a known DFlash pairing. Under `auto` it is
/// on because the model carries NextN layers, not because anyone asked for
/// it, unless either layer tunes native MTP.
fn mtp_yields(
    dflash_over_auto_mtp: bool,
    strategy: &str,
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
) -> bool {
    dflash_over_auto_mtp
        && strategy == "auto"
        && ![model_config, global_config]
            .into_iter()
            .flatten()
            .any(|config| {
                config.native_mtp_reject_cooldown_tokens.is_some()
                    || config.native_mtp_suppress_cooldown_drafts.is_some()
                    || config.native_mtp_suppress_cooldown_draft_limit.is_some()
            })
}

fn resolve_native_mtp_strategy(
    strategy: String,
    native_mtp_by_default: bool,
    supports_native_mtp: bool,
    draft: Option<&Path>,
    package_generation: Option<&PackageGenerationInfo>,
) -> Result<(String, bool)> {
    let native_mtp_enabled = match strategy.as_str() {
        "auto" => native_mtp_by_default,
        "mtp" => {
            if !supports_native_mtp {
                let draft = match draft {
                    Some(draft) if draft.is_file() => {
                        format!(": the draft {} holds no MTP blocks", draft.display())
                    }
                    Some(draft) => format!(": the draft {} is not on disk", draft.display()),
                    None => String::new(),
                };
                bail!(
                    "skippy speculative.strategy = \"mtp\" requires proven native MTP support{draft}"
                );
            }
            true
        }
        "ngram-cache" | "ngram-suffix" | DFLASH_STRATEGY => false,
        "disabled" => false,
        package_strategy if package_strategy_exists(package_generation, package_strategy) => {
            let speculative = package_generation
                .and_then(|generation| generation.speculative_decoding.as_ref())
                .expect("checked package strategy exists");
            strategy_uses_native_mtp(speculative, package_strategy)
        }
        _ => bail!(
            "skippy speculative.strategy must be auto, disabled, mtp, ngram-cache, ngram-suffix, dflash, or a strategy declared by model-package.json"
        ),
    };
    Ok((strategy, native_mtp_enabled))
}

struct DecodeResolutionInput<'a> {
    requested_strategy: &'a str,
    native_mtp_enabled: bool,
    draft_max_tokens: u32,
    draft_min_tokens: u32,
    model_config: Option<&'a SpeculativeConfig>,
    global_config: Option<&'a SpeculativeConfig>,
    package_generation: Option<&'a PackageGenerationInfo>,
    has_draft_model: bool,
    /// Whether `auto` may take the package's default plan. Off with
    /// `spec_default = false` (or `--no-draft`) and no explicit strategy, so
    /// a package default such as `ngram-cache` stays off like every other
    /// automatic default; an explicitly named strategy is unaffected.
    package_default_allowed: bool,
}

#[allow(clippy::too_many_lines)]
fn resolve_decode_config(input: DecodeResolutionInput<'_>) -> Result<SpeculativeDecodeConfig> {
    let package_plan = if input.requested_strategy == "auto" && !input.package_default_allowed {
        None
    } else {
        package_decode_config(input.requested_strategy, input.package_generation)?
    };
    let mut config = package_plan.unwrap_or_else(SpeculativeDecodeConfig::default);
    config.requested_strategy = input.requested_strategy.to_string();
    config.draft_acceptance_threshold = pick_owned(
        input
            .model_config
            .and_then(|config| config.draft_acceptance_threshold),
        input
            .global_config
            .and_then(|config| config.draft_acceptance_threshold),
    )
    .unwrap_or_default();
    config.draft_split_probability = pick_owned(
        input
            .model_config
            .and_then(|config| config.draft_split_probability),
        input
            .global_config
            .and_then(|config| config.draft_split_probability),
    )
    .unwrap_or_default();
    config.draft_device = pick_owned(
        input
            .model_config
            .and_then(|config| config.draft_device.clone()),
        input
            .global_config
            .and_then(|config| config.draft_device.clone()),
    );
    config.draft_threads = pick_owned(
        input.model_config.and_then(|config| config.draft_threads),
        input.global_config.and_then(|config| config.draft_threads),
    );
    config.draft_cache_type_k = pick_string_owned(
        input
            .model_config
            .and_then(|config| non_auto_string(config.draft_cache_type_k.as_deref())),
        input
            .global_config
            .and_then(|config| non_auto_string(config.draft_cache_type_k.as_deref())),
        Some("f16"),
    );
    config.draft_cache_type_v = pick_string_owned(
        input
            .model_config
            .and_then(|config| non_auto_string(config.draft_cache_type_v.as_deref())),
        input
            .global_config
            .and_then(|config| non_auto_string(config.draft_cache_type_v.as_deref())),
        Some("f16"),
    );
    // DFlash resolves its base as "disabled", and the gate still governs it.
    resolve_gate_settings(&mut config, input.model_config, input.global_config)?;

    if input.requested_strategy == "disabled" {
        // A model-level disable must ignore proposer, extension, and native-MTP
        // state inherited from [defaults] or package metadata; otherwise the mode
        // override below would re-enable speculation from those settings.
        config.ngram = None;
        config.extension = None;
        config.native_mtp.enabled = false;
        config.effective_strategy = "disabled".to_string();
        return Ok(config);
    }

    if input.native_mtp_enabled {
        config.native_mtp.enabled = true;
        config.native_mtp.max_draft_tokens = input.draft_max_tokens.max(1) as usize;
        config.native_mtp.min_draft_tokens = input.draft_min_tokens as usize;
    }
    if config.native_mtp.enabled && config.effective_strategy == "disabled" {
        config.effective_strategy = "native-mtp".to_string();
    }

    let ngram_min = pick_optional_u32(
        input.model_config.and_then(|config| config.ngram_min),
        input.global_config.and_then(|config| config.ngram_min),
    );
    let ngram_max = pick_optional_u32(
        input.model_config.and_then(|config| config.ngram_max),
        input.global_config.and_then(|config| config.ngram_max),
    );
    let ngram_max_proposal_tokens = pick_optional_u32(
        input
            .model_config
            .and_then(|config| config.ngram_max_proposal_tokens),
        input
            .global_config
            .and_then(|config| config.ngram_max_proposal_tokens),
    );
    let ngram_proposer = input
        .model_config
        .and_then(|config| config.ngram_proposer.clone())
        .or_else(|| {
            input
                .global_config
                .and_then(|config| config.ngram_proposer.clone())
        });
    if config.ngram.is_none() && ngram_min.is_none() && ngram_max.is_none() {
        config.ngram = default_suffix_proposal(input.requested_strategy, ngram_proposer.as_deref());
    }
    let ngram_min = ngram_min.unwrap_or_default();
    let ngram_max = ngram_max.unwrap_or_default();
    // An explicitly requested standalone N-gram strategy must build a proposer
    // even when both bounds are omitted, so resolution fails loudly instead of
    // succeeding with no proposer.
    let explicit_standalone_ngram =
        matches!(input.requested_strategy, "ngram-cache" | "ngram-suffix");
    if explicit_standalone_ngram || config.ngram.is_some() || ngram_min > 0 || ngram_max > 0 {
        let existing = config.ngram.as_ref();
        let min_ngram = nonzero_or(
            ngram_min,
            existing.map_or(0, |ngram| ngram.min_ngram as u32),
        );
        let max_ngram = nonzero_or(
            ngram_max,
            existing.map_or(0, |ngram| ngram.max_ngram as u32),
        );
        if min_ngram == 0 || max_ngram == 0 || min_ngram > max_ngram {
            bail!(
                "skippy speculative N-gram proposer requires both ngram_min and ngram_max with 0 < ngram_min <= ngram_max"
            );
        }
        let kind = match ngram_proposer.as_deref() {
            Some("cache") => NgramProposerKind::Cache,
            Some("suffix") => NgramProposerKind::Suffix,
            None => existing.map_or(
                match input.requested_strategy {
                    "ngram-suffix" => NgramProposerKind::Suffix,
                    _ => NgramProposerKind::Cache,
                },
                |ngram| ngram.kind,
            ),
            Some(_) => unreachable!("validated by mesh configuration"),
        };
        let max_proposal_tokens = ngram_max_proposal_tokens
            .map(|value| value as usize)
            .unwrap_or_else(|| {
                existing.map_or(max_ngram as usize, |ngram| ngram.max_proposal_tokens)
            });
        config.ngram = Some(NgramProposalConfig {
            kind,
            min_ngram: min_ngram as usize,
            max_ngram: max_ngram as usize,
            max_proposal_tokens,
        });
    }

    if config.native_mtp.enabled
        && let Some(ngram) = config.ngram.as_ref()
    {
        config.effective_strategy = match ngram.kind {
            NgramProposerKind::Cache => "native-mtp+ngram-cache",
            NgramProposerKind::Suffix => "native-mtp+ngram-suffix",
        }
        .to_string();
        if config.extension.is_none() {
            config.extension = Some(NgramExtensionConfig {
                max_tokens: ngram.max_proposal_tokens,
            });
        }
    } else if let Some(ngram) = config.ngram.as_ref() {
        config.effective_strategy = ngram_effective_strategy(ngram.kind).to_string();
    }

    let extension_max = pick_optional_u32(
        input
            .model_config
            .and_then(|config| config.extension_max_tokens),
        input
            .global_config
            .and_then(|config| config.extension_max_tokens),
    );
    if extension_max.is_some() {
        let Some(extension) = config.extension.as_mut() else {
            bail!(
                "skippy speculative extension controls require native MTP and an N-gram proposer"
            );
        };
        if let Some(value) = extension_max {
            extension.max_tokens = value as usize;
        }
    }
    if config.extension.is_some() && (!config.native_mtp.enabled || config.ngram.is_none()) {
        bail!("skippy speculative extension requires both native MTP and an N-gram proposer");
    }

    config.native_mtp.reject_cooldown_tokens = pick_optional_u32(
        input
            .model_config
            .and_then(|config| config.native_mtp_reject_cooldown_tokens),
        input
            .global_config
            .and_then(|config| config.native_mtp_reject_cooldown_tokens),
    )
    .map_or(config.native_mtp.reject_cooldown_tokens, |value| {
        value as usize
    });
    config.native_mtp.suppress_cooldown_drafts = pick_owned(
        input
            .model_config
            .and_then(|config| config.native_mtp_suppress_cooldown_drafts),
        input
            .global_config
            .and_then(|config| config.native_mtp_suppress_cooldown_drafts),
    )
    .unwrap_or(config.native_mtp.suppress_cooldown_drafts);
    config.native_mtp.suppress_cooldown_draft_limit = pick_optional_u32(
        input
            .model_config
            .and_then(|config| config.native_mtp_suppress_cooldown_draft_limit),
        input
            .global_config
            .and_then(|config| config.native_mtp_suppress_cooldown_draft_limit),
    )
    .map_or(config.native_mtp.suppress_cooldown_draft_limit, |value| {
        value as usize
    });
    config.verify_window.min_tokens = pick_optional_u32(
        input
            .model_config
            .and_then(|config| config.verify_window_min_tokens),
        input
            .global_config
            .and_then(|config| config.verify_window_min_tokens),
    )
    .map_or(config.verify_window.min_tokens, |value| value as usize);
    config.verify_window.max_tokens = pick_optional_u32(
        input
            .model_config
            .and_then(|config| config.verify_window_max_tokens),
        input
            .global_config
            .and_then(|config| config.verify_window_max_tokens),
    )
    .map_or(config.verify_window.max_tokens, |value| value as usize);
    config.verify_window.pipeline_depth = pick_optional_u32(
        input
            .model_config
            .and_then(|config| config.verify_window_pipeline_depth),
        input
            .global_config
            .and_then(|config| config.verify_window_pipeline_depth),
    )
    .map_or(config.verify_window.pipeline_depth, |value| value as usize);
    // A number, or "auto" to let the per-deployment search decide. `auto` is
    // not a value the engine can use, so it sets a flag instead and leaves the
    // token figure at fixed-depth admission until the search moves it — the
    // measured cost of guessing a shallow budget is a 10% loss, so an unsearched
    // "auto" must not guess.
    match input
        .model_config
        .and_then(|config| config.verify_window_runahead_tokens.as_ref())
        .or_else(|| {
            input
                .global_config
                .and_then(|config| config.verify_window_runahead_tokens.as_ref())
        }) {
        None => {}
        Some(mesh_llm_config::IntegerOrString::String(value))
            if value.eq_ignore_ascii_case("auto") =>
        {
            config.verify_window.runahead_auto = true;
        }
        Some(mesh_llm_config::IntegerOrString::String(_)) => {
            bail!(
                "skippy speculative verify_window_runahead_tokens must be an integer or \"auto\""
            );
        }
        Some(mesh_llm_config::IntegerOrString::Integer(value)) => {
            config.verify_window.runahead_max_tokens = usize::try_from(*value).map_err(|_| {
                anyhow::anyhow!(
                    "skippy speculative verify_window_runahead_tokens must not be negative"
                )
            })?;
        }
    }
    if config.verify_window.min_tokens > config.verify_window.max_tokens {
        bail!("skippy speculative verify window requires min_tokens <= max_tokens");
    }
    let ngram_fallback = pick_string(
        input
            .model_config
            .and_then(|value| value.ngram_fallback.as_deref()),
        input
            .global_config
            .and_then(|value| value.ngram_fallback.as_deref()),
        None,
    );
    config.ngram_fallback_draft = match ngram_fallback {
        "draft" => {
            if config.ngram.is_none() {
                bail!("skippy speculative ngram_fallback = \"draft\" requires an N-gram strategy");
            }
            // Both of these would otherwise start cleanly and never take the
            // fallback path: the operator gets baseline behaviour and a
            // telemetry counter stuck at zero, indistinguishable from a
            // proposer that simply never missed.
            if !input.has_draft_model {
                bail!(
                    "skippy speculative ngram_fallback = \"draft\" requires speculative.draft_model"
                );
            }
            if config.verify_window.pipeline_depth <= 1 {
                bail!(
                    "skippy speculative ngram_fallback = \"draft\" requires verify_window_pipeline_depth > 1; the classic serial draft loop is authoritative at depth 1"
                );
            }
            true
        }
        "none" | "" => false,
        other => bail!("skippy speculative ngram_fallback must be draft or none, got {other}"),
    };
    config.validate()?;
    Ok(config)
}

fn package_decode_config(
    requested_strategy: &str,
    package_generation: Option<&PackageGenerationInfo>,
) -> Result<Option<SpeculativeDecodeConfig>> {
    let Some(speculative) =
        package_generation.and_then(|generation| generation.speculative_decoding.as_ref())
    else {
        return Ok(None);
    };
    let strategy_name = if requested_strategy == "auto" {
        speculative.default.as_str()
    } else {
        requested_strategy
    };
    let Some(strategy) = speculative.strategies.get(strategy_name) else {
        return Ok(None);
    };
    let (native_mtp, ngram) = match strategy.strategy_type.as_str() {
        "native-mtp" => (
            native_proposer_config(
                strategy
                    .proposer
                    .as_deref()
                    .and_then(|name| speculative.proposers.get(name)),
                strategy,
            )?,
            None,
        ),
        "ngram-cache" | "ngram-suffix" => (
            NativeMtpProposalConfig {
                enabled: false,
                max_draft_tokens: 0,
                min_draft_tokens: 0,
                reject_cooldown_tokens: 0,
                suppress_cooldown_drafts: false,
                suppress_cooldown_draft_limit: 0,
            },
            Some(ngram_proposer_config(
                strategy
                    .proposer
                    .as_deref()
                    .and_then(|name| speculative.proposers.get(name)),
            )?),
        ),
        "composite" => {
            let primary = strategy
                .primary
                .as_deref()
                .and_then(|name| speculative.proposers.get(name))
                .ok_or_else(|| anyhow::anyhow!("package speculative strategy {strategy_name} has no native MTP primary proposer"))?;
            let extender = strategy
                .extender
                .as_deref()
                .and_then(|name| speculative.proposers.get(name))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "package speculative strategy {strategy_name} has no N-gram extender"
                    )
                })?;
            (
                native_proposer_config(Some(primary), strategy)?,
                Some(ngram_proposer_config(Some(extender))?),
            )
        }
        // The DFlash draft is chosen with the catalog defaults; a package
        // `dflash` strategy with no draft for this backend serves without
        // speculation.
        "dflash" => return Ok(None),
        other => bail!("package speculative strategy {strategy_name} has unsupported type {other}"),
    };
    let extension = strategy.extension_policy.as_ref().map(extension_config);
    let verify_window = strategy
        .window_policy
        .as_ref()
        .map(verify_window_config)
        .unwrap_or(VerifyWindowConfig {
            min_tokens: 1,
            max_tokens: 4,
            pipeline_depth: 1,
            runahead_max_tokens: 0,
            runahead_auto: false,
        });
    let effective_strategy = match (native_mtp.enabled, ngram.as_ref().map(|value| value.kind)) {
        (true, Some(NgramProposerKind::Cache)) => "native-mtp+ngram-cache",
        (true, Some(NgramProposerKind::Suffix)) => "native-mtp+ngram-suffix",
        (true, None) => "native-mtp",
        (false, Some(kind)) => ngram_effective_strategy(kind),
        (false, None) => "disabled",
    };
    Ok(Some(SpeculativeDecodeConfig {
        requested_strategy: requested_strategy.to_string(),
        effective_strategy: effective_strategy.to_string(),
        native_mtp,
        ngram,
        extension,
        verify_window,
        ngram_fallback_draft: false,
        ..SpeculativeDecodeConfig::default()
    }))
}

fn native_proposer_config(
    proposer: Option<&PackageSpeculativeProposerInfo>,
    legacy_strategy: &PackageSpeculativeStrategyInfo,
) -> Result<NativeMtpProposalConfig> {
    let (proposer_type, prediction_depth, layer_indices) = proposer.map_or(
        (
            legacy_strategy.strategy_type.as_str(),
            legacy_strategy.prediction_depth,
            legacy_strategy.layer_indices.as_slice(),
        ),
        |proposer| {
            (
                proposer.proposer_type.as_str(),
                proposer.prediction_depth,
                proposer.layer_indices.as_slice(),
            )
        },
    );
    let Some(depth) = prediction_depth
        .filter(|depth| native_mtp_depth_is_executable(*depth, layer_indices.len()))
    else {
        bail!("package native MTP proposer is not valid for the embedded runtime");
    };
    if proposer_type != "native-mtp" {
        bail!("package native MTP proposer is not valid for the embedded runtime");
    }
    Ok(NativeMtpProposalConfig {
        enabled: true,
        max_draft_tokens: depth as usize,
        min_draft_tokens: 0,
        reject_cooldown_tokens: 0,
        suppress_cooldown_drafts: false,
        suppress_cooldown_draft_limit: 0,
    })
}

/// The runtime chains a single NextN block to any depth up to its draft limit;
/// multi-block heads draft at most one token per block.
fn native_mtp_depth_is_executable(depth: u32, layer_count: usize) -> bool {
    let max_depth = skippy_runtime::NativeMtpDraft::MAX_TOKENS;
    depth >= 1
        && depth as usize <= max_depth
        && (layer_count == 1 || (layer_count > 1 && depth as usize <= layer_count))
}

/// Draft depth the package recommends for the requested strategy, if any.
fn package_native_mtp_draft_tokens(
    requested_strategy: &str,
    package_generation: Option<&PackageGenerationInfo>,
) -> Option<u32> {
    package_decode_config(requested_strategy, package_generation)
        .ok()
        .flatten()
        .filter(|config| config.native_mtp.enabled)
        .and_then(|config| u32::try_from(config.native_mtp.max_draft_tokens).ok())
}

fn ngram_proposer_config(
    proposer: Option<&PackageSpeculativeProposerInfo>,
) -> Result<NgramProposalConfig> {
    let proposer = proposer
        .ok_or_else(|| anyhow::anyhow!("package N-gram strategy must reference a proposer"))?;
    let kind = match proposer.proposer_type.as_str() {
        "ngram-cache" => NgramProposerKind::Cache,
        "ngram-suffix" => NgramProposerKind::Suffix,
        other => bail!("package N-gram proposer has unsupported type {other}"),
    };
    let min_ngram = proposer
        .ngram_min
        .ok_or_else(|| anyhow::anyhow!("package N-gram proposer has no ngram_min"))?;
    let max_ngram = proposer
        .ngram_max
        .ok_or_else(|| anyhow::anyhow!("package N-gram proposer has no ngram_max"))?;
    let max_proposal_tokens = proposer.max_proposal_tokens.unwrap_or(max_ngram);
    Ok(NgramProposalConfig {
        kind,
        min_ngram: min_ngram as usize,
        max_ngram: max_ngram as usize,
        max_proposal_tokens: max_proposal_tokens as usize,
    })
}

/// The proposer of `ngram-suffix` when neither the settings nor the package
/// give its bounds, as with `--strategy interactive` alone. These are the values
/// the documentation uses. The cache proposer has no default: its match window
/// is too short for these.
fn default_suffix_proposal(strategy: &str, proposer: Option<&str>) -> Option<NgramProposalConfig> {
    (strategy == "ngram-suffix" && proposer != Some("cache")).then_some(NgramProposalConfig {
        kind: NgramProposerKind::Suffix,
        min_ngram: 5,
        max_ngram: 32,
        max_proposal_tokens: 48,
    })
}

fn extension_config(policy: &PackageExtensionPolicyInfo) -> NgramExtensionConfig {
    NgramExtensionConfig {
        max_tokens: policy.max_tokens as usize,
    }
}

fn verify_window_config(policy: &PackageWindowPolicyInfo) -> VerifyWindowConfig {
    VerifyWindowConfig {
        min_tokens: policy.min_window as usize,
        max_tokens: policy.max_window as usize,
        pipeline_depth: policy.pipeline_depth.unwrap_or(1) as usize,
        runahead_max_tokens: 0,
        runahead_auto: false,
    }
}

fn ngram_effective_strategy(kind: NgramProposerKind) -> &'static str {
    match kind {
        NgramProposerKind::Cache => "ngram-cache",
        NgramProposerKind::Suffix => "ngram-suffix",
    }
}

fn nonzero_or(value: u32, default: u32) -> u32 {
    if value == 0 { default } else { value }
}

fn pick_optional_u64(model: Option<u64>, global: Option<u64>) -> Option<u64> {
    model.or(global)
}

fn pick_optional_u32(model: Option<u32>, global: Option<u32>) -> Option<u32> {
    pick_owned(model, global)
}

fn package_strategy_exists(generation: Option<&PackageGenerationInfo>, strategy: &str) -> bool {
    generation
        .and_then(|generation| generation.speculative_decoding.as_ref())
        .is_some_and(|speculative| speculative.strategies.contains_key(strategy))
}

fn strategy_uses_native_mtp(
    speculative: &PackageSpeculativeDecodingInfo,
    strategy_name: &str,
) -> bool {
    let Some(strategy) = speculative.strategies.get(strategy_name) else {
        return false;
    };
    match strategy.strategy_type.as_str() {
        "native-mtp" => strategy
            .proposer
            .as_deref()
            .and_then(|name| speculative.proposers.get(name))
            .map_or(
                strategy.prediction_depth.is_some_and(|depth| {
                    native_mtp_depth_is_executable(depth, strategy.layer_indices.len())
                }),
                |proposer| proposer.proposer_type == "native-mtp",
            ),
        "composite" => strategy
            .primary
            .as_deref()
            .and_then(|name| speculative.proposers.get(name))
            .is_some_and(|proposer| proposer.proposer_type == "native-mtp"),
        _ => false,
    }
}

/// An explicit `draft_max_tokens` wins; otherwise native MTP drafts the depth
/// the package declares, or the runtime default.
fn resolved_draft_max_tokens(
    native_mtp_enabled: bool,
    draft_max_tokens: u32,
    package_draft_tokens: Option<u32>,
) -> u32 {
    if native_mtp_enabled && draft_max_tokens == 0 {
        return package_draft_tokens
            .unwrap_or(skippy_config::local_serving::NATIVE_MTP_DRAFT_TOKENS as u32);
    }
    draft_max_tokens
}

/// The gate's settings, promoted out of SKIPPY_SPECULATION_GATE so a strategy
/// can compose them (#2112 workstream 5 puts the gate under `balanced`). The
/// environment variable stays an override and is resolved inside
/// skippy-serving, so nothing here needs to read it.
fn resolve_gate_settings(
    config: &mut SpeculativeDecodeConfig,
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
) -> Result<()> {
    // `auto` means "let the built-in default decide", so it is not an answer.
    if let Some(enabled) = resolve_bool_or_auto(
        model_config
            .and_then(|config| config.gate.as_ref())
            .or_else(|| global_config.and_then(|config| config.gate.as_ref())),
        "speculative.gate",
    )? {
        config.gate.enabled = enabled;
    }
    if let Some(value) = pick_optional_u64(
        model_config.and_then(|config| config.gate_min_window_s),
        global_config.and_then(|config| config.gate_min_window_s),
    ) {
        config.gate.min_window_s = value;
    }
    if let Some(value) = pick_optional_u64(
        model_config.and_then(|config| config.gate_min_requests),
        global_config.and_then(|config| config.gate_min_requests),
    ) {
        config.gate.min_requests = value;
    }
    if let Some(value) = model_config
        .and_then(|config| config.gate_decisive_margin)
        .or_else(|| global_config.and_then(|config| config.gate_decisive_margin))
    {
        if !(value > 0.0 && value < 1.0) {
            bail!(
                "skippy speculative gate_decisive_margin must sit in (0, 1); got {value}. It is a \
                 fractional change in decode rate, and a margin of 0 or 1 makes every trial \
                 decisive or none of them"
            );
        }
        config.gate.decisive_margin = value;
    }
    if let Some(value) = pick_optional_u64(
        model_config.and_then(|config| config.gate_cooldown_s),
        global_config.and_then(|config| config.gate_cooldown_s),
    ) {
        config.gate.cooldown_s = value;
    }
    Ok(())
}

fn resolve_draft_speculative_mode(
    mode: &mut String,
    draft_model_path: &mut Option<PathBuf>,
    draft_max_tokens: u32,
    pairing_fault: &str,
    model_path: &Path,
) -> Result<()> {
    if draft_model_path.is_none() {
        bail!("skippy speculative draft mode requires an explicit draft_model_path");
    }
    if draft_max_tokens == 0 {
        bail!("skippy speculative draft mode requires draft_max_tokens > 0");
    }
    *mode = "draft".to_string();
    let draft_path = draft_model_path.as_ref().expect("checked above");
    if let Some(reason) = incompatible_draft_pair_reason(model_path, draft_path) {
        match pairing_fault {
            "warn_disable" => {
                *mode = "disabled".to_string();
                *draft_model_path = None;
            }
            "fail_open" => {}
            "fail_closed" => bail!("skippy incompatible speculative draft pairing: {reason}"),
            _ => unreachable!(),
        }
    }
    Ok(())
}

/// Takes away a companion made for another model, unless `pairing_fault` lets
/// it try, and says why.
fn take_unfit_companion(
    draft_model_path: &mut Option<PathBuf>,
    pairing_fault: &str,
    model_path: &Path,
) -> Result<Option<(PathBuf, String)>> {
    let companion = draft_model_path
        .as_ref()
        .expect("native MTP sidecar path is present");
    let Some(reason) = incompatible_draft_pair_reason(model_path, companion)
        .or_else(|| hidden_width_mismatch(model_path, companion))
    else {
        return Ok(None);
    };
    match pairing_fault {
        "warn_disable" => Ok(draft_model_path.take().map(|companion| (companion, reason))),
        "fail_open" => Ok(None),
        "fail_closed" => bail!("skippy incompatible native MTP sidecar pairing: {reason}"),
        _ => unreachable!(),
    }
}

/// The runtime attaches such a companion and then fails every request.
fn hidden_width_mismatch(model_path: &Path, companion: &Path) -> Option<String> {
    let [target, companion] = [model_path, companion]
        .map(|path| scan_model_metadata(path).map(|meta| meta.embedding_size));
    let (target, companion) = (target?, companion?);
    (target != companion && target > 0 && companion > 0).then(|| {
        format!("target hidden width {target} does not match companion hidden width {companion}")
    })
}

fn package_generation_or_direct_default_supports_native_mtp(
    generation: Option<&PackageGenerationInfo>,
    model_path: &Path,
) -> bool {
    package_generation_supports_default_native_mtp(generation)
        || direct_gguf_supports_native_mtp(model_path)
}

fn package_generation_supports_default_native_mtp(
    generation: Option<&PackageGenerationInfo>,
) -> bool {
    generation
        .and_then(|generation| generation.speculative_decoding.as_ref())
        .is_some_and(|speculative| strategy_uses_native_mtp(speculative, &speculative.default))
}

fn package_generation_supports_native_mtp(generation: Option<&PackageGenerationInfo>) -> bool {
    generation
        .and_then(|generation| generation.speculative_decoding.as_ref())
        .is_some_and(speculative_supports_native_mtp)
}

fn speculative_supports_native_mtp(speculative: &PackageSpeculativeDecodingInfo) -> bool {
    strategy_uses_native_mtp(speculative, "mtp")
}

fn direct_gguf_supports_native_mtp(model_path: &Path) -> bool {
    skippy_model_artifact::gguf::supports_native_mtp(model_path)
}

fn normalize_pairing_fault(value: &str) -> String {
    value.replace('-', "_")
}
