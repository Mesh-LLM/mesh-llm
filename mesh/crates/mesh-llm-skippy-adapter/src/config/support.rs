use anyhow::{Context, Result, bail};
use skippy_protocol::{CachePersistencePolicy, LowWaterPercent, ModelDiskBudget, StageKvCacheMode};
use std::num::NonZeroU64;

use super::types::{ResolvedStageKvCache, ResolvedStageKvCacheTemplate};
use mesh_llm_config::{
    BoolOrAuto, HardwareConfig, IntegerOrString, ModelConfigDefaults, ModelFitConfig,
    PrefixCacheConfig, PrefixCacheRecordFormat, PrefixCacheTurnPersistence, SkippyConfig,
    StringOrStringList,
};

pub(super) fn derive_fit_target_mib(
    allocatable_memory_bytes: Option<u64>,
    safety_margin_gb: f64,
) -> Option<u64> {
    let allocatable_mib = allocatable_memory_bytes?.checked_div(1024 * 1024)?;
    Some(allocatable_mib.saturating_sub(safety_margin_mib(safety_margin_gb)))
}

fn safety_margin_mib(safety_margin_gb: f64) -> u64 {
    skippy_config::capacity::safety_margin_mib(safety_margin_gb)
}

/// Bytes the local fit withholds on top of the driver reserve: the
/// `safety_margin_gb` from the global hardware defaults, or the built-in
/// default, rounded the way `derive_fit_target_mib` rounds it. The advertised
/// capacity breakdown reports this same value as the configured reserve, so
/// peers see the margin the fit actually applies.
pub fn effective_safety_margin_bytes(defaults: Option<&ModelConfigDefaults>) -> u64 {
    skippy_config::capacity::safety_margin_bytes(
        defaults
            .and_then(|defaults| defaults.hardware.as_ref())
            .and_then(|hardware| hardware.safety_margin_gb),
    )
}

pub(super) fn resolve_prefill_chunk_policy(value: &str) -> String {
    if value.eq_ignore_ascii_case("auto") {
        skippy_config::local_serving::PREFILL_CHUNK_POLICY.to_string()
    } else {
        value.to_string()
    }
}

pub(super) fn has_explicit_prefill_controls(config: &SkippyConfig) -> bool {
    config
        .prefill_chunking
        .as_deref()
        .is_some_and(|value| !value.eq_ignore_ascii_case("auto"))
        || config.prefill_chunk_size.unwrap_or(0) > 0
        || config.prefill_chunk_schedule.is_some()
}

pub(super) fn reject_unsupported_model_fit_controls(
    config: Option<&ModelFitConfig>,
    _base_path: &str,
) -> Result<()> {
    let Some(config) = config else {
        return Ok(());
    };
    if config.keep_tokens.unwrap_or(0) > 0 {
        bail!("skippy model_fit.keep_tokens is not supported by the pinned runtime");
    }
    reject_auto_only_bool(config.context_shift.as_ref(), "model_fit.context_shift")?;
    if config.checkpoint_interval.is_some() || config.checkpoint_count.is_some() {
        bail!("skippy checkpoint controls are not supported by the pinned runtime");
    }
    if config.lookup_cache_static.is_some() || config.lookup_cache_dynamic.is_some() {
        bail!("skippy lookup cache controls are not supported by the pinned runtime");
    }
    Ok(())
}

pub(super) fn reject_unsupported_hardware_controls(
    config: Option<&HardwareConfig>,
    base_path: &str,
) -> Result<()> {
    let Some(config) = config else {
        return Ok(());
    };
    if config.placement.is_some() {
        bail!("skippy {base_path}.placement is not supported by the pinned runtime");
    }
    if config.tensor_split.is_some() {
        bail!("skippy {base_path}.tensor_split is not supported by the pinned runtime");
    }
    Ok(())
}

fn reject_auto_only_bool(value: Option<&BoolOrAuto>, label: &str) -> Result<()> {
    match value {
        None => Ok(()),
        Some(BoolOrAuto::String(mode)) if mode.eq_ignore_ascii_case("auto") => Ok(()),
        Some(BoolOrAuto::Bool(false)) => Ok(()),
        Some(_) => bail!("skippy {label} is not supported by the pinned runtime"),
    }
}

pub(super) fn resolve_bool_or_auto(
    value: Option<&BoolOrAuto>,
    label: &str,
) -> Result<Option<bool>> {
    Ok(match value {
        None => None,
        Some(BoolOrAuto::Bool(value)) => Some(*value),
        Some(BoolOrAuto::String(value)) if value.eq_ignore_ascii_case("auto") => None,
        Some(BoolOrAuto::String(_)) => bail!("skippy {label} must be a boolean or \"auto\""),
    })
}

pub(super) fn parse_kv_offload_string(value: &str) -> Option<bool> {
    if value.eq_ignore_ascii_case("true") {
        Some(true)
    } else if value.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

pub(super) fn resolve_prefix_cache(
    model_fit: Option<&ModelFitConfig>,
    global_model_fit: Option<&ModelFitConfig>,
) -> Result<ResolvedStageKvCache> {
    let prompt_cache = model_fit
        .and_then(|fit| fit.prompt_cache.as_ref())
        .or_else(|| global_model_fit.and_then(|fit| fit.prompt_cache.as_ref()));
    let prefix_cache = model_fit
        .and_then(|fit| fit.prefix_cache.as_ref())
        .or_else(|| global_model_fit.and_then(|fit| fit.prefix_cache.as_ref()));
    if matches!(prompt_cache, Some(BoolOrAuto::Bool(false))) {
        if prefix_cache.is_some_and(|config| config.enabled != Some(false)) {
            bail!("skippy prefix_cache cannot be enabled when prompt_cache = false");
        }
        return Ok(ResolvedStageKvCache::Disabled);
    }
    let Some(prefix_cache) = prefix_cache else {
        return Ok(match prompt_cache {
            Some(BoolOrAuto::Bool(false)) => ResolvedStageKvCache::Disabled,
            _ => ResolvedStageKvCache::FamilyDefault,
        });
    };
    if prefix_cache.enabled == Some(false) {
        return Ok(ResolvedStageKvCache::Disabled);
    }
    Ok(ResolvedStageKvCache::Explicit(
        ResolvedStageKvCacheTemplate {
            mode: StageKvCacheMode::LookupRecord,
            max_entries: prefix_cache.max_entries.map(|value| value as usize),
            max_bytes: prefix_cache.max_bytes,
            min_tokens: prefix_cache.min_tokens.map(u64::from),
            shared_prefix_stride_tokens: prefix_cache.shared_stride_tokens.map(u64::from),
            shared_prefix_record_limit: prefix_cache
                .shared_record_limit
                .map(|value| value as usize),
            persistence: resolve_persistence(prefix_cache)?,
        },
    ))
}

/// The serving defaults for a policy the config states only in part: what a node with the disk
/// tier on does when it states none of it, so setting one setting changes only that one.
const DEFAULT_FLUSH_BUDGET_BYTES: u64 = 1 << 30;
const DEFAULT_FLUSH_TIMEOUT_MS: u64 = 5_000;

/// The persistence policy a prefix cache's settings describe, or `None` when none is set. A
/// setting left out takes Skippy's protocol default, so each setting changes only itself.
pub(super) fn resolve_persistence(
    cache: &PrefixCacheConfig,
) -> Result<Option<CachePersistencePolicy>> {
    use skippy_protocol::{L3RecordFormat, ShutdownFlushPolicy, TurnPersistenceTrigger};
    let stated = cache.turn_persistence.is_some()
        || cache.record_format.is_some()
        || cache.shutdown_flush.is_some()
        || cache.shutdown_flush_budget_bytes.is_some()
        || cache.shutdown_flush_timeout_ms.is_some()
        || cache.model_disk_budget_bytes.is_some()
        || cache.model_disk_low_water_percent.is_some();
    if !stated {
        return Ok(None);
    }
    let mut policy = CachePersistencePolicy {
        record_format: cache
            .record_format
            .map(|format| match format {
                PrefixCacheRecordFormat::FullSnapshot => L3RecordFormat::FullSnapshot,
                PrefixCacheRecordFormat::AppendOnlyDelta => L3RecordFormat::AppendOnlyDelta,
            })
            .unwrap_or_default(),
        turn_persistence: cache
            .turn_persistence
            .map(|trigger| match trigger {
                PrefixCacheTurnPersistence::Off => TurnPersistenceTrigger::Off,
                PrefixCacheTurnPersistence::IdleOnly => TurnPersistenceTrigger::IdleOnly,
                PrefixCacheTurnPersistence::TurnEnd => TurnPersistenceTrigger::TurnEnd,
            })
            .unwrap_or_default(),
        model_disk_budget: None,
        shutdown_flush: ShutdownFlushPolicy::Disabled,
    };
    // The flush is off unless asked for. Skippy's own CLI turns it on by default; an embedded
    // node has no such layer, so `Some(false)` and leaving it out both leave it off.
    let flush_asked = cache.shutdown_flush == Some(true)
        || cache.shutdown_flush_budget_bytes.is_some()
        || cache.shutdown_flush_timeout_ms.is_some();
    if flush_asked && cache.shutdown_flush != Some(false) {
        policy.shutdown_flush = ShutdownFlushPolicy::Bounded {
            budget_bytes: NonZeroU64::new(
                cache
                    .shutdown_flush_budget_bytes
                    .unwrap_or(DEFAULT_FLUSH_BUDGET_BYTES),
            )
            .context("prefix_cache.shutdown_flush_budget_bytes must be greater than zero")?,
            timeout_ms: NonZeroU64::new(
                cache
                    .shutdown_flush_timeout_ms
                    .unwrap_or(DEFAULT_FLUSH_TIMEOUT_MS),
            )
            .context("prefix_cache.shutdown_flush_timeout_ms must be greater than zero")?,
        };
    }
    if let Some(budget_bytes) = cache.model_disk_budget_bytes {
        let budget_bytes = NonZeroU64::new(budget_bytes)
            .context("prefix_cache.model_disk_budget_bytes must be greater than zero")?;
        let percent = u8::try_from(cache.model_disk_low_water_percent.unwrap_or(75))
            .ok()
            .and_then(LowWaterPercent::new)
            .context("prefix_cache.model_disk_low_water_percent must be 1 to 99")?;
        policy.model_disk_budget = Some(ModelDiskBudget {
            budget_bytes,
            low_water: percent,
        });
    } else if cache.model_disk_low_water_percent.is_some() {
        bail!(
            "prefix_cache.model_disk_low_water_percent requires prefix_cache.model_disk_budget_bytes"
        );
    }
    Ok(Some(policy))
}

pub(super) fn resolve_field_value<T: Copy>(
    per_model_explicit: Option<T>,
    per_model_macro: Option<T>,
    global_explicit: Option<T>,
    global_macro: Option<T>,
    builtin: T,
) -> T {
    per_model_explicit
        .or(per_model_macro)
        .or(global_explicit)
        .or(global_macro)
        .unwrap_or(builtin)
}

pub(super) fn resolve_field_string(
    per_model_explicit: Option<&str>,
    per_model_macro: Option<&str>,
    global_explicit: Option<&str>,
    global_macro: Option<&str>,
    builtin: &str,
) -> String {
    per_model_explicit
        .or(per_model_macro)
        .or(global_explicit)
        .or(global_macro)
        .unwrap_or(builtin)
        .to_string()
}

pub(super) fn parse_gpu_layers(
    model_value: Option<&IntegerOrString>,
    global_value: Option<&IntegerOrString>,
) -> Result<Option<i32>> {
    let Some(value) = model_value.or(global_value) else {
        return Ok(None);
    };

    let gpu_layers = match value {
        IntegerOrString::Integer(value) => i32::try_from(*value).map(Some).map_err(|_| {
            anyhow::anyhow!("hardware.gpu_layers must fit in a 32-bit signed integer")
        }),
        IntegerOrString::String(value) if value.eq_ignore_ascii_case("auto") => Ok(Some(-1)),
        IntegerOrString::String(value) => value
            .parse::<i32>()
            .map(Some)
            .map_err(|_| anyhow::anyhow!("hardware.gpu_layers must be an integer or \"auto\"")),
    }?;

    match gpu_layers {
        Some(value) if value < -1 => bail!("hardware.gpu_layers must be at least -1"),
        _ => Ok(gpu_layers),
    }
}

pub(super) fn bool_or_auto_value(value: &BoolOrAuto) -> String {
    match value {
        BoolOrAuto::Bool(value) => value.to_string(),
        BoolOrAuto::String(value) => value.clone(),
    }
}

pub(super) fn string_list_value(value: &StringOrStringList) -> Vec<String> {
    match value {
        StringOrStringList::String(value) => vec![value.clone()],
        StringOrStringList::List(values) => values.clone(),
    }
}

pub(super) fn pick_value<T: Copy>(
    model_value: Option<T>,
    global_value: Option<T>,
    builtin: T,
) -> T {
    model_value.or(global_value).unwrap_or(builtin)
}

pub(super) fn pick_owned<T>(model_value: Option<T>, global_value: Option<T>) -> Option<T> {
    model_value.or(global_value)
}

/// The value a string setting chooses, where `auto` chooses none.
pub(super) fn non_auto_string(value: Option<&str>) -> Option<&str> {
    value.filter(|item| !item.eq_ignore_ascii_case("auto"))
}

pub(super) fn pick_string<'a>(
    model_value: Option<&'a str>,
    global_value: Option<&'a str>,
    builtin: Option<&'a str>,
) -> &'a str {
    model_value.or(global_value).or(builtin).unwrap_or_default()
}

pub(super) fn pick_string_owned(
    model_value: Option<&str>,
    global_value: Option<&str>,
    builtin: Option<&str>,
) -> String {
    pick_string(model_value, global_value, builtin).to_string()
}
