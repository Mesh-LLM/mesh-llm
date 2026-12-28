use super::super::configured_row;
use crate::plugin;
use anyhow::Result;

pub(in crate::runtime::model_lifecycle) fn resolve_runtime_model_config<'a>(
    config: &'a plugin::MeshConfig,
    config_model_id: Option<&str>,
    spec: &str,
    requested_profile: &str,
) -> Result<(Option<&'a plugin::ModelConfigEntry>, String)> {
    let selector = config_model_id.unwrap_or(spec);
    let matching = configured_row::rows_for_model(config, selector)?;
    if matching.is_empty() {
        anyhow::ensure!(
            config_model_id.is_none(),
            "configured model {selector} is no longer present"
        );
        return Ok((None, requested_profile.to_string()));
    }
    anyhow::ensure!(
        !requested_profile.is_empty() || matching.len() == 1,
        "configured model {selector} has multiple runtime profiles; an explicit profile is required"
    );
    if let Some(model) = matching.iter().find(|model| {
        model
            .with_profile_defaults(config.defaults.as_ref())
            .derived_profile()
            == requested_profile
    }) {
        return Ok((Some(*model), requested_profile.to_string()));
    }
    if requested_profile.is_empty() && matching.len() == 1 {
        let model = matching[0];
        let profile = model
            .with_profile_defaults(config.defaults.as_ref())
            .derived_profile();
        return Ok((Some(model), profile));
    }
    anyhow::bail!(
        "configured model {selector} does not define runtime profile {requested_profile:?}"
    )
}

pub(crate) fn normalize_runtime_model_request(
    spec: String,
    profile: String,
) -> Result<(String, String)> {
    anyhow::ensure!(
        spec == spec.trim(),
        "runtime model reference must not contain leading or trailing whitespace"
    );
    anyhow::ensure!(
        profile == profile.trim(),
        "runtime profile must not contain leading or trailing whitespace"
    );
    anyhow::ensure!(!spec.is_empty(), "runtime model reference is empty");
    let Some((model_ref, embedded_profile)) = spec.split_once('#') else {
        return Ok((spec, profile));
    };
    anyhow::ensure!(!model_ref.is_empty(), "runtime model reference is empty");
    anyhow::ensure!(
        model_ref == model_ref.trim(),
        "runtime model reference must not contain whitespace before its profile delimiter"
    );
    anyhow::ensure!(
        embedded_profile == embedded_profile.trim(),
        "runtime profile must not contain whitespace after its delimiter"
    );
    anyhow::ensure!(
        !embedded_profile.contains('#'),
        "runtime model request may contain at most one profile delimiter"
    );
    anyhow::ensure!(
        profile.is_empty() || embedded_profile.is_empty() || profile == embedded_profile,
        "runtime model request contains conflicting profiles"
    );
    let resolved_profile = if profile.is_empty() {
        embedded_profile.to_string()
    } else {
        profile
    };
    Ok((model_ref.to_string(), resolved_profile))
}

/// Canonicalize the reconciliation identity before desired/pending state is
/// keyed. Config-driven reconciliation carries the logical config selector
/// separately from the concrete load path, so profile policy must be resolved
/// through that selector rather than through the path.
pub(crate) fn normalize_runtime_model_request_for_config(
    config: &plugin::MeshConfig,
    config_model_id: Option<String>,
    spec: String,
    profile: String,
) -> Result<(String, Option<String>, String)> {
    let (spec, profile) = normalize_runtime_model_request(spec, profile)?;
    let (row, profile) =
        resolve_runtime_model_config(config, config_model_id.as_deref(), &spec, &profile)?;
    // The start of a load finds the row again by its exact name.
    let config_model_id = config_model_id.and(row).map(|row| row.model.clone());
    Ok((spec, config_model_id, profile))
}

#[cfg(test)]
mod tests;
