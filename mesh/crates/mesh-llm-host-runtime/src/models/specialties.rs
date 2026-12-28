//! Configured and curated domain specialties for served models.
//!
//! Routing to a domain expert requires positive provenance:
//! 1. An explicit `[[models]].specialties` list in `config.toml` (authoritative;
//!    `specialties = []` explicitly marks a model as a generalist and suppresses
//!    curated inference).
//! 2. Curated model-family rules matched against the model ref, repository,
//!    artifact filename, or GGUF `general.name` / `general.base_model.0.*`
//!    identity fields.
//!
//! License strings (such as `health-ai-developer-foundations` or `apache-2.0`)
//! are intentionally ignored: a license never establishes domain expertise.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{LazyLock, RwLock};

use mesh_llm_config::MeshConfig;
use mesh_llm_types::mesh::ModelSpecialty;

#[derive(Clone, Default)]
struct RuntimeSpecialtyBinding {
    config_model_id: Option<String>,
    resolved_path: std::path::PathBuf,
}

#[derive(Clone, Default)]
struct ActiveSpecialtiesState {
    per_model: BTreeMap<String, Vec<ModelSpecialty>>,
    runtime_per_model: BTreeMap<String, Vec<ModelSpecialty>>,
    per_repo: BTreeMap<String, Option<Vec<ModelSpecialty>>>,
    per_path: BTreeMap<String, Vec<ModelSpecialty>>,
    runtime_per_path: BTreeMap<String, Vec<ModelSpecialty>>,
    runtime_bindings: BTreeMap<String, RuntimeSpecialtyBinding>,
    #[cfg(test)]
    held_by_test: bool,
}

static SPECIALTIES_STATE: LazyLock<RwLock<ActiveSpecialtiesState>> =
    LazyLock::new(|| RwLock::new(ActiveSpecialtiesState::default()));

fn normalize_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn sanitize_specialties(items: &[ModelSpecialty]) -> Vec<ModelSpecialty> {
    items
        .iter()
        .filter_map(|item| {
            let domain = item.domain.trim().to_ascii_lowercase();
            if domain.is_empty() {
                return None;
            }
            let scope = item
                .scope
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase);
            let description = item
                .description
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            Some(ModelSpecialty {
                domain,
                scope,
                description,
            })
        })
        .collect()
}

fn extract_repo_identity(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains("://") && !trimmed.contains("huggingface.co/") {
        return None;
    }
    let stripped = trimmed
        .strip_prefix("https://huggingface.co/")
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
        .unwrap_or(trimmed);
    let before_selector = stripped.split(':').next().unwrap_or(stripped);
    let before_rev = before_selector.split('@').next().unwrap_or(before_selector);
    let mut parts = before_rev.split('/');
    let (Some(org), Some(name)) = (parts.next(), parts.next()) else {
        return None;
    };
    if org.is_empty() || name.is_empty() || org.contains('.') {
        return None;
    }
    Some(format!("{org}/{name}").to_ascii_lowercase())
}

fn build_state_from_config(
    config: &MeshConfig,
    runtime_bindings: BTreeMap<String, RuntimeSpecialtyBinding>,
) -> ActiveSpecialtiesState {
    let mut per_model = BTreeMap::new();
    let mut exact_names = Vec::new();
    let mut repo_candidates = Vec::new();
    let mut per_path = BTreeMap::new();

    let default_alias = config
        .defaults
        .as_ref()
        .and_then(|defaults| defaults.advanced.as_ref())
        .and_then(|adv| adv.server.as_ref())
        .and_then(|srv| srv.alias.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let native_count = config
        .models
        .iter()
        .filter(|entry| entry.provider.is_none())
        .count();
    let single_native_default_path = (native_count <= 1)
        .then(|| {
            config
                .defaults
                .as_ref()
                .and_then(|defaults| defaults.hardware.as_ref())
                .and_then(|hw| hw.model_path.as_deref())
        })
        .flatten();

    for entry in &config.models {
        let trimmed = entry.model.trim();
        let Some(raw_specialties) = entry.specialties.as_deref() else {
            // An unset row sharing a repo with an overridden row makes the
            // repo-level fallback ambiguous — keep curated inference for it.
            if let Some(repo) = extract_repo_identity(trimmed) {
                repo_candidates.push((repo, None));
            }
            continue;
        };
        let sanitized = sanitize_specialties(raw_specialties);
        if !trimmed.is_empty() {
            per_model.insert(normalize_key(trimmed), sanitized.clone());
            exact_names.push((trimmed.to_string(), sanitized.clone()));
            if let Some(repo) = extract_repo_identity(trimmed) {
                repo_candidates.push((repo, Some(sanitized.clone())));
            }
            if let Some(catalog_model) =
                crate::models::remote_catalog::find_loaded_model_exact(trimmed)
            {
                per_model
                    .entry(normalize_key(&catalog_model.name))
                    .or_insert_with(|| sanitized.clone());
                per_model
                    .entry(normalize_key(&catalog_model.exact_ref()))
                    .or_insert_with(|| sanitized.clone());
                if let Some(repo) = extract_repo_identity(&catalog_model.repo) {
                    repo_candidates.push((repo, Some(sanitized.clone())));
                }
            }
        }
        let explicit_alias = entry
            .advanced
            .as_ref()
            .and_then(|adv| adv.server.as_ref())
            .and_then(|srv| srv.alias.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let effective_alias = explicit_alias.or_else(|| {
            (entry.provider.is_none() && native_count <= 1)
                .then_some(default_alias)
                .flatten()
        });
        if let Some(alias) = effective_alias {
            per_model.insert(normalize_key(alias), sanitized.clone());
            exact_names.push((alias.to_string(), sanitized.clone()));
        }
        let effective_model_path = entry
            .hardware
            .as_ref()
            .and_then(|hw| hw.model_path.as_deref())
            .or_else(|| {
                entry
                    .provider
                    .is_none()
                    .then_some(single_native_default_path)
                    .flatten()
            });
        if let Some(model_path) = effective_model_path {
            let p = Path::new(model_path);
            if let Ok(canon) = p.canonicalize() {
                per_path.insert(canon.to_string_lossy().into_owned(), sanitized.clone());
            }
            per_path.insert(model_path.trim().to_string(), sanitized);
        } else if Path::new(trimmed).is_absolute() {
            let p = Path::new(trimmed);
            if let Ok(canon) = p.canonicalize() {
                per_path.insert(canon.to_string_lossy().into_owned(), sanitized.clone());
            }
            per_path.insert(trimmed.to_string(), sanitized);
        }
    }

    per_model.extend(exact_names);

    let mut per_repo: BTreeMap<String, Option<Vec<ModelSpecialty>>> = BTreeMap::new();
    for (repo, specs) in repo_candidates {
        per_repo
            .entry(repo)
            .and_modify(|existing| {
                if *existing != specs {
                    *existing = None;
                }
            })
            .or_insert(specs);
    }

    let mut state = ActiveSpecialtiesState {
        per_model,
        runtime_per_model: BTreeMap::new(),
        per_repo,
        per_path,
        runtime_per_path: BTreeMap::new(),
        runtime_bindings,
        #[cfg(test)]
        held_by_test: false,
    };
    state.rebind_runtime_entries();
    state
}

impl ActiveSpecialtiesState {
    fn lookup_binding_specialties(
        &self,
        config_model_id: Option<&str>,
        resolved_path: &Path,
    ) -> Option<Vec<ModelSpecialty>> {
        config_model_id
            .and_then(|id| {
                self.per_model
                    .get(id.trim())
                    .or_else(|| self.per_model.get(&normalize_key(id)))
                    .cloned()
                    .or_else(|| {
                        extract_repo_identity(id)
                            .and_then(|repo| self.per_repo.get(&repo).cloned().flatten())
                    })
            })
            .or_else(|| {
                self.per_path
                    .get(&resolved_path.to_string_lossy().into_owned())
                    .cloned()
            })
            .or_else(|| {
                resolved_path.canonicalize().ok().and_then(|canon| {
                    self.per_path
                        .get(&canon.to_string_lossy().into_owned())
                        .cloned()
                })
            })
    }

    fn apply_runtime_binding(
        &mut self,
        runtime_model_name: &str,
        binding: &RuntimeSpecialtyBinding,
    ) {
        if let Some(specs) = self
            .lookup_binding_specialties(binding.config_model_id.as_deref(), &binding.resolved_path)
        {
            self.runtime_per_model
                .insert(runtime_model_name.trim().to_string(), specs.clone());
            self.runtime_per_model
                .insert(normalize_key(runtime_model_name), specs.clone());
            if let Ok(canon) = binding.resolved_path.canonicalize() {
                self.runtime_per_path
                    .insert(canon.to_string_lossy().into_owned(), specs);
            }
        }
    }

    fn rebind_runtime_entries(&mut self) {
        let bindings = self.runtime_bindings.clone();
        for (runtime_model_name, binding) in &bindings {
            self.apply_runtime_binding(runtime_model_name, binding);
        }
    }
}

/// Apply configured `[[models]].specialties` from `config`, preserving active
/// runtime-to-config bindings across live configuration reloads.
pub(crate) fn configure_model_specialties(config: &MeshConfig) {
    let mut state = SPECIALTIES_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    #[cfg(test)]
    if state.held_by_test {
        return;
    }
    let runtime_bindings = std::mem::take(&mut state.runtime_bindings);
    *state = build_state_from_config(config, runtime_bindings);
}

/// Record resolved runtime path -> configured specialties when a configured row
/// resolves to a content-addressed `local-gguf/sha256-...` ref, layer-package
/// manifest ID, or cached blob.
pub(crate) fn remember_configured_specialties_for_runtime(
    config_model_id: Option<&str>,
    runtime_model_name: &str,
    resolved_path: &Path,
) {
    let mut state = SPECIALTIES_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let binding = RuntimeSpecialtyBinding {
        config_model_id: config_model_id.map(|id| id.trim().to_string()),
        resolved_path: resolved_path.to_path_buf(),
    };
    state.apply_runtime_binding(runtime_model_name, &binding);
    state
        .runtime_bindings
        .insert(runtime_model_name.trim().to_string(), binding);
}

/// Look up an explicit `[[models]].specialties` override (`Some(vec![])` when the
/// operator explicitly cleared specialties; `None` when unconfigured).
pub(crate) fn configured_specialties_for(
    model_name: &str,
    path: Option<&Path>,
) -> Option<Vec<ModelSpecialty>> {
    let state = SPECIALTIES_STATE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if state.per_model.is_empty()
        && state.runtime_per_model.is_empty()
        && state.per_repo.is_empty()
        && state.per_path.is_empty()
        && state.runtime_per_path.is_empty()
    {
        return None;
    }
    if let Some(specs) = state
        .runtime_per_model
        .get(model_name.trim())
        .or_else(|| state.runtime_per_model.get(&normalize_key(model_name)))
        .or_else(|| state.per_model.get(model_name.trim()))
        .or_else(|| state.per_model.get(&normalize_key(model_name)))
    {
        return Some(specs.clone());
    }
    if let Some(repo) = extract_repo_identity(model_name)
        && let Some(Some(specs)) = state.per_repo.get(&repo)
    {
        return Some(specs.clone());
    }
    if let Some(path) = path {
        let raw = path.to_string_lossy().into_owned();
        if let Some(specs) = state
            .runtime_per_path
            .get(&raw)
            .or_else(|| state.per_path.get(&raw))
        {
            return Some(specs.clone());
        }
        if let Ok(canon) = path.canonicalize() {
            let canon_str = canon.to_string_lossy().into_owned();
            if let Some(specs) = state
                .runtime_per_path
                .get(&canon_str)
                .or_else(|| state.per_path.get(&canon_str))
            {
                return Some(specs.clone());
            }
        }
    }
    None
}

/// Resolve domain specialties for `(model_name, path)` using explicit config
/// precedence followed by curated model/GGUF identity detection.
pub(crate) fn resolve_model_specialties(
    model_name: &str,
    path: Option<&Path>,
) -> Vec<ModelSpecialty> {
    if let Some(configured) = configured_specialties_for(model_name, path) {
        return configured;
    }

    let mut signals = Vec::with_capacity(6);
    if !model_name.starts_with("local-gguf/sha256-") {
        signals.push(model_name.to_string());
    }
    if let Some(path) = path {
        if let Some(file_name) = path.file_name().and_then(|n| n.to_str()) {
            signals.push(file_name.to_string());
        }
        if let Some(hf_id) = crate::models::huggingface_identity_for_path(path) {
            signals.push(hf_id.repo_id);
            signals.push(hf_id.file);
        }
        if path.is_file()
            && let Some(hints) = crate::models::gguf::scan_gguf_identity_hints(path)
        {
            if let Some(v) = hints.general_name {
                signals.push(v);
            }
            if let Some(v) = hints.general_basename {
                signals.push(v);
            }
            if let Some(v) = hints.base_model_name {
                signals.push(v);
            }
            if let Some(v) = hints.base_model_repo_url {
                signals.push(v);
            }
        }
    }

    infer_curated_specialties_from_signals(&signals)
}

/// Curated specialist family rules.
///
/// Only well-known specialist families match here; generic models and
/// license-only strings never match.
pub(crate) fn infer_curated_specialties_from_signals(signals: &[String]) -> Vec<ModelSpecialty> {
    let mut specialties = Vec::new();
    let mut push_unique = |spec: ModelSpecialty| {
        if !specialties.iter().any(|existing: &ModelSpecialty| {
            existing.domain == spec.domain && existing.scope == spec.scope
        }) {
            specialties.push(spec);
        }
    };

    for raw in signals {
        let lower = raw.to_ascii_lowercase();
        if contains_token(&lower, "medgemma") {
            push_unique(ModelSpecialty {
                domain: "medical".into(),
                scope: Some("clinical".into()),
                description: Some(
                    "Clinical notes, medical dosing/fluid calculations, diagnostics, pharmacology, and biomedical QA".into(),
                ),
            });
        } else if contains_token(&lower, "biomistral")
            || contains_token(&lower, "openbiollm")
            || contains_token(&lower, "meditron")
            || contains_token(&lower, "clinicalcamel")
            || contains_token(&lower, "ii-medical")
        {
            push_unique(ModelSpecialty {
                domain: "medical".into(),
                scope: Some("clinical".into()),
                description: Some("Biomedical and clinical question answering".into()),
            });
        }

        if contains_token(&lower, "lawma")
            || contains_token(&lower, "saullm-54b")
            || contains_token(&lower, "saullm-141b")
        {
            push_unique(ModelSpecialty {
                domain: "legal".into(),
                scope: Some("us".into()),
                description: Some("US legal classification and case-law question answering".into()),
            });
        } else if contains_token(&lower, "saul-instruct")
            || contains_token(&lower, "saul-7b")
            || contains_token(&lower, "saullm")
            || lower.contains("equall/saul")
        {
            push_unique(ModelSpecialty {
                domain: "legal".into(),
                scope: Some("au".into()),
                description: Some(
                    "7B model for closed-book case-law recall, court holdings, citations, and legal terminology (MultiLegalPile + Open Australian Legal Corpus). Do not use for multi-step statutory application or consumer-guarantee hypotheticals.".into(),
                ),
            });
        } else if contains_token(&lower, "legalkit")
            || (contains_token(&lower, "calme") && contains_token(&lower, "legal"))
        {
            push_unique(ModelSpecialty {
                domain: "legal".into(),
                scope: Some("fr".into()),
                description: Some("French civil code and French legal question answering".into()),
            });
        }
    }

    specialties
}

fn contains_token(haystack_lower: &str, needle_lower: &str) -> bool {
    let needle = needle_lower.to_ascii_lowercase();
    let mut search_from = 0;
    while let Some(offset) = haystack_lower[search_from..].find(&needle) {
        let start = search_from + offset;
        let end = start + needle.len();
        let left_ok = start == 0 || !haystack_lower.as_bytes()[start - 1].is_ascii_alphanumeric();
        let right_ok = end == haystack_lower.len()
            || !haystack_lower.as_bytes()[end].is_ascii_alphanumeric()
            || haystack_lower.as_bytes()[end].is_ascii_digit();
        if left_ok && right_ok {
            return true;
        }
        search_from = start + 1;
    }
    false
}

#[cfg(test)]
pub(crate) struct TestSpecialtiesGuard {
    previous: ActiveSpecialtiesState,
}

#[cfg(test)]
impl Drop for TestSpecialtiesGuard {
    fn drop(&mut self) {
        let mut state = SPECIALTIES_STATE
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *state = std::mem::take(&mut self.previous);
    }
}

#[cfg(test)]
pub(crate) fn set_specialties_config_for_test(config: &MeshConfig) -> TestSpecialtiesGuard {
    let mut next = build_state_from_config(config, BTreeMap::new());
    next.held_by_test = true;
    let mut state = SPECIALTIES_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous = std::mem::replace(&mut *state, next);
    TestSpecialtiesGuard { previous }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    fn curated_detection_identifies_medgemma_and_saul_and_ignores_generic_models() {
        let med = infer_curated_specialties_from_signals(&[
            "gg-hf-mg/medgemma-2-26B-A4B-it-GGUF:Q4_K_XL".into(),
        ]);
        assert_eq!(med.len(), 1);
        assert_eq!(med[0].domain, "medical");
        assert_eq!(med[0].scope.as_deref(), Some("clinical"));

        let saul = infer_curated_specialties_from_signals(&["Saul-Instruct-v1.Q4_K_M.gguf".into()]);
        assert_eq!(saul.len(), 1);
        assert_eq!(saul[0].domain, "legal");
        assert_eq!(saul[0].scope.as_deref(), Some("au"));

        let saul_54b =
            infer_curated_specialties_from_signals(&["Equall/SaulLM-54B-Instruct-GGUF".into()]);
        assert_eq!(saul_54b.len(), 1);
        assert_eq!(saul_54b[0].domain, "legal");
        assert_eq!(
            saul_54b[0].scope.as_deref(),
            Some("us"),
            "SaulLM-54B must match the specific 54B US rule rather than the broad 7B Saul rule"
        );

        let generic = infer_curated_specialties_from_signals(&[
            "unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL".into(),
            "Qwen/Qwen3-32B-GGUF".into(),
            "health-ai-developer-foundations".into(),
        ]);
        assert!(
            generic.is_empty(),
            "generic models and license strings alone must never establish expertise: {generic:?}"
        );
    }

    #[test]
    fn gguf_header_provenance_identifies_content_addressed_medgemma_but_ignores_license_only() {
        let dir = tempfile::tempdir().unwrap();
        let med_path = dir.path().join("blob-sha256-1");
        write_gguf_kv(
            &med_path,
            &[
                ("general.architecture", "gemma4"),
                ("general.name", "Medgemma-2-26B-A4B-It"),
                ("general.license.name", "health-ai-developer-foundations"),
            ],
        );
        let med = resolve_model_specialties("local-gguf/sha256-abcdef0123456789", Some(&med_path));
        assert_eq!(med.len(), 1);
        assert_eq!(med[0].domain, "medical");

        let license_only_path = dir.path().join("blob-sha256-2");
        write_gguf_kv(
            &license_only_path,
            &[
                ("general.architecture", "gemma4"),
                ("general.name", "Generic-Gemma-Variant"),
                ("general.license.name", "health-ai-developer-foundations"),
            ],
        );
        let license_only = resolve_model_specialties(
            "local-gguf/sha256-1111111111111111",
            Some(&license_only_path),
        );
        assert!(
            license_only.is_empty(),
            "license string alone must not classify a model as medical"
        );
    }

    #[test]
    #[serial]
    fn configured_specialties_override_or_clear_curated_inference() {
        let cfg: MeshConfig = toml::from_str(
            r#"
[[models]]
model = "acme/aus-tax-7b:Q4_K_M"
specialties = [{ domain = "legal", scope = "au-tax", description = "Australian income tax legislation" }]

[[models]]
model = "Equall/Saul-Instruct-v1-GGUF:Q4_K_M"
specialties = []
"#,
        )
        .unwrap();
        let _guard = set_specialties_config_for_test(&cfg);

        let custom = resolve_model_specialties("acme/aus-tax-7b:Q4_K_M", None);
        assert_eq!(custom.len(), 1);
        assert_eq!(custom[0].domain, "legal");
        assert_eq!(custom[0].scope.as_deref(), Some("au-tax"));

        let cleared = resolve_model_specialties("Equall/Saul-Instruct-v1-GGUF:Q4_K_M", None);
        assert!(
            cleared.is_empty(),
            "explicit empty specialties = [] must mark the model as generalist"
        );
    }

    #[test]
    #[serial]
    fn inherited_defaults_and_runtime_rebinds_survive_config_reload() {
        let dir = tempfile::tempdir().unwrap();
        let model_file = dir.path().join("medgemma-2-26b.gguf");
        write_gguf_kv(
            &model_file,
            &[
                ("general.architecture", "gemma4"),
                ("general.name", "Medgemma-2-26B-A4B-It"),
            ],
        );

        let initial_cfg: MeshConfig = toml::from_str(&format!(
            r#"
[defaults.hardware]
model_path = '{}'

[defaults.advanced.server]
alias = "my-local-generalist"

[[models]]
model = "google/medgemma-2-26b-a4b-it"
specialties = []
"#,
            model_file.display()
        ))
        .unwrap();

        let _guard = set_specialties_config_for_test(&MeshConfig::default());
        {
            let mut state = SPECIALTIES_STATE.write().unwrap();
            state.held_by_test = false;
        }
        configure_model_specialties(&initial_cfg);

        // Inherited alias and inherited model_path both honor `specialties = []`.
        assert!(resolve_model_specialties("my-local-generalist", None).is_empty());
        assert!(
            resolve_model_specialties("local-gguf/sha256-deadbeef", Some(&model_file)).is_empty()
        );

        // Bind a manifest/runtime model ID and verify a live reload updates its specialties.
        remember_configured_specialties_for_runtime(
            Some("google/medgemma-2-26b-a4b-it"),
            "manifest/clinical-v1",
            &model_file,
        );
        assert!(resolve_model_specialties("manifest/clinical-v1", None).is_empty());

        let reloaded_cfg: MeshConfig = toml::from_str(&format!(
            r#"
[defaults.hardware]
model_path = '{}'

[[models]]
model = "google/medgemma-2-26b-a4b-it"
specialties = [{{ domain = "medical", scope = "ed-triage", description = "ED triage" }}]
"#,
            model_file.display()
        ))
        .unwrap();
        configure_model_specialties(&reloaded_cfg);

        let rebound = resolve_model_specialties("manifest/clinical-v1", None);
        assert_eq!(rebound.len(), 1);
        assert_eq!(rebound[0].domain, "medical");
        assert_eq!(rebound[0].scope.as_deref(), Some("ed-triage"));
    }

    fn write_gguf_kv(path: &Path, kvs: &[(&str, &str)]) {
        let mut bytes = Vec::from(*b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            bytes.extend_from_slice(&(k.len() as u64).to_le_bytes());
            bytes.extend_from_slice(k.as_bytes());
            bytes.extend_from_slice(&8u32.to_le_bytes());
            bytes.extend_from_slice(&(v.len() as u64).to_le_bytes());
            bytes.extend_from_slice(v.as_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }
}
