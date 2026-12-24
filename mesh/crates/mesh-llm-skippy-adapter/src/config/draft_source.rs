//! Which draft model the configuration names, and whether it is on disk.

use std::path::{Path, PathBuf};

use mesh_llm_config::{BoolOrAuto, MeshConfig, SpeculativeConfig};
use skippy_api::speculative::{discover_mtp_companion, discover_sibling_draft_model};
use skippy_model_artifact::gguf::is_mtp_companion;
use skippy_model_hf::store::local::find_draft_model_path;

use super::resolution::model_entry_for_selector;
use super::support::{pick_owned, pick_string};
use super::types::ResolvedSpeculativeConfig;

/// The configured draft when no file on disk matches it. Resolving a config
/// reads the Hugging Face cache but never fills it, so a host downloads this
/// draft first. `None` when the config refuses a draft (`mode` or
/// `strategy = "disabled"`) or fetching for this model
/// (`source_policy = "local-required"`).
pub fn missing_draft_source(
    mesh_config: &MeshConfig,
    config_model_id: Option<&str>,
) -> Option<String> {
    let model =
        config_model_id.and_then(|selector| model_entry_for_selector(mesh_config, selector));
    let defaults = mesh_config.defaults.as_ref();
    let source_policy = pick_string(
        model
            .and_then(|entry| entry.skippy.as_ref())
            .and_then(|config| config.source_policy.as_deref()),
        defaults
            .and_then(|defaults| defaults.skippy.as_ref())
            .and_then(|config| config.source_policy.as_deref()),
        None,
    );
    let model_config = model.and_then(|entry| entry.speculative.as_ref());
    let global_config = defaults.and_then(|defaults| defaults.speculative.as_ref());
    let strategy = pick_string(
        model_config.and_then(|config| config.strategy.as_deref()),
        global_config.and_then(|config| config.strategy.as_deref()),
        None,
    );
    if draft_mode_disabled(model_config, global_config)
        || strategy == "disabled"
        || source_policy == "local-required"
    {
        return None;
    }
    let draft = configured_draft_source(model_config, global_config)?;
    let on_disk = Path::new(&resolve_draft_model_path(draft.clone())).is_file();
    (!on_disk).then_some(draft)
}

fn draft_mode_disabled(
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
) -> bool {
    let mode = pick_string(
        model_config.and_then(|config| config.mode.as_deref()),
        global_config.and_then(|config| config.mode.as_deref()),
        None,
    );
    mode == "disabled"
}

/// The configured draft, or one that `draft_selection_policy` finds beside the
/// model. An MTP companion found there drafts only for `strategy = "mtp"`:
/// memory planning does not count it, and a load fails if it cannot attach.
pub(super) fn choose_draft_model_path(
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
    model_path: &Path,
    strategy: &str,
    split: bool,
) -> Option<PathBuf> {
    if let Some(configured) = configured_draft_source(model_config, global_config) {
        return Some(PathBuf::from(resolve_draft_model_path(configured)));
    }
    let policy = pick_string(
        model_config.and_then(|config| config.draft_selection_policy.as_deref()),
        global_config.and_then(|config| config.draft_selection_policy.as_deref()),
        Some("auto"),
    );
    let spec_default = pick_owned(
        model_config.and_then(|config| config.spec_default.as_ref()),
        global_config.and_then(|config| config.spec_default.as_ref()),
    );
    if policy != "auto"
        || matches!(spec_default, Some(BoolOrAuto::Bool(false)))
        || draft_mode_disabled(model_config, global_config)
    {
        return None;
    }
    (strategy == "mtp" && !split)
        .then(|| discover_mtp_companion(model_path))
        .flatten()
        .or_else(|| discover_sibling_draft_model(model_path))
}

/// Takes away the MTP companion configured for a split. Only the final stage of
/// a split drafts, with MTP blocks of its own; a companion would attach to the
/// first stage and never be used.
pub(super) fn take_split_companion(draft: &mut Option<PathBuf>, strategy: &str) -> Option<PathBuf> {
    draft.take_if(|path| {
        if path.is_file() {
            is_mtp_companion(path)
        } else {
            // Not cached, so only the strategy says what it is. Under any other
            // one, a missing draft goes by `pairing_fault`, as it does unsplit.
            strategy == "mtp"
        }
    })
}

impl ResolvedSpeculativeConfig {
    /// Serves without speculation when the MTP companion cannot attach.
    pub fn drop_mtp_companion(&mut self) {
        self.native_mtp_enabled = false;
        self.draft_model_path = None;
        self.decode.native_mtp.enabled = false;
        self.decode.ngram = None;
        self.decode.extension = None;
        self.decode.effective_strategy = "disabled".to_string();
    }
}

/// The configured draft, model settings over global ones.
fn configured_draft_source(
    model_config: Option<&SpeculativeConfig>,
    global_config: Option<&SpeculativeConfig>,
) -> Option<String> {
    [model_config, global_config]
        .into_iter()
        .flatten()
        .find_map(|config| {
            config.draft_model.clone().or_else(|| {
                config
                    .draft_hf_repo
                    .as_ref()
                    .zip(config.draft_hf_file.as_ref())
                    .map(|(repo, file)| format!("{repo}:{file}"))
            })
        })
}

fn resolve_draft_model_path(raw: String) -> String {
    if Path::new(&raw).is_file() || !raw.contains(':') {
        return raw;
    }
    let candidate = find_draft_model_path(&raw);
    if candidate.exists() {
        return candidate.to_string_lossy().into_owned();
    }
    raw
}
