//! Diagnostics for startup model refs that name a layer package which cannot
//! be resolved.
//!
//! Resolution itself is owned by [`super::resolve_split_layer_package`]. This
//! module owns only what the operator gets to see when that resolution comes up
//! empty, so a node that can never announce split model interest does not read
//! as a healthy idle peer that is merely uninterested.

use mesh_llm_runtime_event_contracts::{DiagnosticEventKind, ReasonCode, UnknownReasonCode};

use crate::runtime::tracing_writer::submit_warning;

/// Reason code carried by the active warning for an unresolved model ref.
const UNRESOLVED_MODEL_REF_REASON: &str = "model_ref_unresolvable";

/// Report a model ref that names a split layer package which cannot be
/// resolved, as a `warn` line plus an active runtime warning.
///
/// `reason` explains how far resolution got, so an operator can tell a missing
/// catalog entry apart from an unreachable repository. Refs that were never
/// candidates for a layer package stay silent: they resolve to `None` on every
/// healthy node.
pub(super) fn report_unresolved_layer_package(model_query: &str, reason: &str) {
    if !names_layer_package_repo(model_query) {
        return;
    }

    let message = format!(
        "Unresolved model ref {model_query}: {reason}. Split serving will not announce \
         interest for it, so a coordinator excludes this node as missing_model_interest. \
         Publish a model-package.json for this ref or start a model that has a layer package."
    );
    tracing::warn!("{message}");

    submit_warning(
        DiagnosticEventKind::WarningRaised,
        ReasonCode::Unknown(
            UnknownReasonCode::new(UNRESOLVED_MODEL_REF_REASON)
                .expect("the reason code is within the contract bound"),
        ),
        &message,
        Some(&message),
    );
}

/// Whether the ref names a Hugging Face repository that is meant to hold a
/// split layer package.
///
/// The `-layers` suffix is the package-repo convention, so an ordinary
/// monolithic Hugging Face ref does not turn every healthy startup into a
/// warning.
fn names_layer_package_repo(model_query: &str) -> bool {
    crate::models::remote_catalog::huggingface_repo_ref(model_query)
        .is_some_and(|repo| repo.ends_with("-layers"))
}
