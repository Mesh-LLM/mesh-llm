//! Compile-gated synthetic inference runtime for fast agent and integration
//! verification without native Skippy libraries or model weights.
//!
//! Enabled only with `--features synthetic-runtime` (never in default or
//! release builds). When disabled, this module compiles to zero-cost stubs.

#[cfg(feature = "synthetic-runtime")]
mod backend;
#[cfg(feature = "synthetic-runtime")]
pub(crate) mod faults;
#[cfg(feature = "synthetic-runtime")]
mod serving;
#[cfg(feature = "synthetic-runtime")]
pub(crate) mod spec;
#[cfg(not(feature = "synthetic-runtime"))]
mod unavailable;

#[cfg(feature = "synthetic-runtime")]
pub(super) use serving::{SyntheticModelGuard, start};
#[cfg(feature = "synthetic-runtime")]
pub(crate) use serving::{
    display_name, is_active, is_synthetic_path, model_bytes, options_or_config_use_synthetic,
    resolve_synthetic_spec, skips_native_runtime_init, validate_configured_safety_constraints,
    validate_safety_constraints,
};
#[cfg(not(feature = "synthetic-runtime"))]
pub(super) use unavailable::start;
#[cfg(not(feature = "synthetic-runtime"))]
pub(crate) use unavailable::{
    display_name, is_active, is_synthetic_path, model_bytes, options_or_config_use_synthetic,
    resolve_synthetic_spec, skips_native_runtime_init, validate_configured_safety_constraints,
    validate_safety_constraints,
};
