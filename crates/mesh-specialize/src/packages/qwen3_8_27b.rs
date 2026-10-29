//! Fixed Qwen3.8-27B text decoder and bounded independent correctness trials.
mod entry;
pub mod inventory;
pub mod prefill_boundary_check;
pub mod projections;
pub use entry::trial;
pub mod attention;
pub mod decoder;
pub mod fp8_mlp;
pub mod model_benchmark;
pub mod model_profile;
pub mod model_reference;
pub mod model_score;
mod model_weights;
pub mod native_mtp_forward_trial;
pub mod residency;
pub mod resident_attention;
pub mod resident_gdn;
pub mod schedule;
pub mod stream_speculation;
pub mod stream_verify_check;
pub mod target_batch_trial;

pub mod mtp;

pub mod native_mtp_views;
pub mod native_source;
pub(crate) mod native_views;
