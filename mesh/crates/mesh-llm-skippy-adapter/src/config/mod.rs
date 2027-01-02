mod dflash;
mod dflash_block;
mod dflash_catalog;
mod dflash_index;
mod draft_source;
mod request_defaults;
mod resolution;
mod speculative;
mod support;
mod translation;
mod types;

#[cfg(test)]
mod test_support;

#[cfg(test)]
mod native_mtp_tests;

#[cfg(test)]
mod defaults_parity_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod speculative_tests;

#[cfg(test)]
mod dflash_drafts_tests;

#[cfg(test)]
mod recurrent_rollback_tests;

#[cfg(test)]
mod exact_head_tests;

#[cfg(test)]
mod hardware_tests;

#[cfg(test)]
mod hardware_translation_tests;

#[cfg(any(test, feature = "test-support"))]
pub use dflash::with_default_dflash_drafts;
pub use dflash_catalog::{
    DFlashBackends, DFlashDraft, DFlashPairing, DFlashPairingIndex, DFlashPairingSource,
    DFlashTarget, DefaultDFlash, check_split_dflash_draft, dflash_draft_cache_path,
    dflash_pairing_index_installed, install_dflash_pairing_index,
};
pub use dflash_index::{
    DFLASH_PAIRING_INDEX_REPO, DFLASH_PAIRING_INDEX_SHA256, DFlashPairingIndexPin,
};
pub use draft_source::missing_draft_source;
#[cfg(test)]
pub(crate) use resolution::resolve_skippy_config;
pub use resolution::{
    resolve_embedded_request_defaults, resolve_skippy_config_for_selector,
    resolve_split_skippy_config,
};
pub use support::effective_safety_margin_bytes;
pub use types::{ResolvedEmbeddedOpenAiArgs, ResolvedSkippyConfig, SkippyConfigResolveRequest};
