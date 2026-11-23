mod archive;
pub mod asset;
pub mod catalog;
mod catalog_pin;
mod command_manifest;
pub mod github;
pub mod install;
mod package_identity;
mod placement;
pub mod plugin_toml;
pub mod sets;
pub mod skills;
pub mod source_ref;
pub mod store;
pub mod target;

pub use asset::{AssetMatchKind, PluginAsset, infer_plugin_asset, select_plugin_asset};
pub use catalog::{CatalogEntry, CatalogSet, PinnedRelease, PluginCatalog};
pub use command_manifest::load_package_manifest_from_command;
pub use github::{GitHubRelease, GitHubReleaseAsset, GitHubReleaseClient};
pub use install::{
    InstallOutcome, PluginInstallOptions, PluginProgressEvent, PluginProgressReporter,
    install_catalog_entry, install_plugin, update_plugin,
};
pub use mesh_llm_skills::{
    SkillAgent, SkillInstallAction, SkillInstallReport, SkillInstallStatus, SkillPackage,
    SkillTarget,
};
pub use skills::{PluginSkillInstallOptions, discover_plugin_skills, install_available_skills};
pub use source_ref::{GitHubPluginSource, PluginInstallRef, PluginVersion, parse_install_ref};
pub use store::{
    InstalledPluginApplyMode, InstalledPluginConditionOperator, InstalledPluginConditionValue,
    InstalledPluginConditionalDisable, InstalledPluginConfigSchema, InstalledPluginConflictRule,
    InstalledPluginConstraint, InstalledPluginControlAvailability,
    InstalledPluginControlAvailabilitySource, InstalledPluginControlBehavior,
    InstalledPluginControlCondition, InstalledPluginDisabledWritePolicy,
    InstalledPluginManifestMetadata, InstalledPluginMetadata, InstalledPluginNumericControl,
    InstalledPluginObjectProperty, InstalledPluginOptionsSource,
    InstalledPluginPresentationMetadata, InstalledPluginRestartScope, InstalledPluginSettingSchema,
    InstalledPluginTextFormat, InstalledPluginValueKind, InstalledPluginValueSchema,
    InstalledPluginVisibility, PluginStore, SUPPORTED_PLUGIN_SCHEMA_VERSION, default_store_root,
};
pub use target::{ArchiveExt, PluginTarget, UnsupportedTarget};
