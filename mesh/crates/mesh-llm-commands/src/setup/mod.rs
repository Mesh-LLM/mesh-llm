mod actions;
mod command;
mod environment;
mod github;
mod github_runner;
pub(crate) mod offered_plugins;
pub(crate) mod picker;
mod plan;
mod planner;
pub(crate) mod plugin_disclosure;
mod prompt;
mod service;
mod service_binary;
// Only the Windows service host reads it; its tests run everywhere.
#[cfg(any(windows, test))]
mod service_env;
pub(crate) mod service_files;
pub(crate) mod service_host;
#[cfg(windows)]
mod service_host_windows;
pub(crate) mod service_paths;
pub(crate) mod service_runner;
// Only the Windows service host runs it; its tests run everywhere.
#[cfg(any(windows, test))]
mod service_supervisor;
mod service_templates;
pub(crate) mod summary;

pub use actions::SetupActions;
pub use command::{SetupCommandArgs, run_setup, run_setup_command};
pub use environment::{SetupEnvironment, SetupOptions, SetupPlatform};
pub use plan::{
    SetupGitHubStarPlan, SetupGitHubStarSkipReason, SetupPlan, SetupPluginPlan, SetupRuntimePlan,
    SetupServicePlan, SetupStep,
};
pub use planner::{SetupPlanError, plan_setup};
pub use prompt::{SetupConfirmPrompt, SetupPromptDefault, SetupPromptKind, SetupPrompter};
pub use service_host::run_service_host;
pub use service_templates::NO_RESTART_EXIT_CODE;

#[cfg(test)]
mod cli_actions_tests;

#[cfg(test)]
mod command_tests;

#[cfg(test)]
mod github_tests;

#[cfg(test)]
mod orchestration_tests;

#[cfg(all(test, unix))]
mod service_binary_tests;

#[cfg(test)]
mod service_host_tests;

#[cfg(test)]
mod service_tests;

#[cfg(test)]
mod test_support;

#[cfg(test)]
mod tests;
