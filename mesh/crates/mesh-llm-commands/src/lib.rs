#![forbid(unsafe_code)]

pub mod agent_cli;
pub mod analytics;
pub mod auth;
pub mod benchmark;
pub mod config;
pub mod doctor;
pub mod gpus;
pub mod kv_cache;
#[cfg(test)]
mod local_node_fixture;
pub mod model_output;
pub mod model_package;
pub mod operational_logging;
pub mod owner_control;
pub mod plugin;
mod plugin_delete;
pub mod plugin_operations;
pub mod plugin_sets;
pub mod plugin_status;
#[cfg(test)]
mod plugin_upgrade_test_support;
pub mod private_nodes;
pub mod runtime_native;
pub mod setup;
pub mod skills;
mod terminal;
pub mod uninstall;
pub mod update;
pub mod usage_reporting;
