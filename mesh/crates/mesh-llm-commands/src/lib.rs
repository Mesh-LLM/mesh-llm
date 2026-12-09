#![forbid(unsafe_code)]

pub mod agent_cli;
pub mod analytics;
pub mod auth;
pub mod benchmark;
mod capsules_witness;
pub mod config;
pub mod default_plugins;
pub mod doctor;
pub mod gpus;
pub mod kv_cache;
pub mod model_output;
pub mod model_package;
pub mod operational_logging;
pub mod owner_control;
pub mod plugin;
pub mod private_nodes;
pub mod runtime_native;
pub mod setup;
pub mod skills;
mod terminal;
pub mod uninstall;
pub mod update;
pub mod usage_reporting;
