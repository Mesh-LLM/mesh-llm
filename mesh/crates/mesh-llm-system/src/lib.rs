pub mod activity;
pub mod autoupdate;
pub mod backend;
pub mod benchmark;
pub mod benchmark_prompts;
pub mod capacity;
pub mod console_output;
pub use mesh_llm_release_footer as embedded_release_footer;
pub mod hardware;
pub mod local_http;
#[cfg(windows)]
pub mod powershell;
pub mod process;
#[cfg(windows)]
pub mod process_lifetime;
pub mod program;
pub mod release_target;
#[cfg(test)]
mod text_file_busy;
pub mod util;
pub mod vram;

pub mod native_runtime_install;
