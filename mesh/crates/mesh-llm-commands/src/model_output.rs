//! Mesh console destinations for Skippy-owned model commands.
pub fn model_output_context() -> skippy_commands::models::ModelCommandContext {
    skippy_commands::models::ModelCommandContext {
        program: "mesh-llm",
        cache_root: mesh_llm_system::native_runtime_install::mesh_cache_dir(),
        fit_budget_bytes: mesh_llm_system::capacity::local_fit_budget_bytes(
            &mesh_llm_system::hardware::survey(),
        ),
        terminal_progress: !mesh_llm_events::json_mode_enabled()
            && skippy_commands::console::stderr_is_terminal(),
        byte_progress: None,
        console_out: || Box::new(mesh_llm_events::console_out()),
        console_err: || Box::new(mesh_llm_events::console_err()),
        machine_out: || Box::new(mesh_llm_events::machine_out()),
        pager: skippy_commands::console::page_model_table,
    }
}
