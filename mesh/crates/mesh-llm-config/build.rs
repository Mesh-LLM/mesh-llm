fn main() {
    // `option_env!("MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD")` is resolved at
    // compile time, so without this a changed value would not rebuild the crate.
    println!("cargo:rerun-if-env-changed=MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD");
    if let Some(value) = std::env::var_os("MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD")
        && value != "0"
        && value != "1"
    {
        panic!("MESH_LLM_BUILD_NO_RUNTIME_DOWNLOAD must be 0 or 1, not {value:?}");
    }
}
