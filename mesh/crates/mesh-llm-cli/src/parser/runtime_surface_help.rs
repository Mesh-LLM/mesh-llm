use super::normalization::RuntimeSurface;

/// Help text for the serve/client runtime surfaces, shown instead of the root
/// help when the pseudo-subcommand surface is detected in argv.
pub fn runtime_surface_help(surface: RuntimeSurface) -> String {
    match surface {
        RuntimeSurface::Serve => concat!(
            "Serve local models and join or publish a mesh.\n\n",
            "Usage: mesh-llm serve [OPTIONS]\n\n",
            "Common serving options:\n",
            "      --model <MODEL>          Startup model to serve from the catalog, a path, or a Hugging Face ref\n",
            "      --gguf <GGUF>            Raw local GGUF file to serve directly\n",
            "      --memberships-config <PATH>  Local memberships TOML for sharing one GGUF across independent meshes\n",
            "      --mmproj <MMPROJ>        Multimodal projector for the primary served model\n",
            "      --auto                   Auto-join the best discovered mesh\n",
            "      --join <JOIN>            Join a mesh via invite token\n",
            "      --join-file <PATH>       Read the invite token from a file (re-read on rejoin)\n",
            "      --publish                Publish this mesh for discovery\n",
            "      --local-chat-http        Use loopback HTTP for local chat instead of the default in-process path\n",
            "      --local-model-only       Serve one local model without mesh networking or management APIs\n",
            "      --port <PORT>            OpenAI-compatible API port [default: 9337]\n",
            "      --console <CONSOLE>      Management console/API port [default: 3131]\n",
            "      --log-format <FORMAT>    Terminal output format [default: pretty]\n\n",
            "Bare `mesh-llm serve` loads startup models from ~/.mesh-llm/config.toml.\n",
            "Add [[models]] there or pass --model / --gguf explicitly.\n",
            "With --memberships-config, pass exactly one --gguf. Topology, trust and host limits\n",
            "come from that local file; --ctx-size and --parallel override its native limits.\n",
            "Validate it with `mesh-llm config validate --memberships-config <PATH>`.\n",
            "With --local-model-only, --model, --gguf, and --mmproj must be absolute, non-symlink paths.\n",
            "Joining a private mesh: pass --join <TOKEN>, or --join-file <PATH> to keep the invite token\n",
            "out of argv. With 'setup --service', put MESH_LLM_JOIN_FILE in the service env file\n",
            "(~/.config/mesh-llm/service.env) so the generated unit needs no hand-editing.\n",
            "On Windows the file is %APPDATA%\\mesh-llm\\service.env, and MESH_LLM_SERVE_ARGS there\n",
            "adds flags to the service's serve, such as --auto; quote a path with spaces:\n",
            "MESH_LLM_SERVE_ARGS=--model \"C:\\Program Files\\model.gguf\"\n",
            "Run `mesh-llm --help-advanced` for the full runtime option surface.\n"
        )
        .to_string(),
        RuntimeSurface::Client => concat!(
            "Run as a client-only mesh node with no local model required.\n\n",
            "Usage: mesh-llm client [OPTIONS]\n\n",
            "Common client options:\n",
            "      --auto                   Auto-join the best discovered mesh\n",
            "      --discover[=<NAME>]      Discover and join a mesh by name\n",
            "      --join <JOIN>            Join a mesh via invite token\n",
            "      --join-file <PATH>       Read the invite token from a file (re-read on rejoin)\n",
            "      --port <PORT>            Local OpenAI-compatible proxy port [default: 9337]\n",
            "      --console <CONSOLE>      Management console/API port [default: 3131]\n",
            "      --log-format <FORMAT>    Terminal output format [default: pretty]\n\n",
            "Run `mesh-llm --help-advanced` for the full runtime option surface.\n"
        )
        .to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_surface_help_describes_serving_options() {
        let help = runtime_surface_help(RuntimeSurface::Serve);

        assert!(help.contains("Usage: mesh-llm serve"));
        assert!(help.contains("--model"));
        assert!(help.contains("--gguf"));
        assert!(help.contains("--local-model-only"));
        assert!(help.contains("--local-chat-http"));
        assert!(help.contains("startup models"));
        assert!(!help.contains("Pool GPUs over the internet for LLM inference\n\nUsage: mesh-llm"));
    }

    #[test]
    fn client_surface_help_describes_client_options() {
        let help = runtime_surface_help(RuntimeSurface::Client);

        assert!(help.contains("Usage: mesh-llm client"));
        assert!(help.contains("--auto"));
        assert!(help.contains("--discover"));
        assert!(help.contains("client-only"));
        assert!(!help.contains("--model <MODEL>"));
    }
}
