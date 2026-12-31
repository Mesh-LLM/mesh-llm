use super::{
    DEFAULT_MESH_MCP_URL, OPENCODE_DEFAULT_CONTEXT_LIMIT, OPENCODE_INSTALL_HINT,
    OPENCODE_OUTPUT_LIMIT, build_mesh_provider_spec_for_test, build_opencode_launch_spec,
    build_opencode_launch_spec_with_limits, build_pi_provider_config,
    build_pi_provider_config_with_limits, cleanup_mesh_child, configure_claude_launch_command,
    configure_opencode_launch_command, goose_config_dir_for, is_loopback_http_url,
    launcher_exit_code, local_mcp_url, merge_goose_mcp_config, mesh_mcp_claude_config_json,
    normalize_opencode_host, opencode_missing_binary_guidance, pi_missing_binary_guidance,
    resolve_opencode_config_path_for, write_opencode_config_for_test, write_pi_config_for_test,
    write_pi_config_to_path,
};

const LOCAL_OPENCODE_HOST: &str = "127.0.0.1:9337";

#[test]
fn launcher_resolves_saved_quant_only_when_unambiguous() {
    let requested = Some("org/repo@v1:Q4_K_M#fast".to_owned());
    let resolve =
        |models: &[String]| super::choose_requested_or_agent_model(models, &requested, &mut None);
    let mut models = vec![
        "org/repo@v2:base-Q4_K_M.gguf#fast".into(),
        "org/repo@v1:base-Q4_K_M.gguf#slow".into(),
    ];
    assert!(resolve(&models).is_err());
    models.push("org/repo@v1:base-Q4_K_M.gguf#fast".into());
    assert_eq!(resolve(&models).unwrap(), models[2]);
    models.push("org/repo@v1:instruct-Q4_K_M.gguf#fast".into());
    assert!(resolve(&models).is_err());
    models.push(requested.clone().unwrap());
    assert_eq!(resolve(&models).unwrap(), models[4]);
}

fn write_config(
    config_path: &std::path::Path,
    models: &[String],
    host: &str,
) -> anyhow::Result<()> {
    tokio::runtime::Runtime::new()
        .expect("test runtime")
        .block_on(write_opencode_config_for_test(config_path, models, host))
}

#[test]
fn opencode_launch_spec_uses_mesh_provider_and_v1_base_url() {
    let spec = build_opencode_launch_spec(
        &[
            "GLM-4.7-Flash-Q4_K_M".to_string(),
            "bartowski/DeepSeek-R1.gguf".to_string(),
        ],
        "GLM-4.7-Flash-Q4_K_M",
        "http://127.0.0.1:9337/v1",
    );
    let config: serde_json::Value =
        serde_json::from_str(&spec.config_content).expect("valid OpenCode config JSON");

    assert_eq!(spec.provider_id, "mesh");
    assert_eq!(spec.api_key_env, "OPENAI_API_KEY");
    assert_eq!(spec.api_key_value, "dummy");
    assert_eq!(config["$schema"], "https://opencode.ai/config.json");
    assert_eq!(
        config["provider"]["mesh"]["npm"],
        "@ai-sdk/openai-compatible"
    );
    assert_eq!(config["provider"]["mesh"]["name"], "mesh-llm");
    assert_eq!(
        config["provider"]["mesh"]["options"]["baseURL"],
        "http://127.0.0.1:9337/v1"
    );
    // apiKey should NOT be in persisted config (handled at runtime via env var)
    assert!(
        config["provider"]["mesh"]["options"]
            .get("apiKey")
            .is_none(),
        "apiKey should not be in options for persisted config"
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]["GLM-4.7-Flash-Q4_K_M"]["name"],
        "GLM-4.7-Flash-Q4_K_M"
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]["bartowski/DeepSeek-R1.gguf"]["name"],
        "bartowski/DeepSeek-R1.gguf"
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]
            .as_object()
            .map(|m| m.len()),
        Some(2)
    );
    assert_eq!(config["mcp"]["mesh"]["type"], "remote");
    assert_eq!(config["mcp"]["mesh"]["enabled"], true);
    assert_eq!(config["mcp"]["mesh"]["url"], DEFAULT_MESH_MCP_URL);
}

#[test]
fn claude_mcp_config_points_at_mesh_mcp_http_endpoint() {
    let config = mesh_mcp_claude_config_json("http://127.0.0.1:3131/mcp").unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&config).unwrap();

    assert_eq!(
        parsed["mcpServers"]["mesh"]["type"],
        serde_json::json!("http")
    );
    assert_eq!(
        parsed["mcpServers"]["mesh"]["url"],
        serde_json::json!("http://127.0.0.1:3131/mcp")
    );
}

#[test]
fn goose_mcp_merge_preserves_existing_extensions() {
    let mut config: serde_yaml::Value = serde_yaml::from_str(
        r#"
extensions:
  developer:
    enabled: true
GOOSE_PROVIDER: mesh
"#,
    )
    .unwrap();
    let path = std::path::Path::new("/tmp/goose/config.yaml");

    merge_goose_mcp_config(&mut config, "http://127.0.0.1:3131/mcp", path).unwrap();
    let extensions = config
        .get("extensions")
        .and_then(serde_yaml::Value::as_mapping)
        .unwrap();

    assert!(extensions.contains_key("developer"));
    let mesh = extensions
        .get("mesh")
        .and_then(serde_yaml::Value::as_mapping)
        .unwrap();
    assert_eq!(
        mesh.get("type").and_then(serde_yaml::Value::as_str),
        Some("streamable_http")
    );
    assert_eq!(
        mesh.get("uri").and_then(serde_yaml::Value::as_str),
        Some("http://127.0.0.1:3131/mcp")
    );
}

#[test]
fn opencode_launch_spec_uses_mesh_prefixed_model() {
    let spec = build_opencode_launch_spec(
        &[
            "GLM-4.7-Flash-Q4_K_M".to_string(),
            "bartowski/DeepSeek-R1.gguf".to_string(),
        ],
        "bartowski/DeepSeek-R1.gguf",
        "http://127.0.0.1:8080/v1",
    );

    assert_eq!(spec.provider_id, "mesh");
    assert_eq!(spec.model, "mesh/bartowski/DeepSeek-R1.gguf");
}

#[test]
fn opencode_launch_command_uses_persisted_config_instead_of_env_blob() {
    let spec = build_opencode_launch_spec(
        &["GLM-4.7-Flash-Q4_K_M".to_string()],
        "GLM-4.7-Flash-Q4_K_M",
        "http://127.0.0.1:9337/v1",
    );
    let mut command = std::process::Command::new("opencode");

    configure_opencode_launch_command(&mut command, &spec);

    let args = command
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let envs = command
        .get_envs()
        .filter_map(|(key, value)| {
            value.map(|value| {
                (
                    key.to_string_lossy().into_owned(),
                    value.to_string_lossy().into_owned(),
                )
            })
        })
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(args, vec!["-m", "mesh/GLM-4.7-Flash-Q4_K_M"]);
    assert_eq!(
        envs.get("OPENAI_API_KEY").map(String::as_str),
        Some("dummy")
    );
    assert!(
        !envs.contains_key("OPENCODE_CONFIG_CONTENT"),
        "interactive launch should use the persisted opencode config"
    );
}

#[test]
fn claude_launch_command_sets_expected_args() {
    let mut command = std::process::Command::new("claude");

    configure_claude_launch_command(
        &mut command,
        [
            "--model",
            "GLM-4.7-Flash-Q4_K_M",
            "--settings",
            "{}",
            "--mcp-config",
            "{}",
        ],
    );

    let args = command
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect::<Vec<_>>();

    assert_eq!(
        args,
        vec![
            "--model",
            "GLM-4.7-Flash-Q4_K_M",
            "--settings",
            "{}",
            "--mcp-config",
            "{}"
        ]
    );
}

#[test]
fn opencode_install_hint_mentions_official_install_url() {
    assert!(OPENCODE_INSTALL_HINT.contains("https://opencode.ai/install"));
    assert_eq!(
        OPENCODE_INSTALL_HINT,
        "curl -fsSL https://opencode.ai/install | bash"
    );
}

#[test]
fn opencode_missing_binary_reports_official_install_hint() {
    let spec = build_opencode_launch_spec(
        &[
            "GLM-4.7-Flash-Q4_K_M".to_string(),
            "bartowski/DeepSeek-R1.gguf".to_string(),
        ],
        "GLM-4.7-Flash-Q4_K_M",
        "http://127.0.0.1:9337/v1",
    );
    let lines = opencode_missing_binary_guidance(
        &std::io::ErrorKind::NotFound.into(),
        "GLM-4.7-Flash-Q4_K_M",
        LOCAL_OPENCODE_HOST,
        &spec,
    );

    assert_eq!(lines[0], "opencode not found in PATH.");
    assert_eq!(lines[1], OPENCODE_INSTALL_HINT);
    assert_eq!(lines[2], "Then rerun through mesh-llm:");
    assert_eq!(
        lines[3],
        "  mesh-llm opencode --host 127.0.0.1:9337 --model GLM-4.7-Flash-Q4_K_M"
    );
    assert_eq!(
        lines[4],
        "mesh-llm writes the mesh provider into your OpenCode config before launching."
    );
}

#[test]
fn pi_missing_binary_guidance_quotes_model_argument() {
    let not_found = std::io::ErrorKind::NotFound.into();
    let lines = pi_missing_binary_guidance(&not_found, "mesh/Qwen's 3.6 27B");

    assert_eq!(lines[0], "pi not found in PATH.");
    assert_eq!(
        lines[1],
        "Install: npm install -g @mariozechner/pi-coding-agent"
    );
    assert_eq!(lines[2], "Or run manually:");
    assert_eq!(lines[3], "  pi --model 'mesh/Qwen'\"'\"'s 3.6 27B'");
}

#[test]
fn an_agent_that_could_not_start_gives_the_error_and_how_to_install_it() {
    let denied = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "Permission denied");
    let lines = pi_missing_binary_guidance(&denied, "mesh/model");

    assert_eq!(lines[0], "pi could not start: Permission denied");
    assert!(lines[1].starts_with("Install: "));
}

#[test]
fn test_write_creates_new_config_file() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("config.json");

    assert!(!config_path.exists());

    let models = vec!["qwen2.5-3b".to_string(), "glm-4.7-flash".to_string()];

    let result = write_config(&config_path, &models, LOCAL_OPENCODE_HOST);

    assert!(
        result.is_ok(),
        "write_opencode_config should succeed on new file"
    );
    assert!(config_path.exists(), "config file should be created");

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid JSON");

    assert_eq!(parsed["$schema"], "https://opencode.ai/config.json");
    assert!(parsed["provider"]["mesh"].is_object());
    assert_eq!(parsed["mcp"]["mesh"]["type"], "remote");
    assert_eq!(parsed["mcp"]["mesh"]["url"], "http://127.0.0.1:3131/mcp");
    assert_eq!(parsed["mcp"]["mesh"]["enabled"], true);
}

#[test]
fn test_write_merges_with_existing_providers() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("config.json");

    let existing_config = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "anthropic": {
                "npm": "@ai-sdk/anthropic",
                "name": "Anthropic",
                "options": {
                    "apiKey": "{env:ANTHROPIC_API_KEY}"
                },
                "models": {
                    "claude-3-sonnet": { "name": "claude-3-sonnet" }
                }
            },
            "openai": {
                "npm": "@ai-sdk/openai",
                "name": "OpenAI",
                "options": {
                    "apiKey": "{env:OPENAI_API_KEY}"
                },
                "models": {
                    "gpt-4o": { "name": "gpt-4o" }
                }
            }
        }
    });

    std::fs::write(
        &config_path,
        serde_json::to_string_pretty(&existing_config).unwrap(),
    )
    .expect("failed to write initial config");

    let models = vec!["qwen2.5-3b".to_string()];

    let result = write_config(&config_path, &models, LOCAL_OPENCODE_HOST);

    assert!(result.is_ok(), "merge should succeed");

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid JSON");

    assert_eq!(parsed["$schema"], "https://opencode.ai/config.json");
    assert!(
        parsed["provider"]["anthropic"].is_object(),
        "anthropic provider should be preserved"
    );
    assert!(
        parsed["provider"]["openai"].is_object(),
        "openai provider should be preserved"
    );
    assert!(
        parsed["provider"]["mesh"].is_object(),
        "mesh provider should be added"
    );
    assert_eq!(
        parsed["provider"]["anthropic"]["name"], "Anthropic",
        "anthropic name should be unchanged"
    );
}

#[test]
fn test_write_overwrites_mesh_provider() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("config.json");

    let existing_config = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "mesh": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "mesh-llm-old",
                "options": {
                    "baseURL": "http://127.0.0.1:8080/v1",
                    "apiKey": "{env:OPENAI_API_KEY}"
                },
                "models": {
                    "old-model": { "name": "old-model" }
                }
            }
        }
    });

    std::fs::write(
        &config_path,
        serde_json::to_string_pretty(&existing_config).unwrap(),
    )
    .expect("failed to write initial config");

    let models = vec!["qwen2.5-3b".to_string(), "deepseek-r1".to_string()];

    let result = write_config(&config_path, &models, LOCAL_OPENCODE_HOST);

    assert!(result.is_ok(), "overwrite should succeed");

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid JSON");

    assert_eq!(
        parsed["provider"]["mesh"]["name"], "mesh-llm",
        "mesh name should be updated"
    );
    assert_eq!(
        parsed["provider"]["mesh"]["options"]["baseURL"], "http://127.0.0.1:9337/v1",
        "baseURL should be updated to new port"
    );
    assert!(
        parsed["provider"]["mesh"]["models"]["old-model"].is_null(),
        "old model should be removed"
    );
    assert_eq!(
        parsed["provider"]["mesh"]["models"]["qwen2.5-3b"]["name"], "qwen2.5-3b",
        "new model should be present"
    );
    assert_eq!(
        parsed["provider"]["mesh"]["models"]["deepseek-r1"]["name"], "deepseek-r1",
        "second new model should be present"
    );
}

#[test]
fn test_build_mesh_provider_spec_generates_correct_format() {
    let models = vec![
        "Qwen2.5-3B-Q4_K_M".to_string(),
        "bartowski/GLM-4.7-Flash-Q4_K_M".to_string(),
    ];
    let spec = build_mesh_provider_spec_for_test(&models, LOCAL_OPENCODE_HOST);

    assert!(spec.is_object(), "should return a JSON object");

    assert_eq!(
        spec["npm"], "@ai-sdk/openai-compatible",
        "npm package should match opencode format"
    );
    assert_eq!(spec["name"], "mesh-llm", "name field should be mesh-llm");
    assert!(spec["options"].is_object(), "options should be an object");
    assert_eq!(
        spec["options"]["baseURL"], "http://127.0.0.1:9337/v1",
        "baseURL should include /v1 suffix and correct port"
    );
    // apiKey is not persisted in config (handled at runtime via env var)
    assert!(
        spec["options"].get("apiKey").is_none(),
        "apiKey should not be in options for persisted config"
    );
    assert!(spec["models"].is_object(), "models should be an object");
    assert_eq!(
        spec["models"]["Qwen2.5-3B-Q4_K_M"]["name"], "Qwen2.5-3B-Q4_K_M",
        "model name should match input"
    );
    assert_eq!(
        spec["models"]["bartowski/GLM-4.7-Flash-Q4_K_M"]["name"], "bartowski/GLM-4.7-Flash-Q4_K_M",
        "model with slash in name should work correctly"
    );
}

#[test]
fn test_write_handles_empty_models_list() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("config.json");

    let models: Vec<String> = vec![];

    let result = write_config(&config_path, &models, LOCAL_OPENCODE_HOST);

    assert!(result.is_ok(), "should succeed with empty models list");
    assert!(config_path.exists(), "config file should still be created");

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid JSON");

    assert!(
        parsed["provider"]["mesh"]["models"].is_object(),
        "models field should exist even when empty"
    );
    assert_eq!(
        parsed["provider"]["mesh"]["models"]
            .as_object()
            .map(|m| m.len())
            .unwrap_or(0),
        0,
        "models object should be empty"
    );
}

#[test]
fn test_write_handles_special_characters_in_model_names() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("config.json");

    let models = vec![
        "model-with-dashes".to_string(),
        "model_with_underscores".to_string(),
        "ModelWithCamelCase".to_string(),
        "bartowski/model-v2.5-Q4_K_M.gguf".to_string(),
        "1-model-starting-with-number".to_string(),
    ];

    let result = write_config(&config_path, &models, LOCAL_OPENCODE_HOST);

    assert!(
        result.is_ok(),
        "should succeed with special character model names"
    );

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid JSON");

    for model in &models {
        assert!(
            !parsed["provider"]["mesh"]["models"][model].is_null(),
            "model '{}' should be present in config",
            model
        );
        assert_eq!(
            parsed["provider"]["mesh"]["models"][model]["name"], *model,
            "model name should match exactly"
        );
    }
}

#[test]
fn test_write_preserves_existing_file_schema() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("config.json");

    let existing_config = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "$customField": "preserve-me",
        "provider": {}
    });

    std::fs::write(
        &config_path,
        serde_json::to_string_pretty(&existing_config).unwrap(),
    )
    .expect("failed to write initial config");

    let models = vec!["qwen".to_string()];

    let result = write_config(&config_path, &models, LOCAL_OPENCODE_HOST);

    assert!(result.is_ok());

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid JSON");

    assert_eq!(
        parsed["$schema"], "https://opencode.ai/config.json",
        "schema should be preserved"
    );
    assert_eq!(
        parsed["$customField"], "preserve-me",
        "custom fields at root level should be preserved"
    );
}

#[test]
fn pi_provider_config_lists_all_mesh_models_with_models_key_last() {
    let models = vec!["Qwen 3.6 27B".to_string(), "Qwen 3.5 4B".to_string()];
    let provider = build_pi_provider_config(&models, "http://localhost:9337/v1");

    assert_eq!(provider["api"], "openai-completions");
    assert_eq!(provider["apiKey"], "mesh");
    assert_eq!(provider["baseUrl"], "http://localhost:9337/v1");
    assert_eq!(provider["compat"]["supportsStore"], false);
    assert_eq!(provider["compat"]["supportsDeveloperRole"], false);
    assert_eq!(provider["compat"]["supportsUsageInStreaming"], true);
    assert_eq!(provider["models"].as_array().map(Vec::len), Some(2));
    assert_eq!(provider["models"][0]["id"], "Qwen 3.6 27B");
    assert_eq!(provider["models"][0]["name"], "Qwen 3.6 27B");
    assert_eq!(provider["models"][1]["id"], "Qwen 3.5 4B");
    assert_eq!(provider["models"][1]["name"], "Qwen 3.5 4B");

    let key_order: Vec<&str> = provider
        .as_object()
        .expect("provider is object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(key_order.last(), Some(&"models"));
}

#[test]
fn pi_provider_config_includes_context_window_and_max_tokens_when_known() {
    let models = vec![
        "Qwen3.6-27B-UD-Q4_K_XL".to_string(),
        "Qwen3.5-4B-UD-Q4_K_XL".to_string(),
        "Unknown-Model".to_string(),
    ];
    let mut context_lengths = std::collections::HashMap::new();
    context_lengths.insert("Qwen3.6-27B-UD-Q4_K_XL".to_string(), Some(262144));
    context_lengths.insert("Qwen3.5-4B-UD-Q4_K_XL".to_string(), Some(65536));
    context_lengths.insert("Unknown-Model".to_string(), None);

    let provider = build_pi_provider_config_with_limits(
        &models,
        "http://carrack.patio51.com:9337/v1",
        &context_lengths,
    );

    assert_eq!(provider["models"][0]["contextWindow"], 262144);
    assert_eq!(provider["models"][0]["maxTokens"], 262144);
    assert_eq!(provider["models"][1]["contextWindow"], 65536);
    assert_eq!(provider["models"][1]["maxTokens"], 65536);
    assert!(
        provider["models"][2]["contextWindow"].is_null(),
        "model with unknown context_length should omit contextWindow"
    );
    assert!(
        provider["models"][2]["maxTokens"].is_null(),
        "model with unknown context_length should omit maxTokens"
    );

    let key_order: Vec<&str> = provider
        .as_object()
        .expect("provider is object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(key_order.last(), Some(&"models"));
}

#[test]
fn pi_write_creates_provider_and_preserves_other_providers() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("models.json");
    let existing_config = serde_json::json!({
        "providers": {
            "anthropic": {
                "api": "anthropic",
                "apiKey": "preserve-me",
                "models": [{ "id": "claude" }]
            }
        }
    });
    std::fs::write(
        &config_path,
        serde_json::to_string_pretty(&existing_config).unwrap(),
    )
    .expect("failed to write initial config");

    let models = vec!["Qwen 3.6 27B".to_string(), "Qwen 3.5 4B".to_string()];
    write_pi_config_to_path(&config_path, &models, "http://localhost:9337/v1")
        .expect("pi write should succeed");

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid JSON");

    assert_eq!(parsed["providers"]["anthropic"]["apiKey"], "preserve-me");
    assert_eq!(parsed["providers"]["mesh"]["api"], "openai-completions");
    assert_eq!(
        parsed["providers"]["mesh"]["baseUrl"],
        "http://localhost:9337/v1"
    );
    assert_eq!(
        parsed["providers"]["mesh"]["models"]
            .as_array()
            .map(Vec::len),
        Some(2)
    );
    assert!(
        !parsed["providers"]["mesh"]["models"]
            .as_array()
            .expect("models is array")
            .iter()
            .any(|model| model["id"] == "auto"),
        "pi --write should list mesh models, not add a synthetic auto model"
    );
}

#[test]
fn pi_write_uses_normalized_remote_host_as_base_url() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("models.json");
    let models = vec![
        "Qwen3.5-4B-UD-Q4_K_XL".to_string(),
        "Qwen3.6-27B-UD-Q4_K_XL".to_string(),
    ];

    write_pi_config_for_test(
        &config_path,
        &models,
        "https://carrack.patio51.com:9443/custom/path",
    )
    .expect("pi write should succeed with a full remote URL");

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid JSON");

    assert_eq!(
        parsed["providers"]["mesh"]["baseUrl"],
        "https://carrack.patio51.com:9443/v1"
    );
    assert_eq!(parsed["providers"]["mesh"]["models"][0]["id"], models[0]);
    assert_eq!(parsed["providers"]["mesh"]["models"][1]["id"], models[1]);

    let key_order: Vec<&str> = parsed["providers"]["mesh"]
        .as_object()
        .expect("provider is object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(key_order.last(), Some(&"models"));
}

#[test]
fn pi_write_rejects_invalid_json_without_clobbering_config() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("models.json");
    std::fs::write(&config_path, "not-json").expect("failed to write invalid config");

    let err = write_pi_config_to_path(
        &config_path,
        &["Qwen 3.6 27B".to_string()],
        "http://localhost:9337/v1",
    )
    .expect_err("invalid JSON should fail");

    assert!(err.to_string().contains("Failed to parse"));
    assert_eq!(
        std::fs::read_to_string(&config_path).expect("failed to reread config"),
        "not-json"
    );
}

#[test]
fn pi_write_rejects_non_object_providers() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("models.json");
    std::fs::write(&config_path, r#"{"providers": []}"#)
        .expect("failed to write invalid providers config");

    let err = write_pi_config_to_path(
        &config_path,
        &["Qwen 3.6 27B".to_string()],
        "http://localhost:9337/v1",
    )
    .expect_err("array providers should fail");

    assert!(err.to_string().contains("providers"));
    assert!(err.to_string().contains("object"));
}

#[test]
fn opencode_write_rejects_non_object_provider() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, r#"{"provider": []}"#)
        .expect("failed to write invalid provider config");

    let result = write_config(&config_path, &["qwen".to_string()], LOCAL_OPENCODE_HOST);

    let err = result.expect_err("array provider should fail");
    assert!(err.to_string().contains("provider"));
    assert!(err.to_string().contains("object"));
}

#[test]
fn test_build_opencode_launch_spec_with_limits_includes_context_length() {
    let mut context_lengths = std::collections::HashMap::new();
    context_lengths.insert("Qwen3.5-27B".to_string(), Some(262144));
    context_lengths.insert("Gemma-7B".to_string(), Some(8192));
    context_lengths.insert("Llama-3B".to_string(), None);

    let models = vec![
        "Qwen3.5-27B".to_string(),
        "Gemma-7B".to_string(),
        "Llama-3B".to_string(),
    ];

    let spec = build_opencode_launch_spec_with_limits(
        &models,
        "Qwen3.5-27B",
        "http://127.0.0.1:9337/v1",
        DEFAULT_MESH_MCP_URL,
        &context_lengths,
    );
    let config: serde_json::Value = serde_json::from_str(&spec.config_content).expect("valid JSON");

    assert_eq!(
        config["provider"]["mesh"]["models"]["Qwen3.5-27B"]["name"],
        "Qwen3.5-27B"
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]["Qwen3.5-27B"]["limit"]["context"],
        262144
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]["Qwen3.5-27B"]["limit"]["output"],
        OPENCODE_OUTPUT_LIMIT
    );

    assert_eq!(
        config["provider"]["mesh"]["models"]["Gemma-7B"]["name"],
        "Gemma-7B"
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]["Gemma-7B"]["limit"]["context"],
        8192
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]["Gemma-7B"]["limit"]["output"],
        OPENCODE_OUTPUT_LIMIT
    );

    assert_eq!(
        config["provider"]["mesh"]["models"]["Llama-3B"]["name"],
        "Llama-3B"
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]["Llama-3B"]["limit"]["context"],
        OPENCODE_DEFAULT_CONTEXT_LIMIT
    );
    assert_eq!(
        config["provider"]["mesh"]["models"]["Llama-3B"]["limit"]["output"],
        OPENCODE_OUTPUT_LIMIT
    );
}

#[test]
fn opencode_host_normalization_defaults_bare_host_ports_and_management_lookup() {
    let target = normalize_opencode_host("mesh.example.com").expect("valid host");

    assert_eq!(target.api_base_url, "http://mesh.example.com:9337/v1");
    assert_eq!(
        target.api_models_url,
        "http://mesh.example.com:9337/v1/models"
    );
    assert_eq!(target.mcp_url, "http://mesh.example.com:3131/mcp");
    assert!(!target.auto_start_local_mesh);
}

#[test]
fn opencode_host_normalization_treats_bare_port_as_loopback_api_port() {
    let target = normalize_opencode_host("9443").expect("valid port-only host");

    assert_eq!(target.api_base_url, "http://127.0.0.1:9443/v1");
    assert_eq!(target.api_models_url, "http://127.0.0.1:9443/v1/models");
    assert_eq!(target.mcp_url, "http://127.0.0.1:3131/mcp");
    assert!(target.auto_start_local_mesh);
    assert_eq!(target.local_port, Some(9443));
}

#[test]
fn opencode_host_normalization_defaults_scheme_loopback_to_mesh_ports() {
    let localhost = normalize_opencode_host("http://localhost").expect("valid localhost URL");
    let loopback = normalize_opencode_host("http://127.0.0.1").expect("valid loopback URL");

    assert_eq!(localhost.api_base_url, "http://localhost:9337/v1");
    assert_eq!(localhost.api_models_url, "http://localhost:9337/v1/models");
    assert!(localhost.auto_start_local_mesh);
    assert_eq!(localhost.local_port, Some(9337));

    assert_eq!(loopback.api_base_url, "http://127.0.0.1:9337/v1");
    assert!(loopback.auto_start_local_mesh);
    assert_eq!(loopback.local_port, Some(9337));
}

#[test]
fn opencode_host_normalization_uses_management_port_for_explicit_loopback_api_urls() {
    let localhost = normalize_opencode_host("http://localhost:9337").expect("valid localhost URL");
    let loopback = normalize_opencode_host("http://127.0.0.1:9443").expect("valid loopback URL");

    assert_eq!(localhost.api_base_url, "http://localhost:9337/v1");
    assert!(localhost.auto_start_local_mesh);
    assert_eq!(localhost.local_port, Some(9337));

    assert_eq!(loopback.api_base_url, "http://127.0.0.1:9443/v1");
    assert!(loopback.auto_start_local_mesh);
    assert_eq!(loopback.local_port, Some(9443));
}

#[test]
fn opencode_host_validation_mentions_opencode_host() {
    let err = normalize_opencode_host("   ").expect_err("empty host should fail");

    assert!(err.to_string().contains("OpenCode host"));
    assert!(!err.to_string().contains("mesh host"));
}

#[test]
fn opencode_host_normalization_does_not_auto_start_https_loopback() {
    let target = normalize_opencode_host("https://localhost:9337").expect("valid HTTPS URL");

    assert_eq!(target.api_base_url, "https://localhost:9337/v1");
    assert!(!target.auto_start_local_mesh);
    assert_eq!(target.local_port, Some(9337));
}

#[test]
fn opencode_host_normalization_preserves_full_url_origin() {
    let target =
        normalize_opencode_host("https://mesh.example.com:9443/custom/path").expect("valid URL");

    assert_eq!(target.api_base_url, "https://mesh.example.com:9443/v1");
    assert!(!target.auto_start_local_mesh);
}

#[test]
fn opencode_host_normalization_marks_loopback_targets_for_auto_start() {
    let localhost = normalize_opencode_host("127.0.0.1").expect("valid loopback host");
    let remote = normalize_opencode_host("https://mesh.example.com").expect("valid host");

    assert!(localhost.auto_start_local_mesh);
    assert_eq!(localhost.local_port, Some(9337));
    assert!(!remote.auto_start_local_mesh);
}

#[test]
fn resolve_opencode_config_path_accepts_jsonc_only_configs() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_dir = temp_dir.path().join(".config").join("opencode");
    std::fs::create_dir_all(&config_dir).expect("failed to create config dir");
    let jsonc_path = config_dir.join("opencode.jsonc");
    std::fs::write(&jsonc_path, "{/* comments */}").expect("failed to write jsonc config");

    let resolved = resolve_opencode_config_path_for(None, None, temp_dir.path())
        .expect("jsonc should resolve");

    assert_eq!(resolved, jsonc_path);
}

#[test]
fn resolve_opencode_config_path_follows_where_opencode_reads_its_config() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let home = temp_dir.path().join("home");
    let xdg = temp_dir.path().join("xdg");
    let custom = temp_dir.path().join("custom");
    let resolve = |config_dir: Option<&std::path::Path>, xdg: Option<&std::path::Path>| {
        resolve_opencode_config_path_for(config_dir.map(Into::into), xdg.map(Into::into), &home)
            .expect("config should resolve")
    };
    let empty = std::path::Path::new("");
    let default_path = home.join(".config").join("opencode").join("opencode.json");

    assert_eq!(resolve(None, None), default_path);
    // OpenCode treats an empty variable as unset.
    assert_eq!(resolve(Some(empty), Some(empty)), default_path);
    assert_eq!(
        resolve(None, Some(&xdg)),
        xdg.join("opencode").join("opencode.json")
    );
    // OPENCODE_CONFIG_DIR is the config directory itself, and wins.
    assert_eq!(
        resolve(Some(&custom), Some(&xdg)),
        custom.join("opencode.json")
    );
}

#[test]
fn opencode_write_accepts_jsonc_config_with_comments_and_trailing_commas() {
    let temp_dir = tempfile::tempdir().expect("failed to create temp dir");
    let config_path = temp_dir.path().join("opencode.jsonc");
    std::fs::write(
        &config_path,
        r#"{
              // Existing OpenCode setting
              "$schema": "https://opencode.ai/config.json",
              "theme": "opencode",
            }"#,
    )
    .expect("failed to write jsonc config");

    write_config(
        &config_path,
        &["Qwen3.5-27B".to_string()],
        LOCAL_OPENCODE_HOST,
    )
    .expect("jsonc config should be updated");

    let content = std::fs::read_to_string(&config_path).expect("failed to read config");
    let parsed: serde_json::Value = serde_json::from_str(&content).expect("written JSON");
    assert_eq!(parsed["theme"], "opencode");
    assert!(parsed["provider"]["mesh"].is_object());
}

/// A child that outlives the test unless it is stopped. Windows has no
/// `sleep`; `ping` waits about a second between loopback echoes.
fn long_child(stdout: std::process::Stdio) -> std::process::Child {
    #[cfg(windows)]
    let mut command = std::process::Command::new("ping");
    #[cfg(windows)]
    command.args(["-n", "31", "127.0.0.1"]);
    #[cfg(not(windows))]
    let mut command = std::process::Command::new("sleep");
    #[cfg(not(windows))]
    command.arg("30");
    command
        .stdout(stdout)
        .spawn()
        .expect("failed to spawn test child")
}

#[tokio::test]
async fn a_started_node_stops_when_the_launcher_is_interrupted() {
    let mut child = long_child(std::process::Stdio::piped());
    let mut stdout = child.stdout.take().expect("piped stdout");
    let started = std::time::Instant::now();

    let launch = async move {
        let _node = super::StartedNode(Some(child));
        std::future::pending::<()>().await;
    };
    let interrupted = tokio::time::timeout(std::time::Duration::from_millis(50), launch).await;

    assert!(interrupted.is_err());
    // The pipe only ends once the child that holds it is gone.
    std::io::Read::read_to_end(&mut stdout, &mut Vec::new()).expect("read until the child ends");
    assert!(started.elapsed() < std::time::Duration::from_secs(15));
}

#[test]
fn a_started_node_that_is_kept_goes_on() {
    let node = super::StartedNode(Some(long_child(std::process::Stdio::null())));

    let mut child = node.keep();

    let running = child.as_mut().expect("child handle").try_wait();
    cleanup_mesh_child(&mut child);
    assert!(matches!(running, Ok(None)), "{running:?}");
}

#[test]
fn cleanup_mesh_child_stops_spawned_process() {
    let mut child = Some(long_child(std::process::Stdio::null()));

    cleanup_mesh_child(&mut child);

    assert!(child.is_some());
    let status = child
        .as_mut()
        .expect("child handle retained")
        .try_wait()
        .expect("wait should succeed");
    assert!(status.is_some(), "child should be exited after cleanup");
}

#[test]
fn served_inventory_limits_feed_every_launcher_without_native_headroom() {
    let inventory = super::ModelInventory::from_response(&serde_json::json!({"data":[
        {"id":"org/Ornith:Q4_K_M","metadata":{"context_length":16384,"native_context_length":262144,"max_context_length":65536}},
        {"id":"peer/Qwen:Q8","metadata":{"context_length":4096}},
        {"id":"mesh"}
    ]}));
    assert_eq!(inventory.context_limit("org/Ornith:Q4_K_M"), 16384);
    assert_eq!(inventory.context_limit("peer/Qwen:Q8"), 4096);
    assert_eq!(inventory.context_limit("mesh"), 4096);
    let pi = super::build_pi_provider_config_with_limits(
        &inventory.names,
        "http://localhost/v1",
        &inventory.context_lengths,
    );
    assert_eq!(pi["models"][0]["contextWindow"], 16384);
    assert_eq!(pi["models"][1]["contextWindow"], 4096);
    assert_eq!(pi["models"][2]["contextWindow"], 4096);
    let opencode = super::build_opencode_launch_spec_with_limits(
        &inventory.names,
        &inventory.names[0],
        "http://localhost/v1",
        "http://localhost/mcp",
        &inventory.context_lengths,
    );
    let config: serde_json::Value = serde_json::from_str(&opencode.config_content).unwrap();
    assert_eq!(
        config["provider"]["mesh"]["models"]["org/Ornith:Q4_K_M"]["limit"]["context"],
        16384
    );
    assert_eq!(inventory.goose_models()[0]["context_limit"], 16384);
    assert_eq!(inventory.goose_models()[2]["context_limit"], 4096);
    let mut settings = serde_json::json!({"env":{}});
    super::model_inventory::apply_claude_limits(
        &mut settings,
        "org/Ornith:Q4_K_M",
        inventory.context_limit("org/Ornith:Q4_K_M"),
    );
    assert_eq!(settings["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "16384");
    assert_eq!(settings["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "4096");
    // Unrecognized IDs apply the served limit directly; compaction stays on.
    assert!(settings["env"].get("DISABLE_COMPACT").is_none());
    let mut settings = serde_json::json!({"env":{}});
    super::model_inventory::apply_claude_limits(&mut settings, "claude-sonnet-4-6", 16384);
    // claude-* IDs ignore CLAUDE_CODE_MAX_CONTEXT_TOKENS in Claude Code
    // (v2.1.193+), so auto-compact must be disabled for the served window.
    assert_eq!(settings["env"]["DISABLE_COMPACT"], "1");
    assert_eq!(settings["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "16384");
    assert_eq!(settings["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "4096");
}

#[test]
fn inventory_invalid_or_missing_windows_use_explicit_bounded_fallback() {
    let inventory = super::ModelInventory::from_response(&serde_json::json!({"data":[
        {"id":"zero","metadata":{"context_length":0}},
        {"id":"overflow","metadata":{"context_length":4294967296_u64}},
        {"id":"negative","metadata":{"context_length":-1}},
        {"id":"native-only","metadata":{"native_context_length":262144}},
        {"id":"mesh"}
    ]}));
    for name in &inventory.names {
        assert_eq!(inventory.context_limit(name), 8192);
    }
    let mut settings = serde_json::json!({"env":{}});
    super::model_inventory::apply_claude_limits(&mut settings, "org/custom-llm", 2048);
    assert_eq!(settings["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "512");
}

#[tokio::test]
async fn remote_inventory_fetch_preserves_context_with_served_id() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        assert!(line.starts_with("GET /v1/models "));
        loop {
            line.clear();
            assert!(reader.read_line(&mut line).await.unwrap() > 0);
            if line == "\r\n" {
                break;
            }
        }
        let mut stream = reader.into_inner();
        let body = r#"{"data":[{"id":"org/remote:Q4","metadata":{"context_length":16384,"native_context_length":262144}}]}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
    });
    let (inventory, chosen) = super::fetch_mesh_models(
        &reqwest::Client::new(),
        &format!("http://{address}/v1/models"),
        &None,
    )
    .await
    .unwrap();
    assert_eq!(chosen, "org/remote:Q4");
    assert_eq!(inventory.context_limit(&chosen), 16384);
    server.await.unwrap();
}

#[test]
fn local_mcp_url_follows_the_console_port() {
    assert_eq!(local_mcp_url(3131), DEFAULT_MESH_MCP_URL);
    assert_eq!(local_mcp_url(13131), "http://127.0.0.1:13131/mcp");
}

#[test]
fn goose_config_dir_follows_where_goose_reads_its_config() {
    // Absolute on every platform, so the cases hold wherever the test runs.
    let base = std::env::temp_dir();
    let home = base.join("home");
    let goose_home =
        |appdata: Option<std::path::PathBuf>| goose_config_dir_for(None, appdata, None, &home);
    assert_eq!(goose_home(None), home.join(".config").join("goose"));
    assert_eq!(
        goose_home(Some(base.join("Roaming"))),
        base.join("Roaming")
            .join("Block")
            .join("goose")
            .join("config")
    );
    assert_eq!(
        goose_config_dir_for(None, None, Some(base.join("xdg").into()), &home),
        base.join("xdg").join("goose")
    );
    // goose ignores a relative XDG_CONFIG_HOME or GOOSE_PATH_ROOT.
    assert_eq!(
        goose_config_dir_for(Some("root".into()), None, Some("xdg".into()), &home),
        home.join(".config").join("goose")
    );
    assert_eq!(
        goose_config_dir_for(
            Some(base.join("root").into()),
            Some(base.join("Roaming")),
            None,
            &home
        ),
        base.join("root").join("config")
    );
}
#[cfg(unix)]
#[test]
fn launcher_exit_code_maps_child_outcomes_to_script_exit_codes() {
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;

    // Success stays success: no error to report.
    assert_eq!(launcher_exit_code(&Ok(ExitStatus::from_raw(0))), None);
    // A nonzero exit propagates the agent's own code (waitpid: code << 8).
    assert_eq!(
        launcher_exit_code(&Ok(ExitStatus::from_raw(3 << 8))),
        Some(3)
    );
    // A signal termination reports the shell convention 128 + signal
    // (waitpid encodes a signal as the raw status).
    assert_eq!(launcher_exit_code(&Ok(ExitStatus::from_raw(9))), Some(137));
}

#[cfg(windows)]
#[test]
#[serial_test::serial]
fn an_agent_installed_by_npm_starts_from_its_batch_file() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(
        folder.path().join("mesh-test-npm-agent.cmd"),
        "@exit /b 7\r\n",
    )
    .unwrap();
    let path = format!(
        "{};{}",
        folder.path().display(),
        std::env::var("PATH").unwrap()
    );
    let status = mesh_llm_config::with_env_override_for_test("PATH", &path, || {
        super::agent_command("mesh-test-npm-agent")
            .args(["--model", "mesh/auto"])
            .status()
    });
    assert_eq!(launcher_exit_code(&status), Some(7));
}

#[test]
fn launcher_exit_code_reports_a_spawn_failure_as_one() {
    let not_found = std::io::Error::new(std::io::ErrorKind::NotFound, "agent not found");
    assert_eq!(launcher_exit_code(&Err(not_found)), Some(1));
}

#[test]
fn only_plain_http_loopback_targets_get_the_local_client() {
    for (host, local) in [
        ("127.0.0.1:9337", true),
        ("9337", true),
        ("localhost", true),
        ("http://LOCALHOST:9337", true),
        ("http://127.0.0.2:9337", true),
        ("[::1]:9337", true),
        ("http://[::1]:9337/v1", true),
        ("https://127.0.0.1:9337", false),
        ("https://[::1]:9337", false),
        ("http://192.168.1.10:9337", false),
        ("mesh.example.com", false),
        ("https://mesh.example.com", false),
    ] {
        let target = normalize_opencode_host(host).unwrap();
        assert_eq!(
            is_loopback_http_url(&target.api_base_url),
            local,
            "{host} -> {}",
            target.api_base_url
        );
    }
}
