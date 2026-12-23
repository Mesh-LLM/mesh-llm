#[test]
fn operator_grants_round_trip_and_reject_invalid_headers() {
    let text = r#"
version = 1
[[plugin]]
name = "observer"
[plugin.openai_exchange_grant]
endpoints = ["chat_completions"]
phases = ["request_received", "exchange_finished"]
metadata = true
deadline_ms = 100
max_body_bytes = 4096
max_queue_bytes = 8192
max_in_flight = 2
"#;
    let config = crate::parse_config_toml(text).unwrap();
    let encoded = crate::config_to_toml(&config).unwrap();
    let decoded = crate::parse_config_toml(&encoded).unwrap();
    assert_eq!(
        config.plugins[0].openai_exchange_grant,
        decoded.plugins[0].openai_exchange_grant
    );
    let invalid = format!("{text}headers = [\"Authorization\"]\n");
    let error = crate::parse_config_toml(&invalid).unwrap_err().to_string();
    assert!(error.contains("openai_exchange_grant"), "{error}");
    assert!(error.contains("sensitive"), "{error}");
}

#[test]
fn an_empty_operator_grant_is_kept_and_an_incomplete_one_is_refused() {
    let text = "version = 1\n[[plugin]]\nname = \"observer\"\n[plugin.openai_exchange_grant]\n";
    let config = crate::parse_config_toml(text).unwrap();
    let encoded = crate::config_to_toml(&config).unwrap();
    let decoded = crate::parse_config_toml(&encoded).unwrap();
    assert_eq!(
        decoded.plugins[0].openai_exchange_grant,
        Some(crate::OpenAiExchangeGrant::default())
    );
    for incomplete in ["endpoints = [\"responses\"]", "admission = true"] {
        let error = crate::parse_config_toml(&format!("{text}{incomplete}\n")).unwrap_err();
        assert!(error.to_string().contains("require endpoints and phases"));
    }
}
