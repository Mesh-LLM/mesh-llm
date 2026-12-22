//! The status snapshots plugins publish to a running node (`plugins` in
//! `GET /api/status`), for `mesh-llm status`.

use crate::plugin_operations::printable;
use serde_json::{Map, Value};

/// The `plugins` object of the node's `GET /api/status`; empty when the node
/// sends none or the request fails, which leaves `status` as it was.
pub async fn fetch_plugin_status(client: &reqwest::Client, port: u16) -> Map<String, Value> {
    match request_status(client, port).await {
        Ok(mut status) => match status.get_mut("plugins").map(Value::take) {
            Some(Value::Object(plugins)) => plugins,
            _ => Map::new(),
        },
        Err(_) => Map::new(),
    }
}

async fn request_status(client: &reqwest::Client, port: u16) -> reqwest::Result<Value> {
    client
        .get(format!("http://127.0.0.1:{port}/api/status"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
}

/// The human `status` section: each plugin, its freshness state, then the
/// top-level keys of the data it published. Nothing when there are none.
pub fn plugin_status_lines(plugins: &Map<String, Value>) -> Vec<String> {
    if plugins.is_empty() {
        return Vec::new();
    }
    let mut lines = vec!["🔌 Plugins".to_string(), String::new()];
    for (name, snapshot) in plugins {
        let state = snapshot["state"].as_str().unwrap_or("unknown");
        lines.push(format!("{} ({})", printable(name), printable(state)));
        for (key, value) in snapshot["data"].as_object().into_iter().flatten() {
            lines.push(format!(
                "  {}: {}",
                printable(key),
                printable(&value.to_string())
            ));
        }
    }
    lines
}

/// Add the snapshots to the `status --json` payload, leaving its other keys
/// alone.
pub fn add_plugin_status(payload: &mut Value, plugins: Map<String, Value>) {
    if !plugins.is_empty() {
        payload["plugins"] = Value::Object(plugins);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local_node_fixture::serve_once;
    use mesh_llm_system::local_http::local_http_client_builder;
    use serde_json::json;

    fn client() -> reqwest::Client {
        local_http_client_builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .expect("local client")
    }

    fn plugins() -> Map<String, Value> {
        let Value::Object(plugins) = json!({
            "wallet": {
                "schema_version": 1,
                "state": "stale",
                "received_at_unix_ms": 1,
                "fresh_until_unix_ms": 2,
                "data": {"balance_msat": 100, "note": "a\nb\u{9b}c"}
            }
        }) else {
            unreachable!("object literal")
        };
        plugins
    }

    #[tokio::test]
    async fn snapshots_come_from_api_status() {
        let body = json!({"node_id": "n", "plugins": plugins()}).to_string();
        let (port, request) = serve_once(200, &body).await;

        let fetched = fetch_plugin_status(&client(), port).await;

        assert_eq!(fetched, plugins());
        assert!(
            request
                .await
                .expect("fixture task")
                .starts_with("GET /api/status ")
        );
    }

    #[tokio::test]
    async fn a_node_without_plugins_or_status_gives_none() {
        let (port, request) = serve_once(200, r#"{"node_id":"n"}"#).await;
        assert!(fetch_plugin_status(&client(), port).await.is_empty());
        request.await.expect("fixture task");

        let (port, request) = serve_once(500, "boom").await;
        assert!(fetch_plugin_status(&client(), port).await.is_empty());
        request.await.expect("fixture task");
    }

    #[test]
    fn lines_show_each_snapshot_with_its_state() {
        assert_eq!(
            plugin_status_lines(&plugins()),
            vec![
                "🔌 Plugins",
                "",
                "wallet (stale)",
                "  balance_msat: 100",
                "  note: \"a\\nbc\"",
            ]
        );
        assert!(plugin_status_lines(&Map::new()).is_empty());
    }

    #[test]
    fn json_only_gains_a_plugins_key() {
        let mut payload = json!({"runtime": {}, "processes": {}});
        add_plugin_status(&mut payload, Map::new());
        assert_eq!(payload, json!({"runtime": {}, "processes": {}}));

        add_plugin_status(&mut payload, plugins());
        assert_eq!(
            payload,
            json!({"runtime": {}, "processes": {}, "plugins": plugins()})
        );
    }
}
