//! The operations a running node publishes for one plugin, for
//! `mesh-llm plugins info <name>`.

use mesh_llm_system::local_http::local_http_client_builder;
use std::io::Write;

#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize)]
pub struct PluginOperation {
    pub name: String,
    #[serde(default)]
    pub description: String,
}

/// The operations `plugin` publishes on the node whose console listens on
/// `port`; empty when no node answers or it does not know the plugin, so
/// `plugins info` keeps working offline.
pub async fn fetch_plugin_operations(port: u16, plugin: &str) -> Vec<PluginOperation> {
    request_operations(port, plugin).await.unwrap_or_default()
}

async fn request_operations(port: u16, plugin: &str) -> reqwest::Result<Vec<PluginOperation>> {
    local_http_client_builder()
        // Windows retries a refused loopback connection for about 2 s, which
        // would be paid on every `plugins info` with no node running.
        .connect_timeout(std::time::Duration::from_millis(300))
        .timeout(std::time::Duration::from_secs(2))
        .build()?
        .get(format!(
            "http://127.0.0.1:{port}/api/plugins/{plugin}/tools"
        ))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
}

/// Print the running node's operations for `plugin`, if it has any.
pub async fn print_plugin_operations(port: u16, plugin: &str) -> anyhow::Result<()> {
    let operations = fetch_plugin_operations(port, plugin).await;
    let mut out = mesh_llm_events::console_out();
    for line in operation_lines(&operations) {
        writeln!(out, "{line}")?;
    }
    Ok(())
}

/// One `operation\t<name>\t<description>` row per operation.
pub fn operation_lines(operations: &[PluginOperation]) -> Vec<String> {
    operations
        .iter()
        .map(|operation| {
            format!(
                "operation\t{}\t{}",
                printable(&operation.name),
                printable(operation.description.lines().next().unwrap_or_default())
            )
        })
        .collect()
}

/// Plugin-supplied text goes to a terminal: drop its control characters.
pub(crate) fn printable(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local_node_fixture::serve_once;

    #[tokio::test]
    async fn operations_come_from_the_running_node() {
        let (port, request) = serve_once(
            200,
            r#"[{"name":"balance","description":"Show the wallet balance.","input_schema_json":"{}"}]"#,
        )
        .await;

        let operations = fetch_plugin_operations(port, "wallet").await;

        assert_eq!(
            operation_lines(&operations),
            vec!["operation\tbalance\tShow the wallet balance."]
        );
        assert!(
            request
                .await
                .expect("fixture task")
                .starts_with("GET /api/plugins/wallet/tools ")
        );
    }

    #[tokio::test]
    async fn no_node_or_a_refusal_adds_nothing() {
        let closed = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = closed.local_addr().expect("address").port();
        drop(closed);
        assert!(fetch_plugin_operations(port, "wallet").await.is_empty());

        let (port, request) = serve_once(404, r#"{"error":"unknown plugin"}"#).await;
        assert!(fetch_plugin_operations(port, "wallet").await.is_empty());
        request.await.expect("fixture task");
    }

    #[test]
    fn rows_keep_the_first_line_without_control_characters() {
        let operations = [PluginOperation {
            name: "pay\u{1b}[31m".into(),
            description: "First\u{7}line.\nSecond line.".into(),
        }];

        assert_eq!(
            operation_lines(&operations),
            vec!["operation\tpay[31m\tFirstline."]
        );
    }
}
