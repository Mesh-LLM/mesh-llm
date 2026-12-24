//! Plugin documents at the node's origin. A plugin that declares
//! `well_known.v1` has its buffered `GET /.well-known/<name>` binding served at
//! that path too, so a reader who knows only the origin can fetch it.

use super::super::{
    MeshApi,
    http::{respond_bytes, respond_error},
};
use crate::plugin::{PluginManager, proto, stapler};
use mesh_llm_plugin::host_capabilities::WELL_KNOWN;
use std::time::Duration;
use tokio::net::TcpStream;

pub(super) const PREFIX: &str = "/.well-known/";

/// The longest a reader waits, whatever timeout the operation declares.
const DEADLINE: Duration = Duration::from_secs(if cfg!(test) { 2 } else { 30 });

pub(super) async fn handle(
    stream: &mut TcpStream,
    state: &MeshApi,
    path_only: &str,
) -> anyhow::Result<()> {
    let plugin_manager = state.inner.lock().await.plugin_manager.clone();
    let mut claims = claimants(&plugin_manager, path_only).await;
    if claims.len() > 1 {
        let plugins: Vec<&str> = claims.iter().map(|(plugin, _)| plugin.as_str()).collect();
        tracing::warn!(path = path_only, ?plugins, "Two plugins claim one path");
        claims.clear();
    }
    let Some((plugin, operation)) = claims.pop() else {
        return respond_error(stream, 404, "Not found").await;
    };
    serve(stream, &plugin_manager, &plugin, &operation, path_only).await
}

/// This path may be public: a failure's detail goes to the log only.
async fn serve(
    stream: &mut TcpStream,
    plugin_manager: &PluginManager,
    plugin: &str,
    operation: &str,
    path: &str,
) -> anyhow::Result<()> {
    match fetch(plugin_manager, plugin, operation, path).await {
        Ok(document) => {
            respond_bytes(stream, 200, "OK", "application/json", document.as_bytes()).await
        }
        Err(None) => respond_error(stream, 404, "Not found").await,
        Err(Some(failure)) => {
            tracing::warn!(%plugin, path, %failure, "Plugin document unavailable");
            respond_error(stream, 502, "Document unavailable").await
        }
    }
}

/// The JSON the claiming process answers with. An error says why there is
/// none, or is `None` when the path is no longer claimed that way.
async fn fetch(
    plugin_manager: &PluginManager,
    plugin: &str,
    operation: &str,
    path: &str,
) -> Result<String, Option<String>> {
    let generation = plugin_manager.running_generation(plugin).await;
    let generation = generation.ok_or_else(|| {
        Some("not running, or its process is not the one the host launched".to_string())
    })?;
    // Read the claim again now that the process to ask is fixed: a restarted
    // plugin may not publish what the one before it did.
    let claim = (plugin.to_string(), operation.to_string());
    if claimants(plugin_manager, path).await != [claim] {
        return Err(None);
    }
    let manifest = plugin_manager.manifest_snapshot(plugin).await;
    let deadline = tokio::time::Instant::now() + patience(manifest.as_ref(), operation);
    let result = plugin_manager
        .invoke_generation(plugin, generation, operation, deadline)
        .await?;
    if result.is_error || !is_json(&result.content_json) {
        return Err(Some(result.content_json));
    }
    Ok(result.content_json)
}

/// The operation's declared timeout when it is shorter than [`DEADLINE`].
/// Zero declares none.
fn patience(manifest: Option<&proto::PluginManifest>, operation: &str) -> Duration {
    manifest
        .and_then(|manifest| manifest.operations.iter().find(|o| o.name == operation))
        .and_then(|declared| declared.timeout_secs)
        .filter(|secs| *secs > 0)
        .map_or(DEADLINE, |secs| {
            DEADLINE.min(Duration::from_secs(secs.into()))
        })
}

fn is_json(content: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(content).is_ok()
}

/// The plugins that serve `path`, each with the operation behind it.
async fn claimants(plugin_manager: &PluginManager, path: &str) -> Vec<(String, String)> {
    let name = path.strip_prefix(PREFIX).unwrap_or_default();
    if name.is_empty() || name.contains('/') {
        return Vec::new();
    }
    let mut claims = Vec::new();
    for summary in plugin_manager.list().await {
        // The cached manifest: a lookup by anyone must not start a plugin.
        if !summary.enabled {
            continue;
        }
        let Some(manifest) = plugin_manager.manifest_snapshot(&summary.name).await else {
            continue;
        };
        if let Some(operation) = claimed_operation(&manifest, path) {
            claims.push((summary.name, operation));
        }
    }
    claims
}

fn claimed_operation(manifest: &proto::PluginManifest, path: &str) -> Option<String> {
    if !manifest.capabilities.iter().any(|c| c == WELL_KNOWN) {
        return None;
    }
    manifest.http_bindings.iter().find_map(|binding| {
        let buffered = |mode: i32| mode != proto::HttpBodyMode::Streamed as i32;
        (binding.method == proto::HttpMethod::Get as i32
            && stapler::normalize_route_path(&binding.path) == path
            && buffered(binding.request_body_mode)
            && buffered(binding.response_body_mode))
        .then(|| binding.operation_name.clone())
        .flatten()
    })
}

#[cfg(test)]
mod tests {
    use super::super::plugins::tests as plugins_tests;
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Answers with keys out of order, to show the bytes are not rewritten.
    const DOCUMENT: &str = r#"{"z":1,"a":2}"#;

    /// A failure message that means "never answer".
    const HANG: &str = "hang";

    /// Serves the document, or fails with `Some` detail.
    struct Bridge(Option<&'static str>);
    impl crate::plugin::PluginRpcBridge for Bridge {
        fn handle_request(
            &self,
            _plugin: String,
            _method: String,
            _params: String,
        ) -> crate::plugin::BridgeFuture<Result<crate::plugin::RpcResult, proto::ErrorResponse>>
        {
            let failure = self.0;
            Box::pin(async move {
                if failure == Some(HANG) {
                    std::future::pending::<()>().await;
                }
                if let Some(message) = failure {
                    return Err(proto::ErrorResponse {
                        code: rmcp::model::ErrorCode::INTERNAL_ERROR.0,
                        message: message.into(),
                        data_json: String::new(),
                    });
                }
                let content = rmcp::model::ContentBlock::text(DOCUMENT);
                let result = rmcp::model::CallToolResult::success(vec![content]);
                Ok(crate::plugin::RpcResult {
                    result_json: serde_json::to_string(&result).unwrap(),
                })
            })
        }

        fn handle_notification(
            &self,
            _plugin: String,
            _method: String,
            _params: String,
        ) -> crate::plugin::BridgeFuture<()> {
            Box::pin(async {})
        }
    }

    fn manifest(capability: &str, method: proto::HttpMethod, path: &str) -> proto::PluginManifest {
        proto::PluginManifest {
            capabilities: vec![capability.into()],
            http_bindings: vec![proto::HttpBindingManifest {
                binding_id: "doc".into(),
                method: method as i32,
                path: path.into(),
                operation_name: Some("doc".into()),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    async fn get(plugins: &[(&str, proto::PluginManifest)], path: &str) -> String {
        get_from(Bridge(None), plugins, path).await
    }

    async fn get_from(
        bridge: Bridge,
        plugins: &[(&str, proto::PluginManifest)],
        path: &str,
    ) -> String {
        let names: Vec<&str> = plugins.iter().map(|(name, _)| *name).collect();
        let manager = PluginManager::for_test_bridge(&names, Arc::new(bridge));
        let manifests = plugins.iter().map(|(n, m)| (n.to_string(), m.clone()));
        manager
            .set_test_manifests(manifests.collect::<BTreeMap<_, _>>())
            .await;
        let state = plugins_tests::build_test_api_with_plugin_manager(manager).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (client, server) = tokio::join!(TcpStream::connect(address), listener.accept());
        let (mut client, server) = (client.unwrap(), server.unwrap().0);
        let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        client.write_all(request.as_bytes()).await.unwrap();
        // Through the listener's own dispatch, console routes included.
        crate::api::server::handle_request(server, &state)
            .await
            .unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).await.unwrap();
        response
    }

    #[tokio::test]
    async fn a_declared_document_is_served_as_the_plugin_wrote_it() {
        // A `.json` name must not be taken for a console asset.
        for path in ["/.well-known/doc", "/.well-known/doc.json"] {
            let plugin = manifest(WELL_KNOWN, proto::HttpMethod::Get, path);
            let response = get(&[("a", plugin)], path).await;
            assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
            assert!(response.contains("application/json"), "{response}");
            assert!(response.ends_with(DOCUMENT), "{response}");
        }
    }

    #[tokio::test]
    async fn a_failure_keeps_its_detail_off_the_response() {
        let path = "/.well-known/doc";
        let plugin = manifest(WELL_KNOWN, proto::HttpMethod::Get, path);
        let bridge = Bridge(Some("cannot open /private/store"));
        let response = get_from(bridge, &[("a", plugin)], path).await;
        assert!(response.starts_with("HTTP/1.1 502"), "{response}");
        assert!(response.contains("Document unavailable"), "{response}");
        assert!(!response.contains("/private/store"), "{response}");
    }

    #[tokio::test]
    async fn a_plugin_that_never_answers_does_not_hold_the_reader() {
        let path = "/.well-known/doc";
        let plugin = manifest(WELL_KNOWN, proto::HttpMethod::Get, path);
        let response = get_from(Bridge(Some(HANG)), &[("a", plugin)], path).await;
        assert!(response.starts_with("HTTP/1.1 502"), "{response}");
    }

    #[tokio::test]
    async fn nothing_is_asked_once_the_path_is_no_longer_claimed_that_way() {
        use proto::HttpMethod::Get;
        let path = "/.well-known/doc";
        let good = manifest(WELL_KNOWN, Get, path);
        // What the second look sees: a replacement that does not publish, or a
        // second claimant that has come up.
        for plugins in [
            vec![("a", manifest("other.v1", Get, path))],
            vec![("a", good.clone()), ("b", good.clone())],
        ] {
            let names: Vec<&str> = plugins.iter().map(|(name, _)| *name).collect();
            let manager = PluginManager::for_test_bridge(&names, Arc::new(Bridge(Some(HANG))));
            let manifests = plugins.iter().map(|(n, m)| (n.to_string(), m.clone()));
            manager
                .set_test_manifests(manifests.collect::<BTreeMap<_, _>>())
                .await;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let (client, server) = tokio::join!(TcpStream::connect(address), listener.accept());
            let (mut client, mut server) = (client.unwrap(), server.unwrap().0);
            serve(&mut server, &manager, "a", "doc", path)
                .await
                .unwrap();
            drop(server);
            let mut response = String::new();
            client.read_to_string(&mut response).await.unwrap();
            assert!(response.starts_with("HTTP/1.1 404"), "{response}");
        }
    }

    #[test]
    fn a_shorter_declared_timeout_is_kept_and_no_declaration_is_bounded() {
        for (declared, expected) in [
            (Some(1), Duration::from_secs(1)),
            (Some(600), DEADLINE),
            (Some(0), DEADLINE),
            (None, DEADLINE),
        ] {
            let manifest = proto::PluginManifest {
                operations: vec![proto::OperationManifest {
                    name: "doc".into(),
                    timeout_secs: declared,
                    ..Default::default()
                }],
                ..Default::default()
            };
            assert_eq!(patience(Some(&manifest), "doc"), expected);
        }
    }

    #[tokio::test]
    async fn only_one_declared_get_claim_is_served() {
        use proto::HttpMethod::{Get, Post};
        let path = "/.well-known/doc";
        let good = manifest(WELL_KNOWN, Get, path);
        let mut streamed = good.clone();
        streamed.http_bindings[0].response_body_mode = proto::HttpBodyMode::Streamed as i32;
        let mut streamed_in = good.clone();
        streamed_in.http_bindings[0].request_body_mode = proto::HttpBodyMode::Streamed as i32;
        for (plugins, asked) in [
            (vec![("a", streamed_in)], path),
            (vec![("a", streamed)], path),
            (vec![], path),
            (vec![("a", manifest("other.v1", Get, path))], path),
            (vec![("a", manifest(WELL_KNOWN, Post, path))], path),
            (vec![("a", good.clone()), ("b", good.clone())], path),
            (vec![("a", good.clone())], "/.well-known/other"),
            (
                vec![("a", manifest(WELL_KNOWN, Get, "/.well-known/x/y"))],
                "/.well-known/x/y",
            ),
        ] {
            let response = get(&plugins, asked).await;
            assert!(response.starts_with("HTTP/1.1 404"), "{asked}: {response}");
        }
    }
}
