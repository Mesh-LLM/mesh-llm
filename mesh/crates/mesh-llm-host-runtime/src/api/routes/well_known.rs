//! Plugin documents at the node's origin. A plugin that declares
//! `well_known.v1` has its buffered `GET /.well-known/<name>` binding served at
//! that path too, so a reader who knows only the origin can fetch it.

use super::super::{MeshApi, http::respond_error};
use super::plugins::respond_buffered_binding;
use crate::plugin::{PluginManager, proto, stapler};
use mesh_llm_plugin::host_capabilities::WELL_KNOWN;
use tokio::net::TcpStream;

pub(super) const PREFIX: &str = "/.well-known/";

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
    respond_buffered_binding(stream, &plugin_manager, &plugin, &operation, "{}").await
}

/// The plugins that serve `path`, each with the operation behind it.
async fn claimants(plugin_manager: &PluginManager, path: &str) -> Vec<(String, String)> {
    let name = path.strip_prefix(PREFIX).unwrap_or_default();
    if name.is_empty() || name.contains('/') {
        return Vec::new();
    }
    let mut claims = Vec::new();
    for summary in plugin_manager.list().await {
        // Asking for a manifest starts a stopped plugin: only ask claimants.
        if !summary.enabled || !summary.capabilities.iter().any(|c| c == WELL_KNOWN) {
            continue;
        }
        let Ok(Some(manifest)) = plugin_manager.manifest(&summary.name).await else {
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

    struct Bridge;
    impl crate::plugin::PluginRpcBridge for Bridge {
        fn handle_request(
            &self,
            _plugin: String,
            _method: String,
            _params: String,
        ) -> crate::plugin::BridgeFuture<Result<crate::plugin::RpcResult, proto::ErrorResponse>>
        {
            Box::pin(async {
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
        let names: Vec<&str> = plugins.iter().map(|(name, _)| *name).collect();
        let manager = PluginManager::for_test_bridge(&names, Arc::new(Bridge));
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
        for path in ["/.well-known/evidence-manifest", "/.well-known/doc.json"] {
            let plugin = manifest(WELL_KNOWN, proto::HttpMethod::Get, path);
            let response = get(&[("capsules", plugin)], path).await;
            assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
            assert!(response.contains("application/json"), "{response}");
            assert!(response.ends_with(DOCUMENT), "{response}");
        }
    }

    #[tokio::test]
    async fn only_one_declared_get_claim_is_served() {
        use proto::HttpMethod::{Get, Post};
        let path = "/.well-known/doc";
        let good = manifest(WELL_KNOWN, Get, path);
        let mut streamed = good.clone();
        streamed.http_bindings[0].response_body_mode = proto::HttpBodyMode::Streamed as i32;
        for (plugins, asked) in [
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
