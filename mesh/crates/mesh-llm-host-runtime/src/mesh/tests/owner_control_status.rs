#[tokio::test]
async fn owner_control_returns_verified_node_status_and_watch_updates() -> Result<()> {
    use mesh_client::{
        ClientBuilder, ControlPlaneBootstrapOptions, ControlPlaneConnection, InviteToken,
    };
    use std::str::FromStr;

    let owner = test_owner_keypair(0xa1, 0xa2);
    let directory = tempfile::tempdir()?;
    let (server, _, _) = start_owner_control_test_server(&owner, directory.path()).await?;
    let plugins = crate::plugin::PluginManager::for_test_summaries(Vec::new());
    plugins
        .set_test_inference_endpoints(vec![crate::plugin::InferenceEndpointRoute {
            plugin_name: "serving-plugin".into(),
            endpoint_id: "inference".into(),
            protocol: None,
            address: "http://127.0.0.1:1".into(),
            observe_local_inference: false,
            models: vec!["native".into(), "plugin-only".into()],
        }])
        .await;
    server.set_plugin_manager(plugins).await;
    server.set_serving_models(vec!["native".into()]).await;
    let endpoint_token = server
        .control_endpoint()
        .await
        .expect("owner-control endpoint");
    let client = ClientBuilder::new(
        owner.clone(),
        InviteToken::from_str("mesh-test:owner-control-status")
            .map_err(|error| anyhow::anyhow!(error))?,
    )
    .build()?;
    let ControlPlaneConnection::OwnerControl(control) = client
        .connect_control_plane(
            ControlPlaneBootstrapOptions::new().with_control_endpoint(endpoint_token),
        )
        .await?;

    let status = control.get_status().await?;
    assert_eq!(status.node_id.as_slice(), server.id().as_bytes());
    assert_eq!(
        status.ownership.expect("responder certificate").owner_id,
        owner.owner_id()
    );
    assert!(status.host.is_some());
    assert!(status.process_start_unix_ms <= status.observed_at_unix_ms);
    assert_eq!(
        status.runtime.expect("runtime summary").serving_models,
        ["native", "plugin-only"]
    );

    let mut watch = control.watch_status(1).await?;
    let first = tokio::time::timeout(std::time::Duration::from_secs(8), watch.next()).await??;
    let second = tokio::time::timeout(std::time::Duration::from_secs(8), watch.next()).await??;
    assert_eq!(first.node_id, second.node_id);
    assert_eq!(second.interval_ms, 2_000);
    assert_eq!(second.sequence, first.sequence + 1);
    assert_eq!(
        second.runtime.expect("watch runtime summary").serving_models,
        ["native", "plugin-only"]
    );

    watch.close().await;
    control.close().await;
    server.shutdown_control_listener().await;
    Ok(())
}
