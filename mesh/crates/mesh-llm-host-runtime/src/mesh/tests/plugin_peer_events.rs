//! What plugins hear about the peers a node refuses, and what a plugin that
//! stalls holds up.

use super::trust_reload::{
    announcement, assert_closes, certified_peer, joined_peer, list_unnoticed, node_allowing,
    revoke, wait_until_tracked,
};
use super::*;
use crate::plugin::proto::mesh_event::Kind;
use mesh_llm_plugin::{PluginMetadata, PluginRuntime, SimplePlugin};
use tokio::sync::{mpsc::UnboundedReceiver, watch};

/// The kind of a mesh event, and the peer it names.
type Event = (i32, String);

/// Gives `node` a plugin that hears which peers come and go. It takes nothing
/// after the first event for as long as it is `stalled`.
async fn listening_plugin(
    node: &Node,
    stalled: bool,
) -> Result<(watch::Sender<bool>, UnboundedReceiver<Event>)> {
    const NAME: &str = "listening";
    let (stalled, is_stalled) = watch::channel(stalled);
    let (telling, told) = tokio::sync::mpsc::unbounded_channel();
    let runner: crate::plugin::InProcessPluginRunner = Arc::new(move |stream| {
        let (telling, is_stalled) = (telling.clone(), is_stalled.clone());
        let manifest = mesh_llm_plugin::plugin_manifest![
            mesh_llm_plugin::mesh_event_peer_up(),
            mesh_llm_plugin::mesh_event_peer_down(),
        ];
        let info = mesh_llm_plugin::plugin_server_info(NAME, "0.0.0", NAME, NAME, None::<String>);
        let plugin =
            SimplePlugin::new(PluginMetadata::new(NAME, "0.0.0", info).with_manifest(manifest))
                .on_mesh_event(move |event, _| {
                    let _ = telling.send((event.kind, event.peer.unwrap_or_default().peer_id));
                    let mut is_stalled = is_stalled.clone();
                    Box::pin(async move {
                        let _ = is_stalled.wait_for(|stalled| !stalled).await;
                        Ok(())
                    })
                });
        Box::pin(PluginRuntime::run_with_stream(plugin, stream))
    });
    let manager = crate::plugin::PluginManager::start_with_in_process(
        &crate::plugin::ResolvedPlugins {
            externals: vec![crate::plugin::in_process_builtin_spec(NAME)],
            inactive: Vec::new(),
        },
        crate::plugin::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        tokio::sync::mpsc::channel(8).0,
        crate::plugin::InProcessPlugins::default().with(NAME, runner),
    )
    .await?;
    node.set_plugin_manager(manager).await;
    Ok((stalled, told))
}

/// The next event that names a peer, unless none comes.
async fn next_about_a_peer(told: &mut UnboundedReceiver<Event>) -> Option<Event> {
    tokio::time::timeout(std::time::Duration::from_secs(120), async {
        loop {
            let event = told.recv().await?;
            if !event.1.is_empty() {
                return Some(event);
            }
        }
    })
    .await
    .ok()?
}

fn up(peer: &Node) -> Option<Event> {
    Some((Kind::PeerUp as i32, endpoint_id_hex(peer.id())))
}

fn down(peer: &Node) -> Option<Event> {
    Some((Kind::PeerDown as i32, endpoint_id_hex(peer.id())))
}

#[tokio::test]
async fn plugins_hear_once_that_a_refused_peer_is_gone() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x77, 0x78);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let (_stalled, mut told) = listening_plugin(&node, false).await?;

    // Refused before it was ever listed.
    let stranger = certified_peer(&test_owner_keypair(0x79, 0x7a)).await?;
    let refused = announcement(&stranger).await;
    let admission = node.add_peer_after_direct_requirements_validated(
        stranger.id(),
        stranger.endpoint.addr(),
        &refused,
        Some(NODE_PROTOCOL_GENERATION),
    );
    assert!(!admission.await);

    let peer = joined_peer(&node, &owner).await?;
    assert_eq!(next_about_a_peer(&mut told).await, up(&peer));
    revoke(&node, &owner).await?;
    assert_eq!(next_about_a_peer(&mut told).await, down(&peer));

    wait_until_tracked(&node, peer.id(), false).await;
    node.handle_peer_death(peer.id()).await;
    // Events are sent from tasks of their own, which this one queues behind.
    let (last, sending) = (make_test_peer_info(node.id()), node.clone());
    tokio::spawn(async move {
        sending
            .emit_plugin_mesh_event(Kind::PeerUp, Some(&last), String::new())
            .await;
    });
    assert_eq!(next_about_a_peer(&mut told).await, up(&node));
    Ok(())
}

#[tokio::test]
async fn plugins_hear_of_peers_refused_for_what_is_announced_about_them() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x7b, 0x7c);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let direct = joined_peer(&node, &owner).await?;
    let (_stalled, mut told) = listening_plugin(&node, false).await?;
    assert_eq!(next_about_a_peer(&mut told).await, up(&direct));

    // Another peer describes this one, and later without its certificate.
    let transitive = certified_peer(&owner).await?;
    let mut mention = announcement(&transitive).await;
    for expected in [up(&transitive), down(&transitive)] {
        let mentioned = [
            (direct.endpoint.addr(), announcement(&direct).await),
            (transitive.endpoint.addr(), mention.clone()),
        ];
        node.apply_announced_peers(direct.id(), &mentioned, None, None, true)
            .await?;
        assert_eq!(next_about_a_peer(&mut told).await, expected);
        mention.owner_attestation = None;
    }

    let mut outdated = announcement(&direct).await;
    outdated.version = Some("0.1.0".into());
    let admission = node.add_peer_after_direct_requirements_validated(
        direct.id(),
        direct.endpoint.addr(),
        &outdated,
        Some(NODE_PROTOCOL_GENERATION),
    );
    assert!(!admission.await);
    assert_eq!(next_about_a_peer(&mut told).await, down(&direct));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stalled_plugin_holds_up_no_join_and_hears_of_a_revocation_later() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x7d, 0x7e);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let (stalled, mut told) = listening_plugin(&node, true).await?;
    // Until the queue to the plugin is full.
    while tokio::time::timeout(
        std::time::Duration::from_secs(1),
        node.emit_plugin_mesh_event(Kind::PeerUp, None, String::new()),
    )
    .await
    .is_ok()
    {}

    // It lists the peer it knows before itself.
    let (peer, known) = (certified_peer(&owner).await?, certified_peer(&owner).await?);
    list_unnoticed(&peer, &known).await;
    peer.join(&node.invite_token().await)
        .await
        .expect("the answer comes within the limit of the joining side");
    let connection = peer.state.lock().await.connections[&node.id()].clone();

    // Without a heartbeat only the watcher of the connection refuses the peer,
    // and it ends with the connection.
    let mut trust = node.trust_store.lock().await.clone();
    trust.revoke_owner(owner.owner_id(), None);
    node.replace_trust_store(trust).await;
    assert_closes(&connection).await;

    stalled.send(false)?;
    assert_eq!(next_about_a_peer(&mut told).await, up(&peer));
    assert_eq!(next_about_a_peer(&mut told).await, down(&peer));
    Ok(())
}
