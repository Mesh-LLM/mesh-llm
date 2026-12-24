//! What plugins hear about the peers a node refuses, and what a plugin that
//! stalls holds up.

use super::trust_reload::{
    announcement, assert_closes, certified_peer, joined_peer, list_unnoticed, node_allowing,
    revoke, wait_until_tracked,
};
use super::*;
use crate::mesh::pre_admission::MAX_SMALL_MESSAGE_BYTES;
use crate::plugin::proto::mesh_event::Kind;
use mesh_llm_plugin::{PluginMetadata, PluginRuntime, SimplePlugin};
use tokio::sync::{Notify, mpsc::UnboundedReceiver, watch};

/// The kind of a mesh event, and the peer it names.
type Event = (i32, String);

/// A process of the plugin started, which knows of no peers yet.
const STARTED: i32 = -1;

/// Gives `node` a plugin that hears which peers come and go. It takes nothing
/// after the first event for as long as it is `stalled`.
async fn listening_plugin(
    node: &Node,
    stalled: bool,
) -> Result<(watch::Sender<bool>, UnboundedReceiver<Event>)> {
    let (stalled, told, _) = listening_plugin_that_can_exit(node, stalled).await?;
    Ok((stalled, told))
}

async fn listening_plugin_that_can_exit(
    node: &Node,
    stalled: bool,
) -> Result<(watch::Sender<bool>, UnboundedReceiver<Event>, Arc<Notify>)> {
    let hears = mesh_llm_plugin::plugin_manifest![
        mesh_llm_plugin::mesh_event_peer_up(),
        mesh_llm_plugin::mesh_event_peer_down(),
    ];
    plugin_that_hears(node, stalled, hears).await
}

async fn plugin_that_hears(
    node: &Node,
    stalled: bool,
    manifest: crate::plugin::proto::PluginManifest,
) -> Result<(watch::Sender<bool>, UnboundedReceiver<Event>, Arc<Notify>)> {
    const NAME: &str = "listening";
    let (stalled, is_stalled) = watch::channel(stalled);
    let (telling, told) = tokio::sync::mpsc::unbounded_channel();
    let exit = Arc::new(Notify::new());
    let exits = exit.clone();
    let runner: crate::plugin::InProcessPluginRunner = Arc::new(move |stream| {
        let (telling, is_stalled) = (telling.clone(), is_stalled.clone());
        let _ = telling.send((STARTED, String::new()));
        let manifest = manifest.clone();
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
        let exits = exits.clone();
        Box::pin(async move {
            tokio::select! {
                ended = PluginRuntime::run_with_stream(plugin, stream) => ended,
                () = exits.notified() => Ok(()),
            }
        })
    });
    let (mesh_tx, mesh_rx) = tokio::sync::mpsc::channel(8);
    let manager = crate::plugin::PluginManager::start_with_in_process(
        &crate::plugin::ResolvedPlugins {
            externals: vec![crate::plugin::in_process_builtin_spec(NAME)],
            inactive: Vec::new(),
        },
        crate::plugin::PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
        crate::plugin::InProcessPlugins::default().with(NAME, runner),
    )
    .await?;
    node.set_plugin_manager(manager).await;
    node.start_plugin_channel_forwarder(mesh_rx);
    Ok((stalled, told, exit))
}

/// Sends events until the stalled plugin of `node` has room for no more.
async fn fill_the_way_to_the_plugin(node: &Node) {
    let manager = node.plugin_manager().await.unwrap();
    let event = node
        .build_mesh_event(Kind::PeerDown, None, String::new())
        .await;
    while tokio::time::timeout(
        std::time::Duration::from_secs(1),
        manager.broadcast_mesh_event(event.clone()),
    )
    .await
    .is_ok()
    {}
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
    fill_the_way_to_the_plugin(&node).await;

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
    assert_eq!(next_about_a_peer(&mut told).await, up(&known));
    assert_eq!(next_about_a_peer(&mut told).await, up(&peer));
    assert_eq!(next_about_a_peer(&mut told).await, down(&peer));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stalled_plugin_does_not_take_the_room_for_new_peers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x7f, 0x80);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peers = [
        certified_peer(&owner).await?,
        certified_peer(&owner).await?,
        certified_peer(&owner).await?,
    ];
    let (stalled, mut told) = listening_plugin(&node, true).await?;
    fill_the_way_to_the_plugin(&node).await;

    for peer in &peers {
        peer.join(&node.invite_token().await).await?;
        // Together these take all the room there is for small messages.
        let mut room = Vec::new();
        for _ in 0..32 {
            let claim = node
                .unadmitted_decodes
                .claim(MAX_SMALL_MESSAGE_BYTES, false);
            room.push(claim.await.expect("the message of the new peer is gone"));
        }
    }

    stalled.send(false)?;
    for peer in &peers {
        assert_eq!(next_about_a_peer(&mut told).await, up(peer));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plugin_that_missed_events_still_learns_who_is_there() -> Result<()> {
    a_plugin_misses_events(false).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plugin_that_missed_events_and_exits_still_learns_who_is_there() -> Result<()> {
    a_plugin_misses_events(true).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plugin_that_only_hears_of_changes_still_learns_the_missed_ones() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let hears = mesh_llm_plugin::plugin_manifest![
        mesh_llm_plugin::mesh_event_peer_updated(),
        mesh_llm_plugin::mesh_event_peer_down(),
    ];
    let (stalled, mut told, _) = plugin_that_hears(&node, true, hears).await?;
    fill_the_way_to_the_plugin(&node).await;

    let peer = make_test_peer_info(make_test_endpoint_id(0x83));
    node.state.lock().await.peers.insert(peer.id, peer.clone());
    // Far more than the node keeps for a plugin. None names the peer.
    for _ in 0..1000 {
        node.emit_plugin_mesh_event(Kind::PeerUpdated, None, String::new())
            .await;
    }
    stalled.send(false)?;
    let updated = (Kind::PeerUpdated as i32, endpoint_id_hex(peer.id));
    assert_eq!(next_about_a_peer(&mut told).await, Some(updated));
    Ok(())
}

async fn a_plugin_misses_events(exits: bool) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x81, 0x82);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let (passing, comes) = (certified_peer(&owner).await?, certified_peer(&owner).await?);
    // The plugin hears of one peer when it's installed, and of one that joins.
    let gone = joined_peer(&node, &owner).await?;
    let (stalled, mut told, exit) = listening_plugin_that_can_exit(&node, false).await?;
    assert_eq!(next_about_a_peer(&mut told).await, up(&gone));
    let stays = joined_peer(&node, &owner).await?;
    assert_eq!(next_about_a_peer(&mut told).await, up(&stays));

    stalled.send(true)?;
    fill_the_way_to_the_plugin(&node).await;
    let meanwhile = async {
        // This is on its way to the plugin when the others are dropped.
        passing.join(&node.invite_token().await).await?;
        wait_for_peer(&node, passing.id()).await;
        node.handle_peer_death(passing.id()).await;
        node.handle_peer_death(gone.id()).await;
        // Far more than the node keeps for a plugin.
        for _ in 0..1000 {
            node.emit_plugin_mesh_event(Kind::PeerUpdated, None, String::new())
                .await;
        }
        comes.join(&node.invite_token().await).await?;
        wait_for_peer(&node, comes.id()).await;
        anyhow::Ok(())
    };
    // The health check gives up on a stalled plugin after 30 seconds, and lets
    // everything go on that waits for it.
    tokio::time::timeout(std::time::Duration::from_secs(25), meanwhile)
        .await
        .expect("nothing waits for the plugin")?;
    if exits {
        exit.notify_one();
    }
    stalled.send(false)?;

    let id = |peer: &Node| endpoint_id_hex(peer.id());
    let mut there = HashSet::from([id(&stays), id(&comes)]);
    let mut listed = HashSet::from([id(&gone), id(&stays)]);
    while listed != there {
        hear(&mut told, &mut listed).await;
    }
    // Nothing that was still on its way brings back a peer that is gone.
    let last = joined_peer(&node, &owner).await?;
    there.insert(id(&last));
    while !listed.contains(&id(&last)) {
        hear(&mut told, &mut listed).await;
    }
    assert_eq!(listed, there);
    Ok(())
}

/// Notes in `listed` what the plugin hears next.
async fn hear(told: &mut UnboundedReceiver<Event>, listed: &mut HashSet<String>) {
    let (kind, peer) = tokio::time::timeout(std::time::Duration::from_secs(120), told.recv())
        .await
        .expect("the plugin hears more")
        .expect("the plugin runs");
    if kind == STARTED {
        listed.clear();
    } else if kind == Kind::PeerDown as i32 {
        listed.remove(&peer);
    } else if !peer.is_empty() {
        listed.insert(peer);
    }
}
