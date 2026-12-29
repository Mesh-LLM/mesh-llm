use super::*;
use crate::mesh::{Node, NodeRole};
use std::time::Duration;

#[test]
fn only_a_split_waits_for_every_attempt() {
    let mut options = RuntimeOptions::default();
    assert_eq!(configured_join_wait(&options), CONFIGURED_JOIN_WAIT);
    options.split = true;
    assert_eq!(configured_join_wait(&options), Duration::MAX);
}

async fn join(node: &Node, token: String, wait: Duration) -> Option<RunAutoJoinOutcome> {
    let attempts = vec![(token, None)];
    let join = join_configured_mesh(node, attempts, false, wait);
    tokio::time::timeout(Duration::from_secs(10), join)
        .await
        .expect("the start should not wait for the whole join")
}

#[tokio::test]
async fn a_mesh_that_answers_is_joined_before_the_start_goes_on() -> Result<()> {
    let (host, node) = nodes().await?;
    switch_on(&host);

    let outcome = join(&node, host.invite_token().await, Duration::from_secs(9)).await;
    assert!(outcome.is_some_and(|outcome| outcome.joined));
    assert!(sees(&node, &host).await);
    Ok(())
}

#[tokio::test]
async fn a_mesh_that_answers_late_is_joined_in_the_background() -> Result<()> {
    let (host, node) = nodes().await?;

    // Nothing answers yet: to `node`, this is a computer that is off.
    let outcome = join(&node, host.invite_token().await, Duration::from_millis(100)).await;
    assert!(outcome.is_none());
    assert!(!sees(&node, &host).await);

    switch_on(&host);
    tokio::time::timeout(Duration::from_secs(60), async {
        while !sees(&node, &host).await {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the join should go on after the wait");
    Ok(())
}

fn switch_on(host: &Node) {
    host.start_accepting();
    let host = host.clone();
    tokio::spawn(async move { host.accept_loop().await });
}

async fn nodes() -> Result<(Node, Node)> {
    let host = Node::new_for_tests(NodeRole::Worker).await?;
    let node = Node::new_for_tests(NodeRole::Worker).await?;
    host.set_mesh_id("configured-join-test".to_string()).await;
    Ok((host, node))
}

async fn sees(node: &Node, other: &Node) -> bool {
    node.peers().await.iter().any(|peer| peer.id == other.id())
}
