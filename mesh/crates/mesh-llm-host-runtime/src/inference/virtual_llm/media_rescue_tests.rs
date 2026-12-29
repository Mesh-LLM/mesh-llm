//! A hook sends media to a peer only for a model known not to read it.

use crate::inference::{consult, skippy::MeshAutoHookPolicy};
use crate::mesh::{Node, NodeRole, ServedModelDescriptor, ServedModelIdentity};
use crate::models::{CapabilityLevel, ModelCapabilities};
use serde_json::{Value, json};
use skippy_inference_api::{
    InferenceHookPolicy, apply_chat_hook_outcome, chat::ChatCompletionRequest,
    generation::GenerationRequest,
};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const LOCAL_MODEL: &str = "local-model";
const PEER_MODEL: &str = "peer-model";
const IMAGE_URL: &str = "data:image/png;base64,aW1hZ2U=";
const AUDIO_URL: &str = "data:audio/wav;base64,YXVkaW8=";
const PEER_ANSWER: &str = "a cat on a mat";

fn vision_only() -> ModelCapabilities {
    ModelCapabilities {
        vision: CapabilityLevel::Supported,
        ..Default::default()
    }
}

fn audio_only() -> ModelCapabilities {
    ModelCapabilities {
        audio: CapabilityLevel::Supported,
        ..Default::default()
    }
}

fn image() -> Value {
    json!({"type": "image_url", "image_url": {"url": IMAGE_URL}})
}

fn audio() -> Value {
    json!({"type": "input_audio", "input_audio": {"url": AUDIO_URL}})
}

/// Advertise `model` on `node`; `None` leaves its capabilities unknown.
async fn serve(node: &Node, model: &str, capabilities: Option<ModelCapabilities>) {
    node.set_serving_models(vec![model.into()]).await;
    node.set_hosted_models(vec![model.into()]).await;
    node.upsert_served_model_descriptor(ServedModelDescriptor {
        identity: ServedModelIdentity {
            model_name: model.into(),
            is_primary: true,
            ..Default::default()
        },
        capabilities_known: capabilities.is_some(),
        capabilities: capabilities.unwrap_or_default(),
        ..Default::default()
    })
    .await;
}

/// A peer that reads images and audio, and the requests it was sent.
async fn answering_peer() -> (Node, Arc<Mutex<Vec<String>>>) {
    let mut peer = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    let (tunnel_tx, mut tunnels) = tokio::sync::mpsc::channel(8);
    peer.tunnel_http_tx = tunnel_tx;
    let both = ModelCapabilities {
        audio: CapabilityLevel::Supported,
        ..vision_only()
    };
    serve(&peer, PEER_MODEL, Some(both)).await;

    let received = Arc::new(Mutex::new(Vec::new()));
    let log = received.clone();
    tokio::spawn(async move {
        while let Some((_, mut send, mut recv)) = tunnels.recv().await {
            let request = recv.read_to_end(64 * 1024).await.unwrap();
            log.lock()
                .unwrap()
                .push(String::from_utf8(request).unwrap());
            let body = json!({"choices": [{"message": {"content": PEER_ANSWER}}]});
            let response = format!("HTTP/1.1 200 OK\r\n\r\n{body}");
            send.write_all(response.as_bytes()).await.unwrap();
            send.finish().unwrap();
        }
    });
    (peer, received)
}

/// Run the pre-generation hook of a node serving a model with `capabilities`,
/// next to a peer that reads any media. Returns the messages the model then
/// gets, and what the peer was sent.
async fn run_hook(capabilities: Option<ModelCapabilities>, media: Value) -> (String, Vec<String>) {
    let node = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    serve(&node, LOCAL_MODEL, capabilities).await;
    let (peer, received) = answering_peer().await;
    for accepting in [node.clone(), peer.clone()] {
        accepting.start_accepting();
        tokio::spawn(async move { accepting.accept_loop().await });
    }
    node.connect_to_peer(peer.endpoint_addr_for_advertisement())
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(20), async {
        while consult::find_vision_peer(&node, LOCAL_MODEL)
            .await
            .is_none()
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the peer is known to read images");

    let mut request: GenerationRequest = serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": LOCAL_MODEL,
        "messages": [{
            "role": "user",
            "content": [{"type": "text", "text": "what is this?"}, media]
        }],
        "mesh_hooks": true
    }))
    .unwrap()
    .into();
    let outcome = MeshAutoHookPolicy::new_without_debug(node.clone())
        .before_chat_completion(&mut request)
        .await
        .unwrap();
    apply_chat_hook_outcome(&mut request, &outcome);

    node.endpoint.close().await;
    peer.endpoint.close().await;
    let received = received.lock().unwrap().clone();
    (serde_json::to_string(&request.messages).unwrap(), received)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn media_the_model_reads_itself_stays_on_this_node() {
    for (capabilities, media, url) in [
        (vision_only(), image(), IMAGE_URL),
        (audio_only(), audio(), AUDIO_URL),
    ] {
        let (messages, received) = run_hook(Some(capabilities), media).await;
        assert!(received.is_empty(), "sent to a peer: {received:?}");
        assert!(messages.contains(url), "the model lost its media");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn media_the_model_cannot_read_is_described_by_a_peer() {
    for (capabilities, media, url) in [
        (audio_only(), image(), IMAGE_URL),
        (vision_only(), audio(), AUDIO_URL),
    ] {
        let (messages, received) = run_hook(Some(capabilities), media).await;
        assert_eq!(received.len(), 1);
        assert!(received[0].contains(url));
        assert!(messages.contains(PEER_ANSWER));
        assert!(!messages.contains(url), "the model still gets the media");
    }
}

/// Unknown is not "cannot": the model may read the media itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn media_stays_here_while_the_models_capabilities_are_unknown() {
    let (messages, received) = run_hook(None, image()).await;
    assert!(received.is_empty(), "sent to a peer: {received:?}");
    assert!(messages.contains(IMAGE_URL));
}
