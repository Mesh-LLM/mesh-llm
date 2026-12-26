//! Full native configuration factory for Node.js.

use super::{Node, to_napi_error};
use mesh_llm_sdk::{MeshNodeConfig, embedded_node::EmbeddedMeshNodeMode};
use napi::bindgen_prelude::*;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

pub(super) fn create_config(config_json: String) -> Result<Node> {
    let builder = MeshNodeConfig::from_json(&config_json)
        .map_err(to_napi_error)?
        .into_builder();
    let mode = match builder.node_mode() {
        EmbeddedMeshNodeMode::Client => "client",
        EmbeddedMeshNodeMode::ServeOnly => "serve",
        EmbeddedMeshNodeMode::Serve => "combined",
    }
    .to_string();
    Ok(Node {
        builder,
        node: tokio::sync::Mutex::new(None),
        mode,
        streams: Arc::new(Mutex::new(HashMap::new())),
    })
}
