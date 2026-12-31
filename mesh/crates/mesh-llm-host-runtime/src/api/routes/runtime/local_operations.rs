use super::{MeshApi, local_control_inventory_entry_payload, respond_error, respond_json};
use crate::mesh::Node;
use crate::runtime::{IntentSource, ModelIntent, UnloadOptions, UnloadTarget};
use crate::runtime_data::{InventoryScanDisposition, sorted_inventory_entries};
use serde::Deserialize;
use std::time::Duration;
use tokio::net::TcpStream;

pub(super) async fn scan_inventory(stream: &mut TcpStream, state: &MeshApi) -> anyhow::Result<()> {
    let node = state.node().await;
    let outcome = match tokio::time::timeout(
        Duration::from_secs(30),
        node.refresh_local_inventory_snapshot(),
    )
    .await
    {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(error)) => return respond_error(stream, 503, &error.to_string()).await,
        Err(_) => return respond_error(stream, 503, "Inventory scan timed out").await,
    };
    let disposition = match outcome.disposition {
        InventoryScanDisposition::Executed => "executed",
        InventoryScanDisposition::Coalesced => "coalesced",
    };
    let entries: Vec<_> = sorted_inventory_entries(&outcome.snapshot)
        .into_iter()
        .map(local_control_inventory_entry_payload)
        .collect();
    respond_json(
        stream,
        200,
        &serde_json::json!({ "disposition": disposition, "entries": entries }),
    )
    .await
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum IntentRequest {
    Load {
        model: String,
        profile: Option<String>,
    },
    Ensure {
        model: String,
        profile: Option<String>,
    },
    Unload {
        model: Option<String>,
        instance_id: Option<String>,
    },
    Drain {
        model: Option<String>,
        instance_id: Option<String>,
        drain_timeout_secs: Option<u64>,
    },
}

pub(super) async fn submit_intent(
    stream: &mut TcpStream,
    state: &MeshApi,
    body: &str,
) -> anyhow::Result<()> {
    let Ok(request) = serde_json::from_str::<IntentRequest>(body) else {
        return respond_error(stream, 400, "Invalid model intent").await;
    };
    let node = state.node().await;
    let intent_id = format!("local-{}", uuid::Uuid::new_v4());
    let (intent, accepted_state) = match model_intent(&node, request, intent_id.clone()) {
        Ok(values) => values,
        Err(error) => return respond_error(stream, 400, error).await,
    };
    let sender = node.model_intent_tx.lock().await.clone();
    let Some(sender) = sender else {
        return respond_error(stream, 503, "Model intent channel unavailable").await;
    };
    if sender.send(intent).await.is_err() {
        return respond_error(stream, 503, "Model intent channel unavailable").await;
    }
    respond_json(
        stream,
        200,
        &serde_json::json!({ "intent_id": intent_id, "accepted_state": accepted_state }),
    )
    .await
}

fn model_intent(
    node: &Node,
    request: IntentRequest,
    intent_id: String,
) -> Result<(ModelIntent, &'static str), &'static str> {
    match request {
        IntentRequest::Load { model, profile } => {
            present_intent(intent_id, model, profile, IntentSource::OwnerLoad)
        }
        IntentRequest::Ensure { model, profile } => {
            present_intent(intent_id, model, profile, IntentSource::OwnerEnsure)
        }
        IntentRequest::Unload { model, instance_id } => {
            let options = UnloadOptions::default();
            let intent = absent_intent(
                intent_id,
                model,
                instance_id,
                options,
                IntentSource::OwnerUnload,
            )?;
            Ok((intent, "absent"))
        }
        IntentRequest::Drain {
            model,
            instance_id,
            drain_timeout_secs,
        } => {
            let seconds = drain_timeout_secs.unwrap_or(node.drain_timeout_secs);
            if seconds == 0 || seconds > node.drain_timeout_max_secs {
                return Err("drain_timeout_secs is outside the configured range");
            }
            let options = UnloadOptions {
                drain_timeout: Duration::from_secs(seconds),
                force: false,
            };
            let intent = absent_intent(
                intent_id,
                model,
                instance_id,
                options,
                IntentSource::OwnerDrain,
            )?;
            Ok((intent, "draining"))
        }
    }
}

fn present_intent(
    intent_id: String,
    model: String,
    profile: Option<String>,
    source: IntentSource,
) -> Result<(ModelIntent, &'static str), &'static str> {
    if model.trim().is_empty() {
        return Err("model must not be empty");
    }
    Ok((
        ModelIntent::Load {
            intent_id: Some(intent_id),
            spec: model.clone(),
            config_model_id: Some(model),
            profile: profile.unwrap_or_default(),
            sizing: crate::api::RuntimeLoadSizing::default(),
            source,
            completion: None,
        },
        "present",
    ))
}

fn absent_intent(
    intent_id: String,
    model: Option<String>,
    instance_id: Option<String>,
    options: UnloadOptions,
    source: IntentSource,
) -> Result<ModelIntent, &'static str> {
    let target = match (&model, instance_id) {
        (Some(model), None) if !model.trim().is_empty() => UnloadTarget::Model(model.clone()),
        (None, Some(instance)) if !instance.trim().is_empty() => UnloadTarget::Instance(instance),
        _ => return Err("one model or instance_id is required"),
    };
    Ok(ModelIntent::Unload {
        intent_id: Some(intent_id),
        canonical_model_ref: model,
        target,
        options,
        source,
        completion: None,
    })
}
