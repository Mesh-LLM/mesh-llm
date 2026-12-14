//! Typed task inference and cancellation for the Node.js addon.

use super::{Node, to_napi_error};
use mesh_llm_sdk::task::{TaskError, TaskRequest, TaskResponse, TaskRouting};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use tokio::sync::watch;

#[napi]
pub struct TaskCancellation {
    cancelled: watch::Sender<bool>,
}

#[napi]
impl TaskCancellation {
    #[napi(factory)]
    pub fn create() -> Self {
        Self {
            cancelled: watch::channel(false).0,
        }
    }

    #[napi]
    pub fn cancel(&self) {
        self.cancelled.send_replace(true);
    }
}

#[napi]
impl Node {
    #[napi(js_name = "runTaskJson", strict)]
    pub async fn run_task_json(
        &self,
        model: String,
        request_json: String,
        routing: String,
        cancellation: &TaskCancellation,
    ) -> Result<String> {
        let outcome = run_task(self, model, request_json, routing, cancellation).await;
        serde_json::to_string(&outcome).map_err(to_napi_error)
    }
}

async fn run_task(
    handle: &Node,
    model: String,
    request_json: String,
    routing: String,
    cancellation: &TaskCancellation,
) -> std::result::Result<TaskResponse, TaskError> {
    let request: TaskRequest = serde_json::from_str(&request_json)
        .map_err(|error| TaskError::invalid_request(error.to_string()).for_model(&model))?;
    let routing = match routing.as_str() {
        "local_first" => TaskRouting::LocalFirst,
        "local_only" => TaskRouting::LocalOnly,
        _ => {
            return Err(TaskError::invalid_request(format!(
                "unknown task routing policy: {routing}"
            ))
            .for_model(model));
        }
    };

    let mut cancelled = cancellation.cancelled.subscribe();
    let node = tokio::select! {
        biased;
        _ = cancelled.wait_for(|value| *value) => return Err(TaskError::cancelled()),
        node = handle.node.lock() => node,
    };
    let operation = node
        .as_ref()
        .ok_or_else(|| TaskError::model_unavailable("node is not running").for_model(&model))?
        .task_binding_call(model, request, routing, async move {
            let _ = cancelled.wait_for(|value| *value).await;
        });
    drop(node);
    operation.await
}
