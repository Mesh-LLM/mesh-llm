//! Native binding for the outbound-only Node.js package.

use mesh_client::client::session::ClientSession;
use mesh_client::events::{OpenAiStreamEvent, OpenAiStreamListener};
use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
use tokio::sync::oneshot;

#[napi]
pub struct ClientNode {
    tokens: Vec<String>,
    state: tokio::sync::Mutex<Option<Running>>,
}

struct Running {
    session: Arc<ClientSession>,
    streams: Arc<Mutex<HashMap<String, oneshot::Sender<()>>>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        if let Ok(mut streams) = self.streams.lock() {
            streams.clear();
        }
    }
}

fn error(e: impl std::fmt::Display) -> Error {
    Error::from_reason(e.to_string())
}
fn stopped() -> Error {
    Error::from_reason("node is not running")
}

#[napi]
impl ClientNode {
    #[napi(factory)]
    pub fn create(join_tokens: Vec<String>) -> Self {
        Self {
            tokens: join_tokens,
            state: Default::default(),
        }
    }

    #[napi]
    pub async fn start(&self) -> Result<()> {
        let mut state = self.state.lock().await;
        if state.is_none() {
            *state = Some(Running {
                session: Arc::new(ClientSession::start(&self.tokens).await.map_err(error)?),
                streams: Default::default(),
            });
        }
        Ok(())
    }

    #[napi]
    pub async fn stop(&self) -> Result<()> {
        let mut state = self.state.lock().await;
        if let Some(running) = state.take() {
            let session = running.session.clone();
            drop(running);
            session.close().await;
        }
        Ok(())
    }

    #[napi]
    pub async fn running(&self) -> bool {
        self.state.lock().await.is_some()
    }

    #[napi(js_name = "joinToken")]
    pub async fn join_token(&self, token: String) -> Result<()> {
        self.session()
            .await?
            .join_token(&token)
            .await
            .map_err(error)
    }

    #[napi(js_name = "meshModelsJson")]
    pub async fn mesh_models_json(&self, source: String) -> Result<String> {
        let query = serde_json::from_str(&source).map_err(error)?;
        let page = self.session().await?.list(query).await.map_err(error)?;
        serde_json::to_string(&page).map_err(error)
    }

    #[napi(js_name = "meshModelJson")]
    pub async fn mesh_model_json(&self, id: String) -> Result<String> {
        let model = self.session().await?.get(&id).await.map_err(error)?;
        serde_json::to_string(&model).map_err(error)
    }

    #[napi(js_name = "listModelsJson")]
    pub async fn list_models_json(&self) -> Result<String> {
        let models = self.session().await?.models().await.map_err(error)?;
        let values: Vec<_> = models
            .into_iter()
            .filter(|m| m.is_available_llm())
            .map(|m| {
                let mut metadata = json!(m.metadata);
                if let Some(length) = m
                    .providers
                    .iter()
                    .filter(|p| p.available)
                    .filter_map(|p| p.runtime.as_ref()?.context_length)
                    .min()
                {
                    metadata["context_length"] = json!(length);
                }
                json!({"id": m.id, "name": m.display_name, "object":"model", "metadata": metadata})
            })
            .collect();
        Ok(json!(values).to_string())
    }

    #[napi(js_name = "openaiRequestJson")]
    pub async fn openai_request_json(&self, path: String, body: String) -> Result<String> {
        let response = self
            .session()
            .await?
            .request(&path, &body)
            .await
            .map_err(error)?;
        Ok(json!({"statusCode":response.status_code,"contentType":response.content_type,"body":response.body}).to_string())
    }

    #[napi(js_name = "openaiStream")]
    pub async fn openai_stream(
        &self,
        path: String,
        body: String,
        callback: ThreadsafeFunction<String>,
    ) -> Result<String> {
        let state = self.state.lock().await;
        let running = state.as_ref().ok_or_else(stopped)?;
        let session = running.session.clone();
        let id = mesh_client::RequestId::new().0;
        let task_id = id.clone();
        let (cancel, cancelled) = oneshot::channel();
        let streams = running.streams.clone();
        streams.lock().map_err(error)?.insert(id.clone(), cancel);
        tokio::spawn(async move {
            let listener = JsEvents(callback);
            let outcome = tokio::select! {
                biased;
                _ = cancelled => Err("stream cancelled".into()),
                result = session.stream(&path, &body, &task_id, &listener) => result.map_err(|err| err.to_string()),
            };
            if let Err(message) = outcome {
                listener.on_event(OpenAiStreamEvent::Failed {
                    request_id: task_id.clone(),
                    status_code: None,
                    error: message,
                    body: None,
                });
            }
            if let Ok(mut streams) = streams.lock() {
                streams.remove(&task_id);
            }
        });
        Ok(id)
    }

    #[napi]
    pub async fn cancel(&self, id: String) -> Result<()> {
        if let Some(running) = self.state.lock().await.as_ref() {
            running.streams.lock().map_err(error)?.remove(&id);
        }
        Ok(())
    }
}

impl ClientNode {
    async fn session(&self) -> Result<Arc<ClientSession>> {
        self.state
            .lock()
            .await
            .as_ref()
            .map(|state| state.session.clone())
            .ok_or_else(stopped)
    }
}

struct JsEvents(ThreadsafeFunction<String>);

impl OpenAiStreamListener for JsEvents {
    fn on_event(&self, event: OpenAiStreamEvent) {
        let value: Value = match event {
            OpenAiStreamEvent::Started {
                request_id,
                status_code,
                content_type,
            } => {
                json!({"type":"started","requestId":request_id,"statusCode":status_code,"contentType":content_type})
            }
            OpenAiStreamEvent::Sse {
                request_id,
                event_type,
                data,
                raw,
            } => {
                json!({"type":"sse","requestId":request_id,"event":event_type,"data":data,"raw":raw})
            }
            OpenAiStreamEvent::Completed { request_id } => {
                json!({"type":"completed","requestId":request_id})
            }
            OpenAiStreamEvent::Failed {
                request_id,
                status_code,
                error,
                body,
            } => {
                json!({"type":"failed","requestId":request_id,"statusCode":status_code,"error":error,"body":body})
            }
        };
        let _ = self.0.call(
            Ok(value.to_string()),
            ThreadsafeFunctionCallMode::NonBlocking,
        );
    }
}
