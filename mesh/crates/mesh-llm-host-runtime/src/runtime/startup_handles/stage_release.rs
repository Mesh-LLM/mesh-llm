//! Frees the split stage a node served before it loads the whole model.

use super::mesh;
use std::future::Future;

/// Shuts the split runtime down and frees its stage.
///
/// The node's native inference registry holds the backend too, and a stage left
/// there stays in memory until the local model takes its place. The local
/// fallback would then need room for the whole model plus the stage.
pub(super) async fn release_split_stage(
    node: &mesh::Node,
    model_name: &str,
    instance_id: &str,
    shutdown: impl Future<Output = ()>,
) {
    node.unregister_native_backend(model_name, instance_id)
        .await;
    shutdown.await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use skippy_inference_api::generation::{
        GenerationEventStream, GenerationRequest, GenerationResponse,
    };
    use skippy_inference_api::{
        InferenceBackend, InferenceError, InferenceRequestContext, InferenceResult, ModelObject,
    };
    use std::sync::Arc;

    struct StageBackend;

    #[async_trait]
    impl InferenceBackend for StageBackend {
        async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
            Ok(vec![ModelObject::new("model")])
        }
        async fn chat_completion(
            &self,
            _: GenerationRequest,
        ) -> InferenceResult<GenerationResponse> {
            Err(InferenceError::unsupported("holds memory only"))
        }
        async fn chat_completion_stream(
            &self,
            _: GenerationRequest,
            _: InferenceRequestContext,
        ) -> InferenceResult<GenerationEventStream> {
            Err(InferenceError::unsupported("holds memory only"))
        }
    }

    #[tokio::test]
    async fn the_split_stage_is_freed_before_the_local_model_loads() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9 })
            .await
            .unwrap();
        let stage: Arc<dyn InferenceBackend> = Arc::new(StageBackend);
        let watch = Arc::downgrade(&stage);
        node.register_native_backend("model", "instance", 9, Some(stage.clone()), None, None)
            .await;

        release_split_stage(&node, "model", "instance", async move { drop(stage) }).await;

        assert!(
            watch.upgrade().is_none(),
            "the stage would share memory with the local model"
        );
    }
}
