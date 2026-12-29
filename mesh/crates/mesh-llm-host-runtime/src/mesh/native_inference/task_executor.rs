//! The provider-side seam for typed task inference.
//!
//! A backend reached through [`InferenceBackend`] can already answer
//! embeddings, rerank, speech, decisions and transcription. Uploaded media
//! tasks (OCR, image similarity, depth, classification) run through a router
//! that owns its own request decoding, so a provider publishes an executor for
//! those instead of widening the shared trait.
//!
//! The executor runs inside the provider's process: `run_task` calls it
//! directly, and a mesh peer calls it after receiving the task frame. It must
//! never forward to another node.

use super::*;
use crate::sdk::task::{TaskError, TaskOperation, TaskRequest, TaskResponse};

/// A task future that borrows the request for its whole duration, which is
/// what lets an executor decode a spooled upload without copying it.
pub(crate) type TaskFuture<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<TaskResponse, TaskError>> + Send + 'a>,
>;

/// Executes the task families a provider handles outside the backend trait.
pub(crate) trait NativeTaskExecutor: Send + Sync {
    /// Whether this executor answers `operation` itself.
    fn supports(&self, operation: TaskOperation) -> bool;

    /// Run one request. The context carries the provider's cancellation token,
    /// so dropping the future abandons the work.
    fn execute<'a>(
        &'a self,
        model: &'a str,
        request: &'a TaskRequest,
        context: &'a InferenceRequestContext,
    ) -> TaskFuture<'a>;
}
