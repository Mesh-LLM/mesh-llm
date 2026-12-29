use std::future::Future;

use tokio::sync::watch;

use super::EmbeddedServeHandle;
use super::task::{TaskError, TaskErrorKind, TaskRequest, TaskResponse, TaskRouting};

impl EmbeddedServeHandle {
    /// Prepare an owned operation for foreign async runtimes, which keep this
    /// handle behind a lock. The call observes shutdown independently of it.
    #[doc(hidden)]
    pub fn task_binding_call<F>(
        &self,
        model: String,
        request: TaskRequest,
        routing: TaskRouting,
        cancelled: F,
    ) -> impl Future<Output = Result<TaskResponse, TaskError>> + Send + 'static + use<F>
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let node = self.native_node().cloned().map_err(TaskError::from_anyhow);
        let shutdown = self.shutdown.subscribe();
        async move {
            run_task_until_cancelled(&node?, &model, request, routing, shutdown, cancelled).await
        }
    }
}

pub(super) async fn run_task_until_cancelled(
    node: &crate::mesh::Node,
    model: &str,
    request: TaskRequest,
    routing: TaskRouting,
    mut shutdown: watch::Receiver<bool>,
    cancelled: impl Future<Output = ()> + Send,
) -> Result<TaskResponse, TaskError> {
    let operation = Box::pin(node.native_run_task(model, routing, request));
    tokio::select! {
        biased;
        _ = shutdown.wait_for(|stopped| *stopped) => Err(TaskError::new(
            TaskErrorKind::Cancelled,
            "embedded runtime is shutting down",
        )),
        _ = cancelled => Err(TaskError::cancelled()),
        result = operation => result,
    }
}
