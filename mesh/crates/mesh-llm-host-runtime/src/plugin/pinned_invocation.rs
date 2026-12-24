//! Operations asked of the plugin process that is running now, and no other:
//! nothing is started, restarted or retried.

use super::{PluginManager, ToolCallResult};
use mesh_llm_plugin::operation_binding::BoundOperationResponse as Response;
use std::future::Future;
use std::sync::{Arc, LazyLock};
use std::time::Duration;
use tokio::sync::Semaphore;
use tokio::time::Instant;

/// Calls that may be running in plugins for public readers at once. The
/// protocol cannot tell a plugin to stop, so a call keeps its place until the
/// plugin answers, however soon its reader gave up.
const PLACES: usize = 8;
/// How long a call with no answer keeps its place.
const HELD: Duration = Duration::from_secs(600);

impl PluginManager {
    /// The process of `plugin_name` that has finished starting, for
    /// [`Self::invoke_generation`].
    pub(crate) async fn running_generation(&self, plugin_name: &str) -> Option<u64> {
        #[cfg(test)]
        if self.is_test_bridge_enabled(plugin_name) {
            return Some(0);
        }
        let plugin = self.inner.plugins.get(plugin_name)?;
        if plugin.runtime_started().await != Some(true) {
            return None;
        }
        plugin.bound_generation().await
    }

    /// Asks that process for an operation, waiting at most `patience`. The
    /// error is for the log.
    pub(crate) async fn invoke_generation(
        &self,
        plugin_name: &str,
        generation: u64,
        operation: &str,
        patience: Duration,
    ) -> Result<ToolCallResult, String> {
        static PUBLIC_CALLS: LazyLock<Arc<Semaphore>> =
            LazyLock::new(|| Arc::new(Semaphore::new(PLACES)));
        let manager = self.clone();
        let plugin = plugin_name.to_string();
        let operation = operation.to_string();
        let call = async move {
            manager
                .pinned_call(&plugin, generation, &operation, patience)
                .await
        };
        within(PUBLIC_CALLS.clone(), patience, call).await?
    }

    async fn pinned_call(
        &self,
        plugin_name: &str,
        generation: u64,
        operation: &str,
        patience: Duration,
    ) -> Result<ToolCallResult, String> {
        #[cfg(test)]
        if self.is_test_bridge_enabled(plugin_name) {
            let call = self.call_tool(plugin_name, operation, "{}");
            return call.await.map_err(|error| format!("{error:#}"));
        }
        let plugin = self.inner.plugins.get(plugin_name);
        let plugin = plugin.ok_or("unknown plugin")?;
        let admission = plugin
            .admit_bound_operation(generation, operation, "{}", Instant::now() + patience)
            .await
            .map_err(|refused| format!("{refused:?}"))?;
        let sent = admission.send();
        let (response, refusal) = sent.response_with_refusal(Instant::now() + HELD).await;
        if let Some(message) = refusal {
            return Err(message);
        }
        match response {
            Response::Responded {
                output_json,
                is_error,
                ..
            } => Ok(ToolCallResult {
                content_json: output_json,
                is_error,
            }),
            lost => Err(format!("{lost:?}")),
        }
    }
}

/// Runs `call` in one of `places` and waits `patience` for it. A call that
/// outlasts the wait goes on, still holding its place.
async fn within<T: Send + 'static>(
    places: Arc<Semaphore>,
    patience: Duration,
    call: impl Future<Output = T> + Send + 'static,
) -> Result<T, String> {
    let place = places
        .try_acquire_owned()
        .map_err(|_| "too many calls are still running")?;
    let running = tokio::spawn(async move {
        let _place = place;
        call.await
    });
    match tokio::time::timeout(patience, running).await {
        Ok(joined) => joined.map_err(|error| error.to_string()),
        Err(_) => Err("no reply in time".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_call_nobody_waits_for_keeps_its_place_until_it_answers() {
        let places = Arc::new(Semaphore::new(1));
        let patience = Duration::from_millis(10);
        let (answer, answered) = tokio::sync::oneshot::channel::<()>();
        let slow = within(places.clone(), patience, answered).await;
        assert_eq!(slow.unwrap_err(), "no reply in time");

        let refused = within(places.clone(), patience, async {}).await;
        assert_eq!(refused.unwrap_err(), "too many calls are still running");

        answer.send(()).unwrap();
        let freed = tokio::time::timeout(Duration::from_secs(20), places.acquire()).await;
        drop(freed.expect("the answer frees the place").unwrap());
        let wait = Duration::from_secs(20);
        assert_eq!(within(places, wait, async { 1 }).await, Ok(1));
    }
}
