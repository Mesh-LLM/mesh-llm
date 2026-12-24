//! Operations asked of the plugin process that is running now, and no other:
//! nothing is started, restarted or retried.

use super::{PluginManager, ToolCallResult};
use mesh_llm_plugin::operation_binding::BoundOperationResponse as Response;
use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::Duration;
use tokio::sync::Semaphore;
use tokio::time::Instant;

/// Calls that may be running in one plugin for public readers at once. The
/// protocol cannot tell a plugin to stop, so a call keeps its place until the
/// plugin answers or disconnects, however soon its reader gave up.
const PLACES: usize = 8;
/// No deadline of its own for a reply: losing the process ends the wait.
const UNTIL_DISCONNECT: Duration = Duration::from_secs(365 * 24 * 60 * 60);
/// How often a call still waiting looks whether its process is still there.
/// A request filed just as the connection drops is never answered.
const PROCESS_CHECK: Duration = Duration::from_secs(5);

impl PluginManager {
    /// The process of `plugin_name` that has finished starting, for
    /// [`Self::invoke_generation`].
    pub(crate) async fn running_generation(&self, plugin_name: &str) -> Option<u64> {
        #[cfg(test)]
        if self.is_test_bridge_enabled(plugin_name) {
            return Some(0);
        }
        let plugin = self.inner.plugins.get(plugin_name)?;
        plugin.started_generation().await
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
        let manager = self.clone();
        let plugin = plugin_name.to_string();
        let operation = operation.to_string();
        let call = async move {
            manager
                .pinned_call(&plugin, generation, &operation, patience)
                .await
        };
        let plugin = plugin_name.to_string();
        let late = move |reply: Result<ToolCallResult, String>| {
            let failure = match reply {
                Ok(result) if result.is_error => result.content_json,
                Ok(_) => return,
                Err(error) => error,
            };
            tracing::warn!(%plugin, %failure, "Plugin call failed after its reader left");
        };
        within(places_for(plugin_name), patience, call, late).await?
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
        let deadline = Instant::now() + UNTIL_DISCONNECT;
        let present = || async { plugin.bound_generation().await == Some(generation) };
        let reply = sent.response_with_refusal(deadline);
        let (response, refusal) = while_present(reply, present, PROCESS_CHECK)
            .await
            .ok_or("the plugin process went away")?;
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

/// Each plugin has its own places, so one that stalls cannot take another's.
fn places_for(plugin_name: &str) -> Arc<Semaphore> {
    static PLUGINS: LazyLock<Mutex<HashMap<String, Arc<Semaphore>>>> =
        LazyLock::new(Default::default);
    let mut plugins = PLUGINS.lock().unwrap_or_else(PoisonError::into_inner);
    plugins
        .entry(plugin_name.to_string())
        .or_insert_with(|| Arc::new(Semaphore::new(PLACES)))
        .clone()
}

/// `reply`, or `None` once `present` says nothing is left to send it.
async fn while_present<T, P: Future<Output = bool>>(
    reply: impl Future<Output = T>,
    present: impl Fn() -> P,
    every: Duration,
) -> Option<T> {
    tokio::pin!(reply);
    loop {
        match tokio::time::timeout(every, &mut reply).await {
            Ok(reply) => return Some(reply),
            Err(_) if present().await => {}
            Err(_) => return None,
        }
    }
}

/// Runs `call` in one of `places` and waits `patience` for it. A call that
/// outlasts the wait goes on, still holding its place, and gives what it
/// returns to `late`.
async fn within<T: Send + 'static>(
    places: Arc<Semaphore>,
    patience: Duration,
    call: impl Future<Output = T> + Send + 'static,
    late: impl FnOnce(T) + Send + 'static,
) -> Result<T, String> {
    let place = places
        .try_acquire_owned()
        .map_err(|_| "too many calls are still running")?;
    let (reader, reply) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let _place = place;
        if let Err(unread) = reader.send(call.await) {
            late(unread);
        }
    });
    match tokio::time::timeout(patience, reply).await {
        Ok(reply) => reply.map_err(|error| error.to_string()),
        Err(_) => Err("no reply in time".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plugin_with_no_place_left_leaves_the_others_theirs() {
        let stalled = places_for("stalls");
        let held = stalled.clone().try_acquire_many_owned(PLACES as u32);
        assert!(held.is_ok());
        assert_eq!(places_for("stalls").available_permits(), 0);
        assert_eq!(places_for("healthy").available_permits(), PLACES);
    }

    #[tokio::test]
    async fn a_reply_that_can_no_longer_come_is_given_up() {
        let every = Duration::from_millis(1);
        let gone = || std::future::ready(false);
        let lost = while_present(std::future::pending::<()>(), gone, every).await;
        assert_eq!(lost, None);

        let here = || std::future::ready(true);
        let slow = tokio::time::sleep(Duration::from_millis(20));
        assert_eq!(while_present(slow, here, every).await, Some(()));
    }

    #[tokio::test]
    async fn a_call_nobody_waits_for_keeps_its_place_until_it_answers() {
        let places = Arc::new(Semaphore::new(1));
        let patience = Duration::from_millis(10);
        let (answer, answered) = tokio::sync::oneshot::channel::<()>();
        let (late, lost) = tokio::sync::oneshot::channel();
        let report = move |reply| late.send(reply).unwrap();
        let slow = within(places.clone(), patience, answered, report).await;
        assert_eq!(slow.unwrap_err(), "no reply in time");

        let refused = within(places.clone(), patience, async {}, drop).await;
        assert_eq!(refused.unwrap_err(), "too many calls are still running");

        answer.send(()).unwrap();
        let freed = tokio::time::timeout(Duration::from_secs(20), places.acquire()).await;
        drop(freed.expect("the answer frees the place").unwrap());
        lost.await
            .expect("the late reply is reported")
            .expect("it answered");
        let wait = Duration::from_secs(20);
        assert_eq!(within(places, wait, async { 1 }, drop).await, Ok(1));
    }
}
