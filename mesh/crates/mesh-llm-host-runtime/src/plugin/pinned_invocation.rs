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
    use crate::plugin::{InProcessPluginRunner, proto};
    use mesh_llm_plugin::{LocalStream, read_envelope, write_envelope};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// What the fixture's processes did, across every start.
    #[derive(Default)]
    struct Seen {
        started: AtomicUsize,
        asked: AtomicUsize,
    }

    /// A plugin process that answers `probe`, and drops its connection when
    /// asked for `drop`, or for `doc`, which counts as a request received.
    async fn process(mut stream: LocalStream, seen: Arc<Seen>) -> anyhow::Result<()> {
        seen.started.fetch_add(1, Ordering::SeqCst);
        loop {
            let incoming = read_envelope(&mut stream).await?;
            let payload = match incoming.payload {
                Some(proto::envelope::Payload::InitializeRequest(_)) => {
                    proto::envelope::Payload::InitializeResponse(proto::InitializeResponse {
                        plugin_id: incoming.plugin_id.clone(),
                        plugin_protocol_version: super::super::PROTOCOL_VERSION,
                        server_info_json: serde_json::to_string(
                            &rmcp::model::ServerConfig::default(),
                        )?,
                        manifest: Some(proto::PluginManifest::default()),
                        ..Default::default()
                    })
                }
                Some(proto::envelope::Payload::InvokeServiceRequest(request)) => {
                    match request.service_name.as_str() {
                        "doc" => {
                            seen.asked.fetch_add(1, Ordering::SeqCst);
                            return Ok(());
                        }
                        "drop" => return Ok(()),
                        _ => proto::envelope::Payload::InvokeServiceResponse(Default::default()),
                    }
                }
                _ => continue,
            };
            let reply = proto::Envelope {
                protocol_version: super::super::PROTOCOL_VERSION,
                plugin_id: incoming.plugin_id,
                request_id: incoming.request_id,
                payload: Some(payload),
            };
            write_envelope(&mut stream, &reply).await?;
        }
    }

    /// A started plugin behind the real admission path.
    async fn started(name: &str) -> (PluginManager, Arc<Seen>) {
        let seen = Arc::new(Seen::default());
        let runner: InProcessPluginRunner = {
            let seen = seen.clone();
            Arc::new(move |stream| Box::pin(process(stream, seen.clone())))
        };
        let plugin = super::super::runtime::tests::in_process_plugin(name, runner);
        plugin.call_tool("probe", "{}").await.unwrap();
        let mut manager = PluginManager::for_test_summaries(Vec::new());
        let inner = Arc::get_mut(&mut manager.inner).unwrap();
        inner.plugins.insert(name.into(), plugin);
        (manager, seen)
    }

    #[tokio::test]
    async fn a_process_gone_before_the_call_is_not_replaced_by_the_call() {
        let (manager, seen) = started("gone-before").await;
        let old = manager.running_generation("gone-before").await.unwrap();
        let plugin = &manager.inner.plugins["gone-before"];
        // The process drops, and another caller has started its replacement.
        // The dropping call is retried once, on a process that drops again.
        assert!(plugin.call_tool("drop", "{}").await.is_err());
        plugin.call_tool("probe", "{}").await.unwrap();
        let replacement = manager.running_generation("gone-before").await.unwrap();
        assert_ne!(replacement, old);
        let started = seen.started.load(Ordering::SeqCst);

        let patience = Duration::from_secs(20);
        let call = manager.invoke_generation("gone-before", old, "doc", patience);
        assert!(call.await.is_err());

        assert_eq!(seen.asked.load(Ordering::SeqCst), 0, "no process was asked");
        assert_eq!(seen.started.load(Ordering::SeqCst), started);
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn a_process_gone_during_the_call_is_not_replayed_to_another() {
        let (manager, seen) = started("gone-during").await;
        let generation = manager.running_generation("gone-during").await.unwrap();

        let patience = Duration::from_secs(20);
        let call = manager.invoke_generation("gone-during", generation, "doc", patience);
        assert!(call.await.is_err());

        assert_eq!(seen.asked.load(Ordering::SeqCst), 1, "asked once");
        assert_eq!(seen.started.load(Ordering::SeqCst), 1, "nothing restarted");
        manager.shutdown().await;
    }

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
