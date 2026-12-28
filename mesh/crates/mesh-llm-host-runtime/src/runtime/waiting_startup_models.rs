//! Startup models whose files could not be fetched because the network was away.
//!
//! Each one waits in its own task, so the control loop keeps answering. It comes
//! back to the loop once it can be loaded, or once it failed for a reason that
//! waiting does not change.

mod network_failure;
mod start;
#[cfg(test)]
mod tests;

use super::RuntimeOptions;
use super::model_reconciliation::model_identity_matches;
use super::run_auto::startup_resolution;
use super::startup_models::{StartupModelPlan, StartupModelSpec, resolve_eager_startup_models};
use crate::mesh::StartupResolution;
use crate::models::download_policy::configured_plugin_sources;
use crate::{models, plugin};
use anyhow::Result;
use mesh_llm_events::{OutputEvent, emit_event};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tokio::task::{AbortHandle, JoinSet};

pub(super) use network_failure::is_network_failure;
pub(super) use start::{
    start_settled_startup_model, stop_waiting_for_startup_model, unloaded_model_names,
};

const FIRST_DELAY: Duration = Duration::from_secs(15);
const LONGEST_DELAY: Duration = Duration::from_secs(5 * 60);
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// A startup model that waits no longer: the plans to load it with, or the error
/// that another attempt would only repeat.
pub(super) struct SettledStartupModel {
    intent_id: String,
    name: String,
    result: Result<Vec<StartupModelPlan>>,
}

struct Waiting {
    spec: StartupModelSpec,
    task: AbortHandle,
}

/// The startup models that wait for the network. Dropping it stops their tasks.
#[derive(Default)]
pub(super) struct WaitingStartupModels {
    tasks: JoinSet<SettledStartupModel>,
    waiting: Vec<Waiting>,
    /// How many startup models this node has started, and the name of the first.
    started: usize,
    primary: Option<String>,
    /// Held by a startup model while it loads, so that they load one at a time,
    /// whether they had to wait or not.
    pub(super) load_gate: Arc<Mutex<()>>,
}

impl WaitingStartupModels {
    /// Try `spec` again until its files can be fetched.
    pub(super) fn add(
        &mut self,
        intent_id: &str,
        spec: &StartupModelSpec,
        error: &str,
        options: &RuntimeOptions,
        config: &plugin::MeshConfig,
    ) {
        let name = requested_name(spec);
        announce(&name, FIRST_DELAY, Some(error));
        let (options, config, waiting) = (options.clone(), config.clone(), spec.clone());
        self.spawn(intent_id, spec, async move {
            let resolve =
                || resolve_eager_startup_models(&options, &config, std::slice::from_ref(&waiting));
            retry_while_offline(&name, || may_be_fetched(&waiting, hub_answers()), resolve).await
        });
    }

    fn spawn(
        &mut self,
        intent_id: &str,
        spec: &StartupModelSpec,
        attempts: impl Future<Output = Result<Vec<StartupModelPlan>>> + Send + 'static,
    ) {
        let intent_id = intent_id.to_string();
        let name = requested_name(spec);
        let task = self.tasks.spawn(async move {
            SettledStartupModel {
                intent_id,
                name,
                result: attempts.await,
            }
        });
        self.waiting.push(Waiting {
            spec: spec.clone(),
            task,
        });
    }

    /// The next model that settles, or `None` when no model waits.
    pub(super) async fn next(&mut self) -> Option<SettledStartupModel> {
        loop {
            let settled = self.tasks.join_next_with_id().await?;
            let id = match &settled {
                Ok((id, _)) => *id,
                Err(error) => error.id(),
            };
            // A cancelled model has left the list, even if it settled just before.
            let Some(index) = self.waiting.iter().position(|model| model.task.id() == id) else {
                continue;
            };
            self.waiting.remove(index);
            match settled {
                Ok((_, model)) => return Some(model),
                Err(error) => tracing::error!("a waiting startup model stopped: {error}"),
            }
        }
    }

    /// Stop waiting for `model`, under any name a request may use for it. An empty
    /// `profile` stands for all of its profiles. Tells whether anything changed.
    pub(super) fn cancel(&mut self, model: &str, profile: &str) -> bool {
        let before = self.waiting.len();
        self.waiting.retain(|waiting| {
            let cancelled = (profile.is_empty() || waiting.spec.profile == profile)
                && names(&waiting.spec).any(|name| model_identity_matches(&name, model));
            if cancelled {
                waiting.task.abort();
            }
            !cancelled
        });
        self.waiting.len() != before
    }

    pub(super) fn cancel_all(&mut self) {
        self.waiting.clear();
        self.tasks.abort_all();
    }

    /// The names a request may already use for a model that still waits.
    pub(super) fn resolution(&self) -> StartupResolution {
        let specs: Vec<_> = self
            .waiting
            .iter()
            .map(|model| model.spec.clone())
            .collect();
        let requested: Vec<_> = specs.iter().map(requested_name).collect();
        startup_resolution(&specs, &requested)
    }

    /// Record the models this node started without waiting.
    pub(super) fn record_started(&mut self, models: &[StartupModelPlan]) {
        self.started = models.len();
        self.primary = models.first().map(|model| model.declared_ref.clone());
    }
}

fn requested_name(spec: &StartupModelSpec) -> String {
    spec.declared_ref
        .clone()
        .unwrap_or_else(|| spec.model_ref.to_string_lossy().into_owned())
}

fn names(spec: &StartupModelSpec) -> impl Iterator<Item = String> {
    [
        Some(spec.model_ref.to_string_lossy().into_owned()),
        spec.declared_ref.clone(),
        spec.config_model_id.clone(),
    ]
    .into_iter()
    .flatten()
}

/// Run `resolve` after each delay at which `reachable` says it can work, until it
/// returns something else than a network failure.
async fn retry_while_offline<T, Reachable, Resolve>(
    model: &str,
    reachable: impl Fn() -> Reachable,
    resolve: impl Fn() -> Resolve,
) -> Result<T>
where
    Reachable: Future<Output = bool>,
    Resolve: Future<Output = Result<T>>,
{
    let mut delay = FIRST_DELAY;
    loop {
        tokio::time::sleep(delay).await;
        let mut failure = None;
        if reachable().await {
            match resolve().await {
                Err(error) if is_network_failure(&error) => failure = Some(format!("{error:#}")),
                settled => return settled,
            }
        }
        let next_delay = (delay * 2).min(LONGEST_DELAY);
        if next_delay != delay {
            announce(model, next_delay, failure.as_deref());
        }
        delay = next_delay;
    }
}

/// Whether an attempt can work, by what `hub_answers` finds. A model source plugin
/// may work where Hugging Face is blocked, and only an attempt can tell.
async fn may_be_fetched(spec: &StartupModelSpec, hub_answers: impl Future<Output = bool>) -> bool {
    let model = spec
        .config_model_id
        .clone()
        .unwrap_or_else(|| requested_name(spec));
    !configured_plugin_sources(Some(&model)).is_empty() || hub_answers.await
}

/// Whether Hugging Face answers at all. A full attempt asks for several files,
/// several times each, partly on threads that a stopping node has to wait for.
async fn hub_answers() -> bool {
    let (Ok(hub), Ok(client)) = (
        models::build_hf_tokio_api(false),
        reqwest::Client::builder().timeout(PROBE_TIMEOUT).build(),
    ) else {
        return true;
    };
    client.head(hub.endpoint()).send().await.is_ok()
}

fn announce(model: &str, delay: Duration, error: Option<&str>) {
    let _ = emit_event(OutputEvent::Warning {
        message: format!(
            "Startup model '{model}' could not be fetched. Trying again in {}",
            spoken(delay)
        ),
        context: error.map(str::to_string),
    });
}

fn spoken(delay: Duration) -> String {
    match delay.as_secs() {
        seconds if seconds.is_multiple_of(60) => format!("{} min", seconds / 60),
        seconds => format!("{seconds} s"),
    }
}
