//! In-process live transcription for embedded nodes.

use super::EmbeddedServeHandle;
use anyhow::Result;
use skippy_inference_api::InferenceRequestContext;
use tokio::sync::{mpsc, oneshot, watch};

pub use skippy_inference_api::realtime::{
    RealtimeInput, RealtimeOutput, RealtimeTranscriptionConfig, RealtimeTurnDetection,
};

/// Native audio and events backed by the loaded speech model's channels.
pub struct TranscriptionSession {
    pub audio: TranscriptionAudio,
    pub events: TranscriptionEvents,
}

/// Dropping either half cancels the backend. Admission is held until its output closes.
pub struct TranscriptionAudio {
    input: mpsc::Sender<RealtimeInput>,
    context: InferenceRequestContext,
}

pub struct TranscriptionEvents {
    output: mpsc::Receiver<RealtimeOutput>,
    terminal: oneshot::Receiver<RealtimeOutput>,
    backend_closed: watch::Receiver<bool>,
    context: InferenceRequestContext,
    finished: bool,
}

impl TranscriptionSession {
    pub(crate) fn new(
        session: skippy_inference_api::realtime::RealtimeTranscriptionSession,
        context: InferenceRequestContext,
        lifetime: impl Send + 'static,
    ) -> Self {
        let (events, output) = mpsc::channel(16);
        let (terminal, termination) = oneshot::channel();
        let (closed, backend_closed) = watch::channel(false);
        tokio::spawn(relay_events(
            session.output,
            events,
            terminal,
            context.clone(),
            lifetime,
            closed,
        ));
        Self {
            audio: TranscriptionAudio {
                input: session.input,
                context: context.clone(),
            },
            events: TranscriptionEvents {
                output,
                terminal: termination,
                backend_closed,
                context,
                finished: false,
            },
        }
    }

    fn cancel_on_shutdown(self, mut shutdown: watch::Receiver<bool>) -> Self {
        let context = self.audio.context.clone();
        tokio::spawn(async move {
            let cancellation = context.cancellation_token();
            if !*shutdown.borrow_and_update() {
                tokio::select! {
                    _ = cancellation.cancelled() => return,
                    _ = shutdown.changed() => {},
                }
            }
            context.cancel();
        });
        self
    }
}

async fn relay_events(
    mut backend: mpsc::Receiver<RealtimeOutput>,
    events: mpsc::Sender<RealtimeOutput>,
    terminal: oneshot::Sender<RealtimeOutput>,
    context: InferenceRequestContext,
    lifetime: impl Send + 'static,
    closed: watch::Sender<bool>,
) {
    let mut admission = BackendAdmission {
        lifetime: Some(lifetime),
        closed,
    };
    let cancellation = context.cancellation_token();
    loop {
        let backend_closed = admission.observe(&backend);
        let event = tokio::select! {
            biased;
            _ = cancellation.cancelled(), if !backend_closed => break,
            _ = events.closed() => break,
            event = backend.recv() => event,
        };
        let event = event.unwrap_or_else(|| RealtimeOutput::Failed {
            message: "native transcription backend closed".into(),
        });
        if matches!(event, RealtimeOutput::Failed { .. }) {
            // Terminal delivery must not depend on the reader retaining admission.
            let _ = terminal.send(event);
            break;
        }
        let delivered = forward_event(event, &backend, &events, &context, &mut admission).await;
        if !delivered {
            break;
        }
    }
    context.cancel();
    // Keep the backend receiver and admission alive while an active native
    // pass observes cancellation and releases its resources.
    while backend.recv().await.is_some() {}
}

struct BackendAdmission<L> {
    lifetime: Option<L>,
    closed: watch::Sender<bool>,
}

impl<L> BackendAdmission<L> {
    fn observe(&mut self, backend: &mpsc::Receiver<RealtimeOutput>) -> bool {
        if self.lifetime.is_some() && backend.is_closed() {
            self.closed.send_replace(true);
            drop(self.lifetime.take());
        }
        *self.closed.borrow()
    }
}

async fn forward_event<L: Send>(
    event: RealtimeOutput,
    backend: &mpsc::Receiver<RealtimeOutput>,
    events: &mpsc::Sender<RealtimeOutput>,
    context: &InferenceRequestContext,
    admission: &mut BackendAdmission<L>,
) -> bool {
    let cancellation = context.cancellation_token();
    loop {
        let backend_closed = admission.observe(backend);
        tokio::select! {
            biased;
            _ = cancellation.cancelled(), if !backend_closed => return false,
            permit = events.reserve() => return match permit {
                Ok(permit) => { permit.send(event); true },
                Err(_) => false,
            },
            // Receivers have no close-only future. Check closure under backpressure
            // so retained events do not retain the model's execution lease.
            _ = tokio::time::sleep(std::time::Duration::from_millis(50)), if !backend_closed => {},
        }
    }
}

impl TranscriptionAudio {
    pub async fn send(&self, input: RealtimeInput) -> Result<()> {
        let cancellation = self.context.cancellation_token();
        tokio::select! {
            biased;
            _ = cancellation.cancelled() => anyhow::bail!("live transcription session has closed"),
            sent = self.input.send(input) => sent.map_err(|_| anyhow::anyhow!("live transcription session has closed")),
        }
    }
}

impl Drop for TranscriptionAudio {
    fn drop(&mut self) {
        self.context.cancel();
    }
}

impl TranscriptionEvents {
    pub async fn next_output(&mut self) -> Option<RealtimeOutput> {
        if self.finished {
            return None;
        }
        let cancellation = self.context.cancellation_token();
        let output = loop {
            let backend_closed = *self.backend_closed.borrow();
            break tokio::select! {
                biased;
                output = self.output.recv() => match output {
                    Some(output) => Some(output),
                    None => self.terminal.try_recv().ok(),
                },
                terminal = &mut self.terminal => terminal.ok(),
                _ = cancellation.cancelled(), if !backend_closed => {
                    if *self.backend_closed.borrow() { continue; }
                    self.terminal.try_recv().ok()
                },
            };
        };
        if output.is_none() || matches!(output, Some(RealtimeOutput::Failed { .. })) {
            self.finished = true;
            self.context.cancel();
        }
        output
    }
}

impl Drop for TranscriptionEvents {
    fn drop(&mut self) {
        self.context.cancel();
    }
}

impl EmbeddedServeHandle {
    /// Open a local native speech session. Remote-only models fail explicitly;
    /// this path never connects to an HTTP or WebSocket endpoint.
    pub async fn live_transcription(
        &self,
        config: RealtimeTranscriptionConfig,
    ) -> Result<TranscriptionSession> {
        let mut shutdown = self.shutdown.subscribe();
        anyhow::ensure!(
            !*shutdown.borrow_and_update(),
            "embedded runtime is shutting down"
        );
        let node = self.native_node()?;
        tokio::select! {
            biased;
            _ = shutdown.changed() => anyhow::bail!("embedded runtime is shutting down"),
            session = node.native_live_transcription(config) => {
                Ok(session?.cancel_on_shutdown(self.shutdown.subscribe()))
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::sync::oneshot;

    struct Released(Option<oneshot::Sender<()>>, InferenceRequestContext);
    impl Drop for Released {
        fn drop(&mut self) {
            self.1.cancel();
            let _ = self.0.take().unwrap().send(());
        }
    }

    fn fake() -> (
        TranscriptionSession,
        mpsc::Receiver<RealtimeInput>,
        mpsc::Sender<RealtimeOutput>,
        oneshot::Receiver<()>,
    ) {
        let (backend, input, output) =
            skippy_inference_api::realtime::RealtimeTranscriptionSession::channels();
        let (released, observed) = oneshot::channel();
        let context = InferenceRequestContext::new();
        (
            TranscriptionSession::new(backend, context.clone(), Released(Some(released), context)),
            input,
            output,
            observed,
        )
    }

    #[tokio::test]
    async fn a_closed_backend_releases_admission_before_a_full_queue_is_read() {
        for failed in [false, true] {
            let (mut live, _input, output, mut released) = fake();
            let expected: Vec<_> = (0..32)
                .map(|turn| RealtimeOutput::Delta {
                    turn,
                    text: turn.to_string(),
                })
                .collect();
            for event in &expected {
                output.send(event.clone()).await.unwrap();
            }
            tokio::time::timeout(Duration::from_secs(5), async {
                while output.capacity() + 15 != output.max_capacity() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(matches!(
                released.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            if failed {
                output
                    .send(RealtimeOutput::Failed {
                        message: "decode failed".into(),
                    })
                    .await
                    .unwrap();
            }
            drop(output);
            tokio::time::timeout(Duration::from_secs(5), released)
                .await
                .unwrap()
                .unwrap();
            assert!(live.audio.context.is_cancelled());
            for event in expected {
                assert_eq!(live.events.next_output().await, Some(event));
            }
            let message = if failed {
                "decode failed"
            } else {
                "backend closed"
            };
            assert!(
                matches!(live.events.next_output().await, Some(RealtimeOutput::Failed { message: actual }) if actual.contains(message))
            );
            assert!(live.events.next_output().await.is_none());
        }
    }

    #[tokio::test]
    async fn native_channels_forward_audio_commands_and_results_without_a_socket() {
        let (mut live, mut input, output, released) = fake();
        live.audio
            .send(RealtimeInput::Audio(vec![1, -2]))
            .await
            .unwrap();
        assert_eq!(input.recv().await, Some(RealtimeInput::Audio(vec![1, -2])));
        live.audio.send(RealtimeInput::Commit).await.unwrap();
        assert_eq!(input.recv().await, Some(RealtimeInput::Commit));
        for event in [
            RealtimeOutput::Delta {
                turn: 0,
                text: "Hello".into(),
            },
            RealtimeOutput::Completed {
                turn: 0,
                transcript: "Hello world".into(),
            },
            RealtimeOutput::Failed {
                message: "decode failed".into(),
            },
        ] {
            output.send(event.clone()).await.unwrap();
            assert_eq!(live.events.next_output().await, Some(event));
        }
        drop(live.audio);
        drop(output);
        tokio::time::timeout(Duration::from_secs(5), released)
            .await
            .unwrap()
            .unwrap();
        assert!(live.events.next_output().await.is_none());
        assert!(live.events.next_output().await.is_none());
    }

    #[tokio::test]
    async fn dropping_the_reader_cancels_a_blocked_audio_send_and_releases_admission() {
        let (live, _input, output, mut released) = fake();
        for _ in 0..256 {
            live.audio.send(RealtimeInput::Commit).await.unwrap();
        }
        let pending = tokio::spawn(async move { live.audio.send(RealtimeInput::Commit).await });
        drop(live.events);
        assert!(
            tokio::time::timeout(Duration::from_secs(5), pending)
                .await
                .unwrap()
                .unwrap()
                .is_err()
        );
        assert!(matches!(
            released.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        drop(output);
        tokio::time::timeout(Duration::from_secs(5), released)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn runtime_shutdown_cancels_unpolled_audio_and_releases_admission() {
        let (live, _input, output, mut released) = fake();
        let (shutdown, watch) = watch::channel(false);
        let mut live = live.cancel_on_shutdown(watch);
        let cancellation = live.audio.context.cancellation_token();
        shutdown.send_replace(true);
        tokio::time::timeout(Duration::from_secs(5), cancellation.cancelled())
            .await
            .unwrap();
        assert!(live.audio.send(RealtimeInput::Commit).await.is_err());
        assert!(matches!(
            released.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        drop(output);
        tokio::time::timeout(Duration::from_secs(5), released)
            .await
            .unwrap()
            .unwrap();
        assert!(live.events.next_output().await.is_none());
    }
    #[tokio::test]
    async fn a_lost_backend_reports_one_error_and_releases_admission() {
        let (mut live, _input, output, released) = fake();
        drop(output);
        tokio::time::timeout(Duration::from_secs(5), released)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(live.events.next_output().await, Some(RealtimeOutput::Failed { message }) if message.contains("backend closed"))
        );
        assert!(live.events.next_output().await.is_none());
        assert!(live.audio.send(RealtimeInput::Commit).await.is_err());
    }
}
