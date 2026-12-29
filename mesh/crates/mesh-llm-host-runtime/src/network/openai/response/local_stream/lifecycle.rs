//! Report a direct execution to the same observers as the loopback frontend.
use super::RouteAttemptResult;
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::lifecycle::{
    InferenceBackendOperation as Operation, InferenceFailure, InferenceFrontendRoute,
    InferenceLifecycleContext as Context, InferenceLifecycleEvent as Event,
    InferenceLifecycleObserver, InferenceRequestMethod, InferenceTerminalResult as Terminal,
    InferenceUsage,
};
use std::sync::Arc;

pub(super) struct LocalExecution {
    observer: Option<Arc<dyn InferenceLifecycleObserver>>,
    context: Context,
    operation: Operation,
}

impl LocalExecution {
    pub(super) fn start(id: RequestId, model: &str, stream: bool) -> Self {
        let observer = crate::plugin::inference_observation::adapter::observe_frontend(
            crate::network::openai::runtime_events::compose_lifecycle_observer(
                crate::logging_runtime_state().and_then(|state| state.openai_lifecycle_observer()),
            ),
            model,
        );
        Self::begin(id, stream, observer)
    }

    fn begin(
        id: RequestId,
        stream: bool,
        observer: Option<Arc<dyn InferenceLifecycleObserver>>,
    ) -> Self {
        let context = Context::new(
            id.as_uuid().into(),
            InferenceRequestMethod::Post,
            InferenceFrontendRoute::ChatCompletions,
        );
        let operation = if stream {
            Operation::ChatCompletionStream
        } else {
            Operation::ChatCompletion
        };
        if let Some(sink) = &observer {
            sink.observe(&Event::Admitted {
                context: context.clone(),
            });
            sink.observe(&Event::BackendDispatched {
                context: context.clone(),
                operation,
            });
        }
        Self {
            observer,
            context,
            operation,
        }
    }

    fn cancel(&self, observer: &dyn InferenceLifecycleObserver) {
        // Release the child reservation before the request leaves the observers.
        observer.observe(&Event::BackendTerminal {
            context: self.context.clone(),
            operation: self.operation,
            result: Terminal::Failed {
                status_code: 499,
                failure: InferenceFailure::Cancelled,
            },
        });
        observer.observe(&Event::RequestCancelled {
            context: self.context.clone(),
        });
    }

    pub(super) fn finish(
        mut self,
        outcome: Option<&RouteAttemptResult>,
        mut exchange_id: Option<String>,
    ) {
        let Some(observer) = self.observer.take() else {
            return;
        };
        let context = self.context.clone();
        let operation = self.operation;
        let streaming = operation == Operation::ChatCompletionStream;
        if streaming && let Some(exchange_id) = exchange_id.take() {
            observer.observe(&Event::ExchangeIdentified {
                context: context.clone(),
                exchange_id,
            });
        }
        let result = match outcome {
            Some(RouteAttemptResult::Delivered {
                status_code, usage, ..
            }) if *status_code < 400 => {
                if let Some(usage) = usage {
                    if !streaming {
                        let count = |value: u64| value.min(u64::from(u32::MAX)) as u32;
                        if let (Some(prompt), Some(completion), Some(total)) = (
                            usage.prompt_tokens,
                            usage.completion_tokens,
                            usage.total_tokens,
                        ) {
                            observer.observe(&Event::ResponseCompleted {
                                context: context.clone(),
                                operation,
                                usage: InferenceUsage {
                                    prompt_tokens: count(prompt),
                                    cached_tokens: usage.cached_prompt_tokens.map(count),
                                    completion_tokens: count(completion),
                                    total_tokens: count(total),
                                },
                            });
                        }
                    }
                    Terminal::CompletedWithUsage {
                        status_code: *status_code,
                        usage: *usage,
                    }
                } else {
                    Terminal::Completed {
                        status_code: *status_code,
                    }
                }
            }
            Some(RouteAttemptResult::ClientDisconnected) | None => {
                self.cancel(observer.as_ref());
                return;
            }
            Some(RouteAttemptResult::RetryableTimeout) => Terminal::Failed {
                status_code: 504,
                failure: InferenceFailure::Timeout,
            },
            Some(RouteAttemptResult::Delivered { status_code, .. }) => Terminal::Failed {
                status_code: *status_code,
                failure: InferenceFailure::Backend,
            },
            _ => Terminal::Failed {
                status_code: 502,
                failure: InferenceFailure::Backend,
            },
        };
        observer.observe(&Event::BackendTerminal {
            context: context.clone(),
            operation,
            result,
        });
        if streaming {
            observer.observe(&Event::StreamTerminal { context, result });
        } else {
            observer.observe(&Event::NonStreamTerminal {
                context,
                result,
                exchange_id,
            });
        }
    }
}

impl Drop for LocalExecution {
    fn drop(&mut self) {
        if let Some(observer) = self.observer.as_deref() {
            self.cancel(observer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)]
    struct Recorder(std::sync::Mutex<Vec<Event>>);
    impl InferenceLifecycleObserver for Recorder {
        fn observe(&self, event: &Event) {
            self.0.lock().unwrap().push(event.clone());
        }
    }

    #[test]
    fn cancellation_ends_the_backend_before_releasing_the_request() {
        let cancellations: [fn(LocalExecution); 3] = [
            drop,
            |execution| execution.finish(None, None),
            |execution| execution.finish(Some(&RouteAttemptResult::ClientDisconnected), None),
        ];
        for stream in [false, true] {
            for cancel in cancellations {
                let recorder = Arc::new(Recorder::default());
                cancel(LocalExecution::begin(
                    RequestId::new(),
                    stream,
                    Some(recorder.clone()),
                ));
                let events = recorder.0.lock().unwrap();
                assert!(matches!(
                    events.as_slice(),
                    [
                        Event::Admitted { .. },
                        Event::BackendDispatched { operation, context },
                        Event::BackendTerminal {
                            operation: ended,
                            context: backend,
                            result: Terminal::Failed {
                                status_code: 499,
                                failure: InferenceFailure::Cancelled,
                            },
                        },
                        Event::RequestCancelled { context: request },
                    ] if operation == ended && backend.request_id == context.request_id
                        && request.request_id == context.request_id
                ));
            }
        }
    }

    #[test]
    fn a_direct_stream_reports_one_execution_and_its_usage() {
        let recorder = Arc::new(Recorder::default());
        let execution = LocalExecution::begin(RequestId::new(), true, Some(recorder.clone()));
        let usage = mesh_llm_events::logging::events::TokenUsage {
            completion_tokens: Some(4),
            ..Default::default()
        };
        execution.finish(
            Some(&RouteAttemptResult::Delivered {
                status_code: 200,
                usage: Some(usage),
                cache_cost: None,
                output_digests: Default::default(),
            }),
            Some("stream-id".into()),
        );
        let events = recorder.0.lock().unwrap();
        assert!(matches!(
            events.as_slice(),
            [
                Event::Admitted { .. },
                Event::BackendDispatched { .. },
                Event::ExchangeIdentified { exchange_id, .. },
                Event::BackendTerminal { .. },
                Event::StreamTerminal {
                    result: Terminal::CompletedWithUsage { usage: reported, .. },
                    ..
                }
            ] if exchange_id == "stream-id" && *reported == usage
        ));
    }
}
