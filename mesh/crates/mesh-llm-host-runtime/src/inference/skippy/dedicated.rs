use super::*;

pub(crate) fn load_laya_model(
    path: &Path,
    device: Option<&str>,
) -> Result<Arc<skippy_runtime::LayaModel>> {
    crate::system::native_runtime_requirement::ensure_native_runtime_available()?;
    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    Ok(Arc::new(skippy_runtime::LayaModel::open(
        path, threads, device,
    )?))
}

pub(crate) fn start_laya_http_on(
    model_id: &str,
    model: Arc<skippy_runtime::LayaModel>,
    bind_addr: std::net::SocketAddr,
) -> SkippyHttpHandle {
    let lifecycle_observer = crate::plugin::inference_observation::adapter::observe_frontend(
        crate::network::openai::runtime_events::compose_lifecycle_observer(
            crate::logging_runtime_state().and_then(|state| state.openai_lifecycle_observer()),
        ),
        model_id,
    );
    // The decision backend already answers `system_one` in process, so the
    // typed task API reaches it without a loopback call.
    let backend: Arc<dyn InferenceBackend> =
        Arc::new(skippy_serving::LayaSystemOneBackend::new(model_id, model));
    let server = skippy_serving::start_openai_backend_with_lifecycle_observer(
        bind_addr,
        backend.clone(),
        lifecycle_observer,
    );
    SkippyHttpHandle {
        port: bind_addr.port(),
        native_backend: Some(backend),
        task_executor: None,
        server,
    }
}

pub(crate) fn load_speech_recognition_model(
    path: &Path,
    device: Option<&str>,
) -> Result<Arc<skippy_runtime::SpeechRecognitionModel>> {
    crate::system::native_runtime_requirement::ensure_native_runtime_available()?;
    Ok(Arc::new(skippy_runtime::SpeechRecognitionModel::open(
        path, device,
    )?))
}

pub(crate) fn start_speech_recognition_http_on(
    model_id: &str,
    model: Arc<skippy_runtime::SpeechRecognitionModel>,
    concurrency: usize,
    bind_addr: std::net::SocketAddr,
) -> SkippyHttpHandle {
    let lifecycle_observer = crate::plugin::inference_observation::adapter::observe_frontend(
        crate::network::openai::runtime_events::compose_lifecycle_observer(
            crate::logging_runtime_state().and_then(|state| state.openai_lifecycle_observer()),
        ),
        model_id,
    );
    let backend: Arc<dyn InferenceBackend> = Arc::new(
        skippy_serving::SpeechRecognitionBackend::new(model_id, model, concurrency),
    );
    let server = skippy_serving::start_openai_backend_with_lifecycle_observer(
        bind_addr,
        backend.clone(),
        lifecycle_observer,
    );
    SkippyHttpHandle {
        port: bind_addr.port(),
        native_backend: Some(backend),
        task_executor: None,
        server,
    }
}

#[cfg(feature = "onnx-task-runtime")]
pub(crate) fn start_onnx_http_on(
    models: &skippy_api::serving::managed::ManagedModels,
    bind_addr: std::net::SocketAddr,
) -> SkippyHttpHandle {
    use skippy_api::serving::onnx;

    let backend = models.backend();
    let pdfium = std::env::var_os("ONNX_PDFIUM_LIBRARY")
        .filter(|path| !path.is_empty())
        .map(std::path::PathBuf::from);
    let mut router = onnx::managed_router(models.clone(), pdfium, onnx::DEFAULT_MAX_BYTES);
    for (legacy, target) in [
        ("/mesh/v1/documents/ocr", "/v1/documents/ocr"),
        ("/mesh/v1/images/similarity", "/skippy/v1/images/similarity"),
        ("/mesh/v1/images/depth", "/skippy/v1/images/depth"),
    ] {
        let target_router = router.clone();
        router = router.route(
            legacy,
            axum::routing::post(move |mut request: axum::extract::Request| async move {
                use tower::ServiceExt;
                *request.uri_mut() = http::Uri::from_static(target);
                target_router
                    .oneshot(request)
                    .await
                    .unwrap_or_else(|never| match never {})
            }),
        );
    }
    // The typed task API runs the same router, so a caller in this process and
    // an HTTP caller reach one table with one set of upload limits.
    let task_executor: Option<
        Arc<dyn crate::mesh::native_inference::task_executor::NativeTaskExecutor>,
    > = Some(Arc::new(OnnxTaskExecutor::new(router.clone())));
    let server = skippy_serving::embedded::start_inference_router(bind_addr, router);
    SkippyHttpHandle {
        port: bind_addr.port(),
        native_backend: Some(backend),
        task_executor,
        server,
    }
}
