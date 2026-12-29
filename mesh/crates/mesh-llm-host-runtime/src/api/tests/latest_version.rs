#[tokio::test]
async fn test_console_latest_version_check_sends_no_request_when_turned_off() {
    let state = build_test_mesh_api().await;
    state.set_update_check(false).await;

    watch_latest_version(state.clone(), || async {
        panic!("the release check must not run");
    })
    .await;

    assert_eq!(state.inner.lock().await.latest_version, None);
}

/// A node can stay up for weeks, and can start before the network is up.
#[tokio::test]
async fn test_console_latest_version_check_runs_daily_and_sooner_after_a_failure() {
    let state = build_test_mesh_api().await;
    let answers = std::sync::Mutex::new(std::collections::VecDeque::from([
        None,
        None,
        Some("0.0.1"),
        None,
        Some("999.0.0"),
    ]));
    let (checked_tx, mut checked_rx) = mpsc::unbounded_channel();
    tokio::time::pause();
    let started = tokio::time::Instant::now();
    let checks = tokio::spawn(watch_latest_version(state.clone(), move || {
        checked_tx
            .send(started.elapsed())
            .expect("the test listens until it aborts the checks");
        let answer = answers.lock().unwrap().pop_front().flatten();
        async move { answer.map(str::to_string) }
    }));

    let mut minutes_waited = Vec::new();
    let mut previous = Duration::ZERO;
    for _ in 0..6 {
        let checked = checked_rx.recv().await.expect("the checks keep running");
        minutes_waited.push((checked - previous).as_secs() / 60);
        previous = checked;
    }
    checks.abort();

    assert_eq!(minutes_waited, [0, 5, 10, 24 * 60, 5, 24 * 60]);
    assert_eq!(
        state.inner.lock().await.latest_version.as_deref(),
        Some("999.0.0")
    );
}
