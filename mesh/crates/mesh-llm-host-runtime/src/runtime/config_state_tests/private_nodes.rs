use super::*;

#[test]
fn a_private_node_list_change_applies_live_and_is_written() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    let mut state = ConfigState::load(&path).expect("load");
    let mut config = state.config().clone();
    config.private.nodes = vec!["ab".repeat(32)];

    match state.apply_with_live_logging(config, 0) {
        ApplyResult::Applied { apply_mode, .. } => {
            assert_eq!(apply_mode, ConfigApplyMode::Live);
        }
        other => panic!("expected a live apply, got {other:?}"),
    }
    let written = mesh_llm_config::load_config(Some(&path)).expect("written config");
    assert_eq!(written.private.nodes, vec!["ab".repeat(32)]);
}

#[test]
fn an_apply_from_a_stale_snapshot_keeps_the_files_private_list() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    std::fs::write(
        &path,
        format!("[private]\nnodes = [\"{}\"]\n", "ab".repeat(32)),
    )
    .unwrap();
    let mut state = ConfigState::load(&path).expect("load");
    let stale = state.config().clone();
    // `mesh-llm private remove` empties the list behind the state's back.
    std::fs::write(&path, "[private]\nnodes = []\n").unwrap();

    let mut unrelated = stale;
    unrelated.gpu.assignment = GpuAssignment::Pinned;
    assert!(matches!(
        state.apply_with_live_logging(unrelated, 0),
        ApplyResult::Applied { .. }
    ));

    let written = mesh_llm_config::load_config(Some(&path)).expect("written config");
    assert!(written.private.nodes.is_empty(), "{:?}", written.private);
    assert_eq!(written.gpu.assignment, GpuAssignment::Pinned);
}

#[test]
fn a_cli_edit_waits_for_a_pending_apply_and_is_kept() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    std::fs::write(
        &path,
        format!("[private]\nnodes = [\"{}\"]\n", "ab".repeat(32)),
    )
    .unwrap();
    let mut state = ConfigState::load(&path).expect("load");
    let mut unrelated = state.config().clone();
    unrelated.gpu.assignment = GpuAssignment::Pinned;
    let pending = match state.prepare_apply(unrelated, 0) {
        ConfigApplyPreparation::Pending(pending) => pending,
        other => panic!("expected a pending apply, got {other:?}"),
    };

    // `mesh-llm private remove` empties the list while the apply is pending.
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let cli_path = path.clone();
    let cli = std::thread::spawn(move || {
        mesh_llm_config::ConfigStore::open(&cli_path)
            .edit_preserving(|document| {
                document.remove("private");
                Ok(())
            })
            .expect("cli edit");
        done_tx.send(()).unwrap();
    });
    assert!(
        done_rx
            .recv_timeout(std::time::Duration::from_millis(300))
            .is_err(),
        "the edit must wait for the pending apply's write"
    );

    let persistence = pending.persist();
    assert!(matches!(
        state.finish_apply(*pending, persistence),
        ApplyResult::Applied { .. }
    ));
    cli.join().unwrap();

    let written = mesh_llm_config::load_config(Some(&path)).expect("written config");
    assert!(written.private.nodes.is_empty(), "{:?}", written.private);
    assert_eq!(written.gpu.assignment, GpuAssignment::Pinned);
}

#[test]
fn an_apply_is_refused_when_the_file_cannot_be_read() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    std::fs::write(
        &path,
        format!("[private]\nnodes = [\"{}\"]\n", "ab".repeat(32)),
    )
    .unwrap();
    let mut state = ConfigState::load(&path).expect("load");
    let broken = "[private]\nnodes = [\"not-a-node\"]\n";
    std::fs::write(&path, broken).unwrap();

    let mut unrelated = state.config().clone();
    unrelated.gpu.assignment = GpuAssignment::Pinned;
    match state.apply_with_live_logging(unrelated, 0) {
        ApplyResult::PersistError(error) => {
            assert!(
                error.contains("cannot read the current config file"),
                "{error}"
            );
        }
        other => panic!("expected the apply to be refused, got {other:?}"),
    }
    assert_eq!(std::fs::read_to_string(&path).unwrap(), broken);
    assert_eq!(state.revision(), 0);
}

#[test]
fn a_hand_edit_made_while_an_apply_is_pending_is_not_written_over() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    std::fs::write(
        &path,
        format!("[private]\nnodes = [\"{}\"]\n", "ab".repeat(32)),
    )
    .unwrap();
    let mut state = ConfigState::load(&path).expect("load");
    let mut unrelated = state.config().clone();
    unrelated.gpu.assignment = GpuAssignment::Pinned;
    let pending = match state.prepare_apply(unrelated, 0) {
        ConfigApplyPreparation::Pending(pending) => pending,
        other => panic!("expected a pending apply, got {other:?}"),
    };

    // A text editor removes the node without taking the config lock.
    let hand_edit = "[private]\nnodes = []\n";
    std::fs::write(&path, hand_edit).unwrap();

    let persistence = pending.persist();
    match state.finish_apply(*pending, persistence) {
        ApplyResult::PersistError(error) => {
            assert!(error.contains("changed while this apply"), "{error}");
        }
        other => panic!("expected the apply to be refused, got {other:?}"),
    }
    assert_eq!(std::fs::read_to_string(&path).unwrap(), hand_edit);
    assert_eq!(state.revision(), 0);
}

#[test]
fn private_edits_cannot_mask_other_changes_or_override_a_competing_draft() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    let original = "[gpu]\nparallel = 1\n";
    std::fs::write(&path, original).unwrap();
    let mut state = ConfigState::load(&path).unwrap();
    for (parallel, change_private) in [(2, false), (1, true)] {
        let edited = format!(
            "[gpu]\nparallel = {parallel}\n[private]\nnodes = [\"{}\"]\n",
            "ab".repeat(32)
        );
        std::fs::write(&path, &edited).unwrap();
        let mut draft = state.config().clone();
        if change_private {
            draft.private.nodes.push("cd".repeat(32));
        }
        assert!(matches!(
            state.apply(draft, 0),
            ApplyResult::RevisionConflict {
                current_revision: 0
            }
        ));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), edited);
    }
}

#[test]
fn missing_unreadable_and_deleted_files_are_distinct() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    let mut state = ConfigState::load(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    assert!(matches!(
        state.apply(state.config().clone(), 0),
        ApplyResult::PersistError(_)
    ));
    std::fs::remove_dir(&path).unwrap();
    std::fs::write(&path, "").unwrap();
    assert!(matches!(
        state.apply(state.config().clone(), 0),
        ApplyResult::RevisionConflict { .. }
    ));
    let mut state = ConfigState::load(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        state.apply(state.config().clone(), 0),
        ApplyResult::RevisionConflict { .. }
    ));
    assert!(!path.exists());
}

#[test]
fn an_in_memory_apply_needs_no_disk_baseline() {
    let mut state = ConfigState::in_memory(MeshConfig::default());
    let mut draft = state.config().clone();
    draft.gpu.parallel = Some(2);
    assert!(matches!(
        state.apply(draft, 0),
        ApplyResult::Applied { revision: 1, .. }
    ));
    assert_eq!(state.config().gpu.parallel, Some(2));
}
