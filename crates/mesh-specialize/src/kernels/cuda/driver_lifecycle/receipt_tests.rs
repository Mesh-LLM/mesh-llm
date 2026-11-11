use super::*;
use crate::kernels::driver_lifecycle::{Observer, Ownership};
use anyhow::anyhow;

fn complete() -> Checkpoints {
    Checkpoints {
        before_request_live: Some(3),
        prefill_state_owner: true,
        prefill_storage_bytes: 4096,
        output_tokens: 16,
        expected_output_tokens: 16,
        cursor_ok: true,
        state_owner_expired: true,
        readers_retired: true,
    }
}

/// One context with one buffer, fully released; `free` and `destroy` are CUDA results.
fn scoped(free: i32, destroy: i32) -> Observer {
    let observer = Observer::default();
    let owner = Ownership::acquired_context(observer.clone());
    owner.acquired_buffer(0x1000);
    owner.freed_buffer(0x1000, free);
    owner.destroyed_context(destroy);
    observer
}

#[test]
fn clean_successful_request_passes() {
    let receipt = build(&scoped(0, 0), &complete(), &Ok(()));
    assert_eq!(receipt["passed"], true, "{receipt:#}");
    assert_eq!(receipt["live_total"], 0);
    assert_eq!(receipt["owner_expired"], true);
    assert_eq!(
        receipt["post_drop"]["exercised"],
        json!(["context", "buffer"])
    );
}

#[test]
fn operation_error_never_passes() {
    let receipt = build(&scoped(0, 0), &complete(), &Err(anyhow!("decode failed")));
    assert_eq!(receipt["passed"], false);
    assert_eq!(receipt["operation_error"], "decode failed");
}

#[test]
fn failed_free_keeps_ownership_live_and_fails() {
    let receipt = build(&scoped(700, 0), &complete(), &Ok(()));
    assert_eq!(receipt["passed"], false);
    assert_eq!(receipt["live_total"], 1);
    assert_eq!(
        receipt["post_drop"]["counts"]["buffer"]["failed_releases"],
        1
    );
}

#[test]
fn context_destroy_failure_fails() {
    let receipt = build(&scoped(0, 201), &complete(), &Ok(()));
    assert_eq!(receipt["passed"], false);
    assert_eq!(
        receipt["post_drop"]["context_destroy_results"],
        json!([201])
    );
}

#[test]
fn omitted_release_fails() {
    let observer = Observer::default();
    let owner = Ownership::acquired_context(observer.clone());
    owner.acquired_buffer(0x2000);
    owner.destroyed_context(0);
    let receipt = build(&observer, &complete(), &Ok(()));
    assert_eq!(receipt["passed"], false);
    assert_eq!(receipt["live_total"], 1);
}

#[test]
fn omitted_acquisition_is_an_unknown_release_and_fails() {
    let observer = Observer::default();
    let owner = Ownership::acquired_context(observer.clone());
    owner.acquired_buffer(0x3000);
    owner.freed_buffer(0x3000, 0);
    owner.freed_buffer(0x4000, 0);
    owner.destroyed_context(0);
    let receipt = build(&observer, &complete(), &Ok(()));
    assert_eq!(receipt["passed"], false);
    assert!(
        !receipt["post_drop"]["cleanup_errors"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn every_checkpoint_is_required() {
    let observer = scoped(0, 0);
    let breaks: [fn(&mut Checkpoints); 8] = [
        |c| c.before_request_live = None,
        |c| c.prefill_state_owner = false,
        |c| c.prefill_storage_bytes = 0,
        |c| c.output_tokens = 15,
        |c| {
            c.output_tokens = 1;
            c.expected_output_tokens = 1;
        },
        |c| c.cursor_ok = false,
        |c| c.state_owner_expired = false,
        |c| c.readers_retired = false,
    ];
    for (index, broken) in breaks.iter().enumerate() {
        let mut checkpoints = complete();
        broken(&mut checkpoints);
        let receipt = build(&observer, &checkpoints, &Ok(()));
        assert_eq!(receipt["passed"], false, "checkpoint {index} not enforced");
        assert_eq!(receipt["checkpoints"]["held"], false);
    }
}

#[test]
fn unexercised_ledger_cannot_pass() {
    let receipt = build(&Observer::default(), &complete(), &Ok(()));
    assert_eq!(receipt["passed"], false);
}

#[test]
fn recorded_cleanup_error_fails_even_when_balanced() {
    let observer = scoped(0, 0);
    observer.error("restore prior CUDA context", "fixture");
    let receipt = build(&observer, &complete(), &Ok(()));
    assert_eq!(receipt["passed"], false);
}

#[test]
fn path_rules_and_exclusive_write() {
    assert!(path_from(None).unwrap().is_none());
    assert!(path_from(Some("relative/receipt.json")).is_err());
    let dir = std::env::temp_dir().join(format!("lifetime-receipt-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("receipt.json");
    let _ = std::fs::remove_file(&target);
    assert!(path_from(Some(dir.join("missing/receipt.json").to_str().unwrap())).is_err());
    let path = path_from(Some(target.to_str().unwrap())).unwrap().unwrap();
    write(&path, &json!({"schema": SCHEMA})).unwrap();
    assert!(path_from(Some(target.to_str().unwrap())).is_err());
    assert!(
        write(&path, &json!({})).is_err(),
        "existing receipt must not be overwritten"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn recording_collects_updates_only_inside_its_scope() {
    record(|c| c.cursor_ok = true);
    let ((), recorded) = recording(|| record(|c| c.output_tokens = 7));
    assert_eq!(recorded.output_tokens, 7);
    assert!(!recorded.cursor_ok, "update outside the scope leaked in");
    let ((), after) = recording(|| ());
    assert_eq!(
        after.output_tokens, 0,
        "scope state persisted across recordings"
    );
}
