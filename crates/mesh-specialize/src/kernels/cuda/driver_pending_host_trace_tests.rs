use super::*;
use std::fs::File;
#[test]
fn actual_writer_orders_nested_begin_and_return_and_rejects_nested_owner() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("trace");
    let scope = Scope::install(Box::new(File::create(&path).unwrap())).unwrap();
    assert!(Scope::install(Box::new(std::io::sink())).is_err());
    call("body", None, None, Some(2047), || {
        call("launch", Some("kernel"), Some([1, 2, 3]), None, || Ok(()))
    })
    .unwrap();
    assert!(
        call::<()>("failed", None, None, None, || Err(
            std::io::Error::from_raw_os_error(7).into()
        ))
        .is_err()
    );
    drop(scope);
    let events: Vec<serde_json::Value> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        events
            .iter()
            .map(|e| (e["seq"].as_u64().unwrap(), e["call"].as_u64().unwrap()))
            .collect::<Vec<_>>(),
        [(1, 1), (2, 2), (3, 2), (4, 1), (5, 5), (6, 5)]
    );
    assert!(events[0]["elapsed_return"].is_null());
    assert_eq!(events[2]["ok"], true);
    assert_eq!(events[5]["ok"], false);
    assert!(events[5]["error"].is_string());
    assert!(events[2]["error"].is_null());
    assert_eq!(events[1]["grid"], serde_json::json!([1, 2, 3]));
    assert_eq!(events[0]["rows"], 2047);
    assert!(
        events[2]["elapsed_return"].as_f64().unwrap()
            >= events[2]["elapsed_begin"].as_f64().unwrap()
    );
}
#[test]
fn disabled_does_not_write_and_real_write_error_preserves_original_failure() {
    let directory = tempfile::tempdir().unwrap();
    assert_eq!(call("disabled", None, None, None, || Ok(9)).unwrap(), 9);
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
    let path = directory.path().join("file");
    std::fs::write(&path, b"").unwrap();
    let readonly = File::open(&path).unwrap();
    let scope = Scope::install(Box::new(File::create(&path).unwrap())).unwrap();
    let error = call::<()>("failure", None, None, None, || {
        ACTIVE.with_borrow_mut(|active| active.as_mut().unwrap().output = Box::new(readonly));
        Err(std::io::Error::from_raw_os_error(17).into())
    })
    .unwrap_err();
    assert_eq!(
        error
            .root_cause()
            .downcast_ref::<std::io::Error>()
            .unwrap()
            .raw_os_error(),
        Some(17)
    );
    assert!(call("write_failure", None, None, None, || Ok(())).is_err());
    drop(scope);
    assert_eq!(std::fs::read_to_string(path).unwrap().lines().count(), 1);
}
