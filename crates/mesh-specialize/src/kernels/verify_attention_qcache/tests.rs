use super::*;

#[test]
fn default_off_explicit_on_and_off() {
    assert_eq!(Mode::parse(None).unwrap(), Mode::Off);
    assert_eq!(Mode::parse(Some(OsStr::new("off"))).unwrap(), Mode::Off);
    assert_eq!(Mode::parse(Some(OsStr::new("on"))).unwrap(), Mode::On);
}

#[test]
fn unknown_values_are_rejected() {
    for value in ["", "ON", "On", "1", "true", "v2", "off ", " on", "auto"] {
        assert!(Mode::parse(Some(OsStr::new(value))).is_err(), "{value:?}");
    }
}

#[cfg(unix)]
#[test]
fn non_unicode_values_are_rejected() {
    use std::os::unix::ffi::OsStrExt;
    assert!(Mode::parse(Some(OsStr::from_bytes(b"on\xff"))).is_err());
}

#[test]
fn first_selection_is_process_fixed() {
    let cache = OnceLock::new();
    assert_eq!(fixed_selection(&cache, || Ok(Mode::On)).unwrap(), Mode::On);
    assert_eq!(
        fixed_selection(&cache, || panic!("selector reread")).unwrap(),
        Mode::On
    );
}

#[test]
fn failed_selection_remains_failed() {
    let cache = OnceLock::new();
    assert!(fixed_selection(&cache, || Mode::parse(Some(OsStr::new("junk")))).is_err());
    assert!(fixed_selection(&cache, || panic!("failed selector reread")).is_err());
}

#[test]
fn prerequisites_are_errors_not_fallbacks() {
    assert!(ensure_prerequisites(KvDtype::Bf16, true, true).is_ok());
    assert!(ensure_prerequisites(KvDtype::Fp8, true, true).is_err());
    assert!(ensure_prerequisites(KvDtype::Bf16, false, true).is_err());
    assert!(ensure_prerequisites(KvDtype::Bf16, true, false).is_err());
    let message = ensure_prerequisites(KvDtype::Fp8, true, true)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains(ENV) && message.contains("BF16"),
        "{message}"
    );
}

#[test]
fn eager_dispatch_needs_rows_2_to_8_and_past_4096() {
    for rows in 0..=10 {
        for past in [0, 1, 4095, 4096, 8192, 32767] {
            assert_eq!(
                uses(rows, past, false),
                (2..=8).contains(&rows) && past >= 4096,
                "rows {rows} past {past}"
            );
        }
    }
}

#[test]
fn captured_graph_keeps_qcache_for_every_verify_row_count() {
    for rows in 2..=8 {
        assert!(uses(rows, 0, true));
    }
    assert!(!uses(1, 0, true) && !uses(9, 0, true));
}

#[test]
fn graph_replays_only_where_qcache_is_admitted() {
    for rows in 2..=8 {
        assert!(!graph_admits(rows, 0));
        assert!(!graph_admits(rows, 4095));
        assert!(graph_admits(rows, 4096));
        assert!(graph_admits(rows, 32767));
    }
    assert!(graph_admits(1, 0) && graph_admits(9, 0));
}

#[test]
fn launch_admission_mirrors_the_device_contract() {
    assert!(ensure_launch(5, 4096, 40960, 85).is_ok());
    assert!(ensure_launch(8, 40952, 40960, 85).is_ok());
    assert!(ensure_launch(8, 40953, 40960, 85).is_err());
    assert!(ensure_launch(1, 8192, 40960, 85).is_err());
    assert!(ensure_launch(9, 8192, 40960, 85).is_err());
    assert!(ensure_launch(5, 4095, 40960, 85).is_err());
    assert!(ensure_launch(5, 8192, 40960, 84).is_err());
    assert!(ensure_launch(5, 8192, 40960, 0).is_err());
    assert!(ensure_launch(5, 8192, 40960, 513).is_err());
    assert!(ensure_launch(5, 8192, 262_145, 85).is_err());
}

#[test]
fn dynamic_shared_is_kv_window_plus_query_cache() {
    assert_eq!(SHARED_BYTES, 3 * 16384 + 8 * 6 * 512);
}
