use super::*;

#[test]
fn default_on_explicit_on_and_off() {
    assert_eq!(Mode::parse(None).unwrap(), Mode::Auto);
    assert_eq!(Mode::parse(Some(OsStr::new("off"))).unwrap(), Mode::Off);
    assert_eq!(Mode::parse(Some(OsStr::new("on"))).unwrap(), Mode::On);
}

#[test]
fn unknown_and_empty_values_are_rejected() {
    for value in [
        "", "ON", "On", "1", "true", "v2", "off ", " on", "auto", "mma",
    ] {
        assert!(Mode::parse(Some(OsStr::new(value))).is_err(), "{value:?}");
    }
}

#[cfg(unix)]
#[test]
fn non_unicode_values_are_rejected() {
    use std::os::unix::ffi::OsStrExt;
    let error = Mode::parse(Some(OsStr::from_bytes(b"on\xff"))).unwrap_err();
    assert!(error.to_string().contains(ENV), "{error}");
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
    assert!(ensure_prerequisites(KvDtype::Bf16, true, false).is_ok());
    assert!(ensure_prerequisites(KvDtype::Fp8, true, false).is_err());
    assert!(ensure_prerequisites(KvDtype::Bf16, false, false).is_err());
    assert!(ensure_prerequisites(KvDtype::Bf16, true, true).is_err());
}

#[test]
fn prerequisite_errors_name_the_conflicting_setting() {
    let fp8 = ensure_prerequisites(KvDtype::Fp8, true, false)
        .unwrap_err()
        .to_string();
    assert!(fp8.contains(ENV) && fp8.contains("BF16"), "{fp8}");
    let split = ensure_prerequisites(KvDtype::Bf16, false, false)
        .unwrap_err()
        .to_string();
    assert!(split.contains(ENV) && split.contains("fine"), "{split}");
    let qcache = ensure_prerequisites(KvDtype::Bf16, true, true)
        .unwrap_err()
        .to_string();
    assert!(
        qcache.contains(ENV) && qcache.contains(super::super::verify_attention_qcache::ENV),
        "{qcache}"
    );
}

#[test]
fn dispatch_covers_rows_2_to_5_at_any_past() {
    for rows in 0..=10 {
        assert_eq!(uses(rows), (2..=5).contains(&rows), "rows {rows}");
    }
}

#[test]
fn launch_admission_mirrors_the_device_contract() {
    assert!(ensure_launch(5, 0, 40960, 85).is_ok());
    assert!(ensure_launch(2, 32762, 40960, 85).is_ok());
    assert!(ensure_launch(5, 40955, 40960, 85).is_ok());
    assert!(ensure_launch(5, 40956, 40960, 85).is_err());
    assert!(ensure_launch(1, 8192, 40960, 85).is_err());
    assert!(ensure_launch(6, 8192, 40960, 85).is_err());
    assert!(ensure_launch(5, 8192, 40960, 0).is_err());
    assert!(ensure_launch(5, 8192, 40960, 84).is_err());
    assert!(ensure_launch(5, 8192, 40960, 257).is_err());
    assert!(ensure_launch(5, 8192, 40960, 513).is_err());
    assert!(ensure_launch(5, 8192, 262_145, 85).is_err());
    assert!(ensure_launch(5, 8192, 0, 85).is_err());
}

#[test]
fn capture_slots_cover_every_live_partition() {
    for capacity in [5, 63, 64, 65, 512, 8192, 32767, 40960, 262144] {
        let reserved = slots(capacity);
        for live in 1..=capacity {
            let keys = (live.div_ceil(SPLIT_TARGET).div_ceil(32) * 32).max(64);
            assert!(live.div_ceil(keys) <= reserved);
        }
    }
}

#[test]
fn grouped_partition_has_ninfer_key_rounding() {
    for (live, keys, active) in [(512_usize, 64, 8), (8192, 128, 64), (32767, 416, 79)] {
        let chunk = (live.div_ceil(SPLIT_TARGET).div_ceil(32) * 32).max(64);
        assert_eq!(chunk, keys);
        assert_eq!(live.div_ceil(chunk), active);
    }
}

#[test]
fn auto_selects_only_where_prerequisites_hold_and_on_stays_strict() {
    assert!(selected(Mode::Auto, KvDtype::Bf16, true, false).unwrap());
    assert!(!selected(Mode::Auto, KvDtype::Fp8, true, false).unwrap());
    assert!(!selected(Mode::Auto, KvDtype::Bf16, false, false).unwrap());
    assert!(!selected(Mode::Auto, KvDtype::Bf16, true, true).unwrap());
    assert!(selected(Mode::On, KvDtype::Bf16, true, false).unwrap());
    assert!(selected(Mode::On, KvDtype::Fp8, true, false).is_err());
    assert!(!selected(Mode::Off, KvDtype::Bf16, true, false).unwrap());
}
