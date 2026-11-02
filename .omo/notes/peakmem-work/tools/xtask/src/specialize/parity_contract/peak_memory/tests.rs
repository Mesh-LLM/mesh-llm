use super::*;

#[test]
fn sidecar_imports_peak_only_for_matching_process_and_device() {
    let bytes =
        br#"{"process_id":42,"gpu_uuid":"gpu","samples":2,"peak_bytes":125829120,"error":null}"#;
    let peak = parse_sidecar(bytes, 42, "gpu").unwrap();
    assert_eq!(peak, Some(125829120));
    assert!(parse_sidecar(bytes, 12, "gpu").is_err());
    assert!(parse_sidecar(bytes, 42, "other-gpu").is_err());
}

#[test]
fn empty_or_failed_sampling_does_not_claim_actual_memory() {
    for bytes in [
        br#"{"process_id":42,"gpu_uuid":"gpu","samples":0,"peak_bytes":null,"error":null}"#.as_slice(),
        br#"{"process_id":42,"gpu_uuid":"gpu","samples":2,"peak_bytes":125829120,"error":"query failed"}"#.as_slice(),
    ] {
        assert_eq!(parse_sidecar(bytes, 42, "gpu").unwrap(), None);
    }
}

#[test]
fn malformed_or_inconsistent_sidecar_is_rejected() {
    for bytes in [
        b"{}".as_slice(),
        br#"{"process_id":42,"gpu_uuid":"gpu","samples":0,"peak_bytes":1,"error":null}"#.as_slice(),
    ] {
        assert!(parse_sidecar(bytes, 42, "gpu").is_err());
    }
}

#[test]
fn query_uses_only_matching_process_and_converts_mib() {
    let text = "12, 9999\n42, 100\n42, 120\n";
    let peak = parse_query(text, 42).unwrap();
    assert_eq!(peak, Some(120 * 1024 * 1024));
}

#[test]
fn query_without_process_samples_has_no_peak() {
    let peak = parse_query("12, 9999\n", 42).unwrap();
    assert_eq!(peak, None);
    assert_eq!(parse_query("", 42).unwrap(), None);
}

#[test]
fn unavailable_or_overflowing_memory_is_not_a_sample() {
    for text in ["42, N/A", "42, 18446744073709551615", "invalid"] {
        assert!(parse_query(text, 42).is_err());
    }
}
