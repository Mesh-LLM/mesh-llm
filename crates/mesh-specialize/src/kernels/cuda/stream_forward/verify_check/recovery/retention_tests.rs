use super::*;
use crate::kernels::stream_verify_check::recovery_report::Status;
use crate::kernels::stream_verify_check::{
    recovery_capture_contract::{Layout, SIZES},
    recovery_expectations, recovery_record_payload,
};

fn capture(layout: &Layout) -> Vec<u8> {
    let mut bytes = vec![255; layout.stride];
    for (offset, size) in layout.offsets.iter().zip(SIZES) {
        bytes[*offset..*offset + size].fill(0);
    }
    bytes
}

#[test]
fn early_capture_guard_failure_retains_unvalidated_raw_bytes() {
    let layout = Layout::new().unwrap();
    let mut raw = capture(&layout);
    raw[0] = 7;
    let primary = layout.check_layer(&raw).unwrap_err();
    let mut report = Report::default();
    let mut evidence = Evidence::new(0);
    evidence.add("capture", Ok(raw.clone()));

    let primary = retain(&mut report, primary, Ok(evidence.value()));
    report.finish(Err(primary));

    assert_eq!(report.status, Status::Invalid);
    let kept = &report.first_failure.as_ref().unwrap()["available_raw"][0]["little_endian_hex"];
    assert_eq!(hex::decode(kept.as_str().unwrap()).unwrap(), raw);
    assert_eq!(report.not_run, 192);
}

#[test]
fn early_reference_failure_retains_capture_and_independent_available_reads() {
    let layout = Layout::new().unwrap();
    let mut raw = capture(&layout);
    raw[layout.offsets[5]..layout.offsets[5] + 2].copy_from_slice(&0x4000_u16.to_le_bytes());
    let primary = recovery_expectations::derive(&layout, &raw).err().unwrap();
    let original = format!("{primary:#}");
    let mut evidence = Evidence::new(1);
    let mut report = Report::default();
    evidence.add("capture", Ok(raw));
    evidence.add("actual_state", Err(anyhow::anyhow!("state read")));
    evidence.add("actual_history", Ok(vec![0, 128]));
    evidence.add("record", Err(anyhow::anyhow!("record read")));

    let primary = retain(&mut report, primary, Ok(evidence.value()));
    report.finish(Err(primary));

    assert_eq!(report.cause.as_deref(), Some(original.as_str()));
    assert_eq!(report.status, Status::Invalid);
    assert_eq!(
        report.first_failure.as_ref().unwrap()["available_raw"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let secondary = report.retention_error.unwrap();
    assert!(secondary.contains("state read") && secondary.contains("record read"));
}

#[test]
fn early_record_padding_failure_retains_full_record_without_revalidation() {
    let offsets = [0, 16, 32, 48, 64, 80];
    let sizes = [4, 2, 4, 4, 4, 2];
    let raw = vec![0; 96];
    let primary = recovery_record_payload::check(&raw, &offsets, &sizes).unwrap_err();
    let mut evidence = Evidence::new(0);
    let mut report = Report::default();
    evidence.add("record_with_padding", Ok(raw.clone()));

    let primary = retain(&mut report, primary, Ok(evidence.value()));
    report.finish(Err(primary));

    assert_eq!(report.status, Status::Invalid);
    assert_eq!(
        report.first_failure.unwrap()["available_raw"][0]["little_endian_hex"],
        hex::encode(raw)
    );
}

#[test]
fn retained_bytes_never_exceed_cap_when_available_data_is_too_large() {
    let mut evidence = Evidence::new(0);
    evidence.add("first", Ok(vec![255; 1024]));

    evidence.add("oversized", Ok(vec![0; 32 * 1024 * 1024]));
    let actual = evidence.value();

    assert_eq!(actual["raw_bytes"], 1024);
    assert_eq!(actual["available_raw"].as_array().unwrap().len(), 1);
    assert!(
        actual["retention_error"]
            .as_str()
            .unwrap()
            .contains("32 MiB")
    );
}

#[test]
fn later_retention_error_cannot_replace_first_available_evidence() {
    let mut report = Report::default();
    let first = serde_json::json!({"raw_bytes": 4, "available_raw": ["ffffffff"]});
    let primary = retain(&mut report, anyhow::anyhow!("original"), Ok(first.clone()));
    report.finish(Err(primary));

    let later = retain(
        &mut report,
        anyhow::anyhow!("later"),
        Err(anyhow::anyhow!("later retention")),
    );
    report.finish(Err(later));

    assert_eq!(report.first_failure, Some(first));
    assert_eq!(report.cause.as_deref(), Some("original"));
    assert!(report.retention_error.is_none());
}

#[test]
fn n5_unwritten_early_projection_retains_source_bound_raw_under_cap() {
    use crate::kernels::stream_verify_check::recovery_capture_contract::Width;
    let layout = Layout::for_width(Width::Five).unwrap();
    let mut bytes = vec![255; layout.stride];
    for (&offset, &size) in layout.offsets.iter().zip(layout.width.sizes()).take(10) {
        bytes[offset..offset + size].fill(0);
    }
    let mut report = Report::for_width(Width::Five);
    let primary = recovery_expectations::derive(&layout, &bytes)
        .err()
        .unwrap();
    let mut evidence = Evidence::new(47);
    evidence.add("capture_layer_with_guards", Ok(bytes.clone()));
    evidence.add("actual_state", Ok(vec![0; 3145728]));
    evidence.add("actual_history", Ok(vec![0; 61440]));
    evidence.add("record", Err(anyhow::anyhow!("record read failed")));
    let result = retain(&mut report, primary, Ok(evidence.value()));
    report.finish(Err(result));
    let saved = report.first_failure.unwrap();
    assert_eq!(saved["gdn_ordinal"], 47);
    assert_eq!(saved["physical_layer"], 62);
    assert_eq!(saved["raw_bytes"], layout.stride + 3145728 + 61440);
    assert_eq!(
        hex::decode(
            saved["available_raw"][0]["little_endian_hex"]
                .as_str()
                .unwrap()
        )
        .unwrap(),
        bytes
    );
    assert_eq!(report.status, Status::Invalid);
    assert_eq!(report.not_run, 480);
    assert!(
        report
            .retention_error
            .unwrap()
            .contains("record read failed")
    );
}
