use super::*;
use crate::kernels::stream_verify_check::recovery_report::{Report, Status};

fn fixture(layout: &Layout) -> Vec<u8> {
    let mut bytes = vec![255; layout.stride];
    for (&offset, &size) in layout.offsets.iter().zip(layout.width.sizes()) {
        bytes[offset..offset + size].fill(0);
    }
    for row in 0..5 {
        let value = [0x3f80_u16, 0x4000, 0x4040, 0x4080, 0x40a0][row];
        for head in 0..16 {
            for plane in [2, 3] {
                let offset = layout.offsets[plane] + (row * 16 + head) * 128 * 4;
                bytes[offset..offset + 4].copy_from_slice(&1_f32.to_le_bytes());
            }
        }
        for head in 0..48 {
            let offset = layout.offsets[5] + (row * 48 + head) * 2;
            bytes[offset..offset + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
        }
        let values = layout.offsets[4] + row * 20480 + 8192;
        for word in bytes[values..values + 12288].as_chunks_mut::<2>().0 {
            word.copy_from_slice(&value.to_le_bytes());
        }
        let offset = layout.offsets[10] + row * 20480;
        for word in bytes[offset..offset + 20480].as_chunks_mut::<2>().0 {
            word.copy_from_slice(&value.to_le_bytes());
        }
    }
    bytes.copy_within(
        layout.offsets[10] + 40960..layout.offsets[10] + 102400,
        layout.offsets[7],
    );
    bytes
}

#[test]
fn n5_early_rows_determine_prefix_history_when_final_three_rows_are_fixed() {
    let layout = Layout::for_width(Width::Five).unwrap();
    let bytes = fixture(&layout);
    let original = derive(&layout, &bytes).unwrap();
    for row in [0, 1] {
        let mut changed = bytes.clone();
        let offset = layout.offsets[10] + row * 20480;
        changed[offset..offset + 2].copy_from_slice(&0x4100_u16.to_le_bytes());
        let expected = derive(&layout, &changed).unwrap();
        assert_eq!(expected.history[5], original.history[5]);
        assert_ne!(expected.history[row + 1], original.history[row + 1]);
        let mut history_report = Report::for_width(Width::Five);
        let result = history_report.compare(
            "independent prefix history".to_owned(),
            (
                &hbytes(&original.history[row + 1]),
                &hbytes(&expected.history[row + 1]),
            ),
            false,
        );
        history_report.finish(result);
        assert_eq!(history_report.status, Status::Fail);
        let mut report = Report::for_width(Width::Five);
        let result = compare_projected(
            &mut report,
            (&layout, &changed, 0),
            projected(&layout, &bytes),
        );
        report.finish(result);
        assert_eq!(report.status, Status::Fail);
        assert_eq!(report.not_run, 480);
    }
}

#[test]
fn n5_reference_outputs_have_bounded_retained_payload() {
    let layout = Layout::for_width(Width::Five).unwrap();
    let bytes = fixture(&layout);
    let output = derive(&layout, &bytes).unwrap();
    let payload = output
        .recurrent
        .states
        .iter()
        .map(|state| state.len() * 4)
        .sum::<usize>()
        + output.recurrent.readout.len() * 4
        + output.recurrent.readout_bf16.len() * 2
        + output.recurrent.delta.len() * 4
        + output
            .history
            .iter()
            .map(|history| history.len() * 2)
            .sum::<usize>();
    assert_eq!(payload, 19550208);
    assert_eq!(output.recurrent.states.len(), 6);
    assert_eq!(output.history.len(), 6);
    assert!(payload + 3495328 + 3145728 + layout.stride < 64 * 1024 * 1024);
    let endpoints = 4 * output.recurrent.states[0].len() * 4
        + 4 * output.history[0].len() * 2
        + 2 * output.recurrent.readout.len() * 4
        + 2 * output.recurrent.readout_bf16.len() * 2;
    let working =
        payload + layout.stride + layout.width.record_sizes().iter().sum::<usize>() + endpoints;
    assert!(working < 43 * 1024 * 1024);
    assert!(working + 2 * 106 * 10240 + 2 * 15 * 10240 < 64 * 1024 * 1024);
}

#[test]
fn n5_adapter_derives_every_state_delta_and_readout_from_full_width_operands() {
    let layout = Layout::for_width(Width::Five).unwrap();
    let bytes = fixture(&layout);
    let output = derive(&layout, &bytes).unwrap();
    for (row, value) in [1_f32, 2.0, 3.0, 4.0, 5.0].into_iter().enumerate() {
        let words = [0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0];
        for values in [&output.recurrent.readout, &output.recurrent.delta] {
            assert!(
                values[row * 6144..(row + 1) * 6144]
                    .iter()
                    .all(|actual| actual.to_bits() == value.to_bits())
            );
        }
        assert!(
            output.recurrent.readout_bf16[row * 6144..(row + 1) * 6144]
                .iter()
                .all(|&actual| actual == words[row])
        );
        assert_eq!(
            output.recurrent.states[row + 1][0].to_bits(),
            value.to_bits()
        );
    }
    assert_eq!(output.recurrent.states[0][0].to_bits(), 0);
}

#[test]
fn n5_late_record_p0_p1_corruption_cannot_hide_behind_matching_final_history() {
    let layout = Layout::for_width(Width::Five).unwrap();
    let bytes = fixture(&layout);
    for row in [0, 1] {
        for word in [0x4100_u16, 0x7fc0, 0xffff] {
            let mut late = projected(&layout, &bytes).to_vec();
            late[row * 20480..row * 20480 + 2].copy_from_slice(&word.to_le_bytes());
            let mut report = Report::for_width(Width::Five);
            let result = compare_projected(&mut report, (&layout, &bytes, 0), &late);
            report.finish(result);
            assert_eq!(report.status, Status::Fail);
        }
    }
}

#[test]
fn n5_missing_or_nonfinite_early_p0_p1_is_invalid_before_reference() {
    let layout = Layout::for_width(Width::Five).unwrap();
    let bytes = fixture(&layout);
    for row in [0, 1] {
        let mut changed = bytes.clone();
        let offset = layout.offsets[10] + row * 20480;
        changed[offset..offset + 2].fill(255);
        assert!(derive(&layout, &changed).is_err());
    }
    assert!(derive(&layout, &bytes[..layout.offsets[10]]).is_err());
}

#[test]
fn n5_prepared_history_mismatch_is_observed_failure() {
    let layout = Layout::for_width(Width::Five).unwrap();
    let mut bytes = fixture(&layout);
    bytes[layout.offsets[7]..layout.offsets[7] + 2].copy_from_slice(&0x4100_u16.to_le_bytes());
    let mut report = Report::for_width(Width::Five);
    report.finish(derive(&layout, &bytes).map(drop));
    assert_eq!(report.status, Status::Fail);
    assert_eq!(report.not_run, 480);
}
