use super::*;
use crate::kernels::stream_verify_check::recovery_capture_contract::SIZES;

fn fixture(layout: &Layout) -> Vec<u8> {
    let mut bytes = vec![255; layout.stride];
    for (offset, size) in layout.offsets.iter().zip(SIZES) {
        bytes[*offset..*offset + size].fill(0);
    }
    for row in 0..2 {
        for head in 0..16 {
            let offset = (row * 16 + head) * 128 * 4;
            for field in [2, 3] {
                bytes[layout.offsets[field] + offset..layout.offsets[field] + offset + 4]
                    .copy_from_slice(&1_f32.to_le_bytes());
            }
        }
        for head in 0..48 {
            let offset = layout.offsets[5] + (row * 48 + head) * 2;
            bytes[offset..offset + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
        }
        let offset = layout.offsets[4] + row * 20480 + 8192;
        for word in bytes[offset..offset + 12288].as_chunks_mut::<2>().0 {
            word.copy_from_slice(&(if row == 0 { 0x4000_u16 } else { 0x4040_u16 }).to_le_bytes());
        }
    }
    for word in bytes[layout.offsets[7] + 20480..layout.offsets[7] + 40960]
        .as_chunks_mut::<2>()
        .0
    {
        word.copy_from_slice(&0x4080_u16.to_le_bytes());
    }
    for word in bytes[layout.offsets[7] + 40960..layout.offsets[7] + 61440]
        .as_chunks_mut::<2>()
        .0
    {
        word.copy_from_slice(&0x40a0_u16.to_le_bytes());
    }
    bytes
}

#[test]
fn independent_expectations_use_full_conv_stride_and_history_rows_not_record() {
    let layout = Layout::new().unwrap();
    let bytes = fixture(&layout);
    let output = derive(&layout, &bytes).unwrap();
    assert!(
        output.recurrent.readout[..6144]
            .iter()
            .all(|value| value.to_bits() == 2_f32.to_bits())
    );
    assert!(
        output.recurrent.readout[6144..]
            .iter()
            .all(|value| value.to_bits() == 3_f32.to_bits())
    );
    assert!(
        output.history[1][20480..]
            .iter()
            .all(|&value| value == 0x4080)
    );
    assert!(
        output.history[2][20480..]
            .iter()
            .all(|&value| value == 0x40a0)
    );
    assert_eq!(output.recurrent.states[0][0].to_bits(), 0);
}

#[test]
fn malformed_capture_is_rejected_before_reference_execution() {
    let layout = Layout::new().unwrap();
    let mut bytes = fixture(&layout);
    bytes.pop();
    let output = derive(&layout, &bytes);
    assert!(output.is_err());
}

#[test]
fn packed_v_cannot_replace_full_convolution_plane() {
    let layout = Layout::new().unwrap();
    let mut bytes = fixture(&layout);
    bytes[layout.offsets[4] + 24576..layout.offsets[4] + 40960].fill(255);
    let output = derive(&layout, &bytes);
    assert!(output.is_err());
}

#[test]
fn changed_preparation_history_origin_is_invalid() {
    let layout = Layout::new().unwrap();
    let mut bytes = fixture(&layout);
    bytes[layout.offsets[7] + 1] = 128;
    let output = derive(&layout, &bytes);
    assert!(output.is_err());
}

#[test]
fn scalar_encoders_preserve_bits_including_negative_zero() {
    let floats = fp32(&[0, 0, 0, 128, 0, 0, 128, 63]).unwrap();
    let words = bf16(&[0, 128, 128, 63]).unwrap();
    let actual = (fbytes(&floats), hbytes(&words));
    assert_eq!(
        actual,
        (vec![0, 0, 0, 128, 0, 0, 128, 63], vec![0, 128, 128, 63])
    );
}
