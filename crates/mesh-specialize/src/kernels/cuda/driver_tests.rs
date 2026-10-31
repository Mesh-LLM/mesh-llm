//! Host-only unit tests for `driver.rs` helpers.
use super::{
    check_transfer_range, checked_device_pointer_offset, decode_c_string_buffer, format_jit_logs,
    format_uuid,
};
use std::ffi::c_char;
#[test]
fn transfer_range_accepts_exact_end_and_rejects_overrun() {
    assert_eq!(check_transfer_range(8, 4, 4, "upload").unwrap(), 8);
    assert!(
        check_transfer_range(8, 7, 2, "upload")
            .unwrap_err()
            .to_string()
            .contains("range offset 7 length 2 exceeds allocation size 8")
    );
}
#[test]
fn transfer_range_rejects_usize_overflow() {
    assert!(
        check_transfer_range(usize::MAX, usize::MAX, 1, "download")
            .unwrap_err()
            .to_string()
            .contains("overflows usize")
    );
}
#[test]
fn empty_transfer_is_allowed_at_end_but_not_beyond_it() {
    assert_eq!(check_transfer_range(8, 8, 0, "upload").unwrap(), 8);
    assert!(check_transfer_range(8, 9, 0, "upload").is_err());
    assert_eq!(check_transfer_range(8, 3, 0, "download").unwrap(), 3);
}
#[test]
fn device_pointer_offset_is_checked() {
    assert_eq!(checked_device_pointer_offset(32, 7, "upload").unwrap(), 39);
    assert!(checked_device_pointer_offset(u64::MAX, 1, "upload").is_err());
}
#[test]
fn jit_log_buffers_are_bounded_cleaned_and_labeled() {
    let terminated = [b'o' as c_char, b'k' as c_char, 0, b'x' as c_char];
    let full = [b'a' as c_char, b'b' as c_char];
    assert_eq!(decode_c_string_buffer(&terminated), "ok");
    assert_eq!(decode_c_string_buffer(&full), "ab");
    assert_eq!(
        format_jit_logs("compiled", "warning"),
        "info: compiled\nerror: warning"
    );
    assert_eq!(format_jit_logs("", ""), "");
}

#[test]
fn cuda_uuid_uses_lowercase_gpu_uuid_format() {
    let bytes = std::array::from_fn(|index| index as u8);
    assert_eq!(
        format_uuid(&bytes),
        "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f"
    );
    assert_eq!(
        format_uuid(&[0; 16]),
        "GPU-00000000-0000-0000-0000-000000000000"
    );
}
