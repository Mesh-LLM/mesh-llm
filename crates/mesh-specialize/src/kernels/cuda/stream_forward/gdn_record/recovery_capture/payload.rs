use crate::kernels::stream_verify_check::recovery_capture_contract::finite;
use anyhow::{Result, ensure};

pub(crate) fn check(bytes: &[u8], offsets: &[usize; 6], sizes: &[usize; 6]) -> Result<()> {
    let widths = [4, 2, 4, 4, 4, 2];
    let mut cursor = 0;
    for index in 0..6 {
        let start = offsets[index];
        let end = start
            .checked_add(sizes[index])
            .ok_or_else(|| anyhow::anyhow!("record range overflow"))?;
        ensure!(
            cursor <= start && end <= bytes.len(),
            "record extent overlap/outside allocation"
        );
        ensure!(
            bytes[cursor..start].iter().all(|&byte| byte == 255),
            "record unused capacity or padding changed"
        );
        finite(&bytes[start..end], widths[index])?;
        cursor = end;
    }
    ensure!(
        bytes[cursor..].iter().all(|&byte| byte == 255),
        "record trailing padding changed"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const OFFSETS: [usize; 6] = [0, 16, 32, 48, 64, 80];
    const SIZES: [usize; 6] = [4, 2, 4, 4, 4, 2];

    fn fixture() -> Vec<u8> {
        let mut bytes = vec![255; 96];
        for (offset, size) in OFFSETS.into_iter().zip(SIZES) {
            bytes[offset..offset + size].fill(0);
        }
        bytes
    }

    #[test]
    fn defined_payload_requires_finite_words_and_unchanged_unused_capacity() {
        let bytes = fixture();
        let result = check(&bytes, &OFFSETS, &SIZES);
        assert!(result.is_ok());
    }

    #[test]
    fn every_record_plane_rejects_missing_write() {
        for (offset, size) in OFFSETS.into_iter().zip(SIZES) {
            let mut bytes = fixture();
            bytes[offset..offset + size].fill(255);
            let result = check(&bytes, &OFFSETS, &SIZES);
            assert!(result.is_err());
        }
    }

    #[test]
    fn unused_capacity_and_padding_reject_mutation() {
        for offset in [4, 18, 36, 52, 68, 82, 95] {
            let mut bytes = fixture();
            bytes[offset] = 0;
            let result = check(&bytes, &OFFSETS, &SIZES);
            assert!(result.is_err());
        }
    }
}
