use anyhow::{Context, Result, ensure};

/// Independent coordinate decomposition: 128 rows x four groups in each 512-byte tile.
pub(super) fn offset([row, group, width]: [usize; 3]) -> usize {
    let row_block = row / 128;
    let quartet = group / 4;
    let row_quarter = (row / 32) % 4;
    let interleaved_row = row % 32;
    (row_block * (width / 64) + quartet) * 512 + interleaved_row * 16 + row_quarter * 4 + group % 4
}

fn extents([rows, width]: [usize; 2]) -> Result<[usize; 2]> {
    ensure!(
        rows > 0 && width > 0 && width.is_multiple_of(64),
        "invalid scale shape"
    );
    let logical = rows
        .checked_mul(width / 16)
        .context("logical scale overflow")?;
    let native = rows
        .div_ceil(128)
        .checked_mul(128)
        .and_then(|padded| padded.checked_mul(width / 16))
        .context("native scale overflow")?;
    Ok([logical, native])
}

pub fn native_to_logical(shape: [usize; 2], native: &[u8]) -> Result<Vec<u8>> {
    let [logical_len, native_len] = extents(shape)?;
    ensure!(native.len() == native_len, "wrong native scale extent");
    let [rows, width] = shape;
    let mut logical = Vec::with_capacity(logical_len);
    for row in 0..rows {
        for group in 0..width / 16 {
            logical.push(native[offset([row, group, width])]);
        }
    }
    Ok(logical)
}

pub fn logical_to_native(shape: [usize; 2], logical: &[u8]) -> Result<Vec<u8>> {
    let [logical_len, native_len] = extents(shape)?;
    ensure!(logical.len() == logical_len, "wrong logical scale extent");
    let [rows, width] = shape;
    let mut native = vec![0; native_len];
    for row in 0..rows {
        for group in 0..width / 16 {
            native[offset([row, group, width])] = logical[row * (width / 16) + group];
        }
    }
    Ok(native)
}
