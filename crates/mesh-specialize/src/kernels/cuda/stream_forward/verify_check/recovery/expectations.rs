use crate::{
    gdn_selected_recurrent_reference as reference,
    kernels::stream_verify_check::recovery_capture_contract::{Layout, SIZES, finite},
};
use anyhow::{Result, ensure};

pub(crate) struct Expected {
    pub(crate) recurrent: reference::Output,
    pub(crate) history: Vec<Vec<u16>>,
}

pub(crate) fn fp32(bytes: &[u8]) -> Result<Vec<f32>> {
    finite(bytes, 4)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

pub(crate) fn bf16(bytes: &[u8]) -> Result<Vec<u16>> {
    finite(bytes, 2)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect())
}

pub(crate) fn fbytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(crate) fn hbytes(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(crate) fn field<'a>(layout: &Layout, bytes: &'a [u8], index: usize) -> &'a [u8] {
    &bytes[layout.offsets[index]..layout.offsets[index] + SIZES[index]]
}

pub(crate) fn derive(layout: &Layout, bytes: &[u8]) -> Result<Expected> {
    layout.check_layer(bytes)?;
    let state = fp32(field(layout, bytes, 0))?;
    let initial = bf16(field(layout, bytes, 1))?;
    let query = fp32(field(layout, bytes, 2))?;
    let key = fp32(field(layout, bytes, 3))?;
    let convolved = bf16(field(layout, bytes, 4))?;
    let beta = bf16(field(layout, bytes, 5))?;
    let decay = fp32(field(layout, bytes, 6))?;
    let prepared = bf16(field(layout, bytes, 7))?;
    ensure!(
        initial[20480..] == prepared[..10240],
        "post-preparation history lost H0 last row"
    );
    let history = reference::history_prefixes(&reference::HistoryInput {
        initial: &initial,
        projected: &prepared[10240..],
        rows: 2,
        width: 10240,
    })?;
    let recurrent = reference::run(
        &reference::Input {
            q: &query,
            k: &key,
            qkv: &convolved,
            beta: &beta,
            decay: &decay,
        },
        &state,
        &reference::Shape {
            rows: 2,
            key_heads: 16,
            value_heads: 48,
            width: 128,
        },
    )?;
    Ok(Expected { recurrent, history })
}

#[cfg(test)]
#[path = "expectations_tests.rs"]
mod tests;
