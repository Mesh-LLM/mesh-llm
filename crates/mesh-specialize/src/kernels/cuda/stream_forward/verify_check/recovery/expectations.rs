use crate::{
    gdn_selected_recurrent_reference as reference,
    kernels::stream_verify_check::recovery_capture_contract::{Layout, Width, finite},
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
    &bytes[layout.offsets[index]..layout.offsets[index] + layout.width.sizes()[index]]
}

pub(crate) fn projected<'a>(layout: &Layout, bytes: &'a [u8]) -> &'a [u8] {
    match layout.width {
        Width::Two => &field(layout, bytes, 7)[20480..],
        Width::Five => field(layout, bytes, 10),
    }
}

pub(crate) fn compare_projected(
    report: &mut crate::kernels::stream_verify_check::recovery_report::Report,
    capture: (&Layout, &[u8], usize),
    actual: &[u8],
) -> Result<()> {
    let (layout, bytes, physical) = capture;
    report.compare(
        format!("layer{physical}/record_projected_rows"),
        (projected(layout, bytes), actual),
        false,
    )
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
    if layout.width == Width::Two {
        ensure!(
            field(layout, bytes, 1)[40960..] == field(layout, bytes, 7)[..20480],
            "post-preparation history lost H0 last row"
        );
    }
    let projected = bf16(projected(layout, bytes))?;
    let history = reference::history_prefixes(&reference::HistoryInput {
        initial: &initial,
        projected: &projected,
        rows: layout.width.rows(),
        width: 10240,
    })?;
    if layout.width == Width::Five {
        crate::kernels::stream_verify_check::recovery_report::behavior::observed(
            hbytes(&history[layout.width.rows()]) == field(layout, bytes, 7),
            "prepared history differs from independent last three projected rows",
        )?;
    }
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
            rows: layout.width.rows(),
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

#[cfg(test)]
#[path = "five_expectations_tests.rs"]
mod five_tests;
