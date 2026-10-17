#[cfg(target_os = "linux")]
use super::super::layer00_comparison::{Encoding, compare};
#[cfg(not(target_os = "linux"))]
use super::layer00_comparison::{Encoding, compare};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use std::ops::Range;

pub(super) struct Admission {
    pub(super) geometry: [usize; 4],
    pub(super) rows: [usize; 2],
    pub(super) bf16: bool,
    pub(super) context: bool,
    pub(super) cursor: bool,
    pub(super) live_recurrence: bool,
    pub(super) preparation: bool,
    pub(super) projection: bool,
    pub(super) gated_norm: bool,
    pub(super) weights: bool,
    pub(super) alignment: bool,
}

impl Admission {
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            self.geometry == [5120, 16, 48, 128],
            "unsupported diagnostic geometry"
        );
        ensure!(
            (1..=2).contains(&self.rows[0]) && self.rows[0] <= self.rows[1],
            "unsupported diagnostic rows"
        );
        for (admitted, reason) in [
            (self.bf16, "session format"),
            (self.context, "context"),
            (self.cursor, "cursor"),
            (self.live_recurrence, "recurrence selection or handle"),
            (self.preparation, "preparation selection or handles"),
            (self.projection, "projection selection"),
            (self.gated_norm, "gated norm selection or handle"),
            (self.weights, "weights"),
            (self.alignment, "alignment"),
        ] {
            ensure!(admitted, "unsupported diagnostic {reason}");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Endpoint {
    pub(super) hidden: Vec<u8>,
    pub(super) history: Vec<u8>,
    pub(super) recurrent: Vec<u8>,
    pub(super) past: usize,
    pub(super) poisoned: bool,
}

pub(super) fn endpoint(left: &Endpoint, right: &Endpoint) -> Result<Value> {
    Ok(json!({"equal": left == right,
        "hidden": compare(&left.hidden, &right.hidden, Encoding::Bf16)?,
        "history": compare(&left.history, &right.history, Encoding::Bf16)?,
        "recurrent": compare(&left.recurrent, &right.recurrent, Encoding::Fp32)?,
        "cursor": {"left": left.past, "right": right.past, "equal": left.past == right.past},
        "poison": {"left": left.poisoned, "right": right.poisoned, "equal": left.poisoned == right.poisoned}}))
}

pub(super) fn range(base: u64, extent: usize, pointer: u64, bytes: usize) -> Result<Range<usize>> {
    let start = usize::try_from(
        pointer
            .checked_sub(base)
            .context("operand address below arena")?,
    )?;
    let end = start
        .checked_add(bytes)
        .context("operand extent overflow")?;
    ensure!(end <= extent, "operand range exceeds arena");
    Ok(start..end)
}

pub(super) fn v_range(row: usize, rows: usize, extent: usize) -> Result<Range<usize>> {
    let expected = rows.checked_mul(20480).context("V extent overflow")?;
    ensure!(
        (1..=2).contains(&rows) && row < rows && extent == expected,
        "V convolution extent mismatch"
    );
    Ok(row * 20480 + 8192..(row + 1) * 20480)
}

pub(super) struct Operands {
    pub(super) rows: usize,
    pub(super) k: Vec<u8>,
    pub(super) v: Vec<u8>,
    pub(super) beta: Vec<u8>,
    pub(super) decay: Vec<u8>,
}

impl Operands {
    pub(super) fn new(rows: usize, bytes: [Vec<u8>; 4]) -> Result<Self> {
        let [k, v, beta, decay] = bytes;
        ensure!((1..=2).contains(&rows), "unsupported operand rows");
        ensure!(
            k.len() == rows * 8192
                && v.len() == rows * 12288
                && beta.len() == rows * 96
                && decay.len() == rows * 192,
            "operand extent mismatch"
        );
        Ok(Self {
            rows,
            k,
            v,
            beta,
            decay,
        })
    }

    pub(super) fn compare_rows(&self, other: &Self, rows: [usize; 2]) -> Result<Value> {
        ensure!(
            rows[0] < self.rows && rows[1] < other.rows,
            "operand row out of range"
        );
        let mut report = serde_json::Map::new();
        for (name, left, right, heads, width, bytes, encoding) in [
            ("K", &self.k, &other.k, 16, 128, 4, Encoding::Fp32),
            ("V", &self.v, &other.v, 48, 128, 2, Encoding::Bf16),
            ("beta", &self.beta, &other.beta, 48, 1, 2, Encoding::Bf16),
            ("decay", &self.decay, &other.decay, 48, 1, 4, Encoding::Fp32),
        ] {
            let stride = heads * width * bytes;
            let mut difference = compare(
                &left[rows[0] * stride..(rows[0] + 1) * stride],
                &right[rows[1] * stride..(rows[1] + 1) * stride],
                encoding,
            )?;
            for item in difference["neighborhood"]
                .as_array_mut()
                .context("comparison neighborhood missing")?
            {
                let index =
                    usize::try_from(item["index"].as_u64().context("comparison index missing")?)?;
                item["coordinates"] = json!({"left_row": rows[0], "right_row": rows[1],
                    "head": index / width, "component": index % width});
            }
            difference["dimensions"] =
                json!({"left": [self.rows, heads, width], "right": [other.rows, heads, width]});
            report.insert(name.to_owned(), difference);
        }
        Ok(Value::Object(report))
    }
}

pub(super) fn observations(
    controls: [&Endpoint; 4],
    paused: [&Endpoint; 4],
    operands: [&Operands; 4],
) -> Result<Value> {
    let evidence = controls
        .into_iter()
        .zip(paused)
        .map(|(a, b)| endpoint(a, b))
        .collect::<Result<Vec<_>>>()?;
    if controls.into_iter().zip(paused).any(|(a, b)| a != b) {
        return Ok(json!({"status": "invalid_observation", "endpoints": evidence}));
    }
    let [a, a2, b, r] = operands;
    Ok(json!({"status": "valid_observation", "endpoints": evidence,
        "row1_state_trajectory": "sequential M1 and batched M2 have different recurrence-entry state trajectories",
        "A_B_row0": a.compare_rows(b, [0, 0])?, "A_R_row0": a.compare_rows(r, [0, 0])?,
        "A2_B_row1": a2.compare_rows(b, [0, 1])?, "A2_R_row1": a2.compare_rows(r, [0, 1])?,
        "B_R_row0": b.compare_rows(r, [0, 0])?, "B_R_row1": b.compare_rows(r, [1, 1])?}))
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(target_os = "linux")]
pub(super) fn read(stream: &super::StreamForward<'_, '_, '_>, rows: usize) -> Result<Operands> {
    let g = &stream.slots.gdn;
    let mut bytes = Vec::new();
    for (pointer, extent) in [
        (g.k, rows * 8192),
        (g.gates[0], rows * 96),
        (g.gates[2], rows * 192),
    ] {
        let source = range(stream.arena.pointer(), stream.arena.len(), pointer, extent)?;
        let mut output = vec![0; extent];
        stream.arena.download_at(source.start, &mut output)?;
        bytes.push(output);
    }
    let mut v = vec![0; rows * 12288];
    let conv = range(
        stream.arena.pointer(),
        stream.arena.len(),
        g.conv[1],
        rows * 20480,
    )?;
    for row in 0..rows {
        let source = v_range(row, rows, conv.len())?;
        stream.arena.download_at(
            conv.start + source.start,
            &mut v[row * 12288..(row + 1) * 12288],
        )?;
    }
    let [k, beta, decay] = bytes
        .try_into()
        .map_err(|_| anyhow::anyhow!("operand count mismatch"))?;
    Operands::new(rows, [k, v, beta, decay])
}
