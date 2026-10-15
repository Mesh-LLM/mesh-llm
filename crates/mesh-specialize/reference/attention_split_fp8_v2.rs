//! Independent codec staging followed by complete logical FP64 attention.
use crate::{attention_online_reference::Attention, attention_v2_reference, kv_fp8_reference};
use anyhow::{Result, ensure};

#[path = "attention_split_fp8_v2/logical.rs"]
mod logical;
#[cfg(test)]
#[path = "attention_split_fp8_v2/tests.rs"]
mod tests;

#[derive(Clone, Copy)]
pub struct Shape {
    pub rows: usize,
    pub past: usize,
    pub capacity: usize,
    pub scale: f32,
}

#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub q: &'a [u16],
    pub k: &'a [u8],
    pub v: &'a [u8],
    pub k_scale: &'a [u16],
    pub v_scale: &'a [u16],
}

pub struct Staged {
    pub k: Vec<u16>,
    pub v: Vec<u16>,
}

pub fn stage(input: Inputs<'_>, shape: Shape) -> Result<Staged> {
    ensure!((2..=8).contains(&shape.rows), "verify rows must be 2..8");
    ensure!((1..=262144).contains(&shape.capacity), "invalid capacity");
    ensure!(
        shape.past > 0 && shape.past <= shape.capacity,
        "invalid past"
    );
    ensure!(
        shape.rows <= shape.capacity - shape.past,
        "prefix exceeds capacity"
    );
    ensure!(
        shape.scale.is_finite() && shape.scale > 0.0,
        "invalid attention scale"
    );
    ensure!(input.q.len() == shape.rows * 24 * 256, "Q extent mismatch");
    ensure!(
        input.q.iter().all(|bits| bits & 0x7f80 != 0x7f80),
        "nonfinite Q"
    );
    ensure!(
        input.k.len() == shape.capacity * 4 * 256 && input.v.len() == input.k.len(),
        "code extent mismatch"
    );
    ensure!(
        input.k_scale.len() == shape.capacity * 4 && input.v_scale.len() == input.k_scale.len(),
        "scale extent mismatch"
    );
    let prefix_rows = (shape.past + shape.rows) * 4;
    Ok(Staged {
        k: decode_prefix(input.k, input.k_scale, prefix_rows)?,
        v: decode_prefix(input.v, input.v_scale, prefix_rows)?,
    })
}

fn decode_prefix(codes: &[u8], scales: &[u16], rows: usize) -> Result<Vec<u16>> {
    let mut values = Vec::with_capacity(rows * 256);
    for begin in (0..rows).step_by(kv_fp8_reference::MAX_ROWS) {
        let end = rows.min(begin + kv_fp8_reference::MAX_ROWS);
        let decoded = kv_fp8_reference::decode_bf16_rows(
            &codes[begin * 256..end * 256],
            &scales[begin..end],
            end - begin,
        )?;
        ensure!(
            decoded.status.iter().all(|status| *status == 0),
            "invalid initialized compressed KV row"
        );
        values.extend(decoded.values_bf16);
    }
    Ok(values)
}

pub fn run(input: Inputs<'_>, shape: Shape) -> Result<Attention> {
    let staged = stage(input, shape)?;
    logical::run(input.q, &staged, shape)
}

pub fn compare(raw: &[f32], bits: &[u16], expected: &Attention) -> Result<serde_json::Value> {
    attention_v2_reference::compare(raw, bits, expected)
}

/// Reject poisoned/unwritten records before using the unchanged common reducer.
pub fn validate_partial(partial: &[f32], shape: Shape, slots: usize) -> Result<()> {
    ensure!(
        (2..=8).contains(&shape.rows)
            && shape.past > 0
            && shape.past <= shape.capacity
            && shape.rows <= shape.capacity - shape.past,
        "invalid partial shape"
    );
    ensure!((1..=512).contains(&slots), "invalid partial slots");
    ensure!(
        partial.len() == shape.rows * 24 * slots * 258,
        "partial extent mismatch"
    );
    let tiles = (shape.past + shape.rows).div_ceil(32);
    let active = tiles.min(slots);
    for row in 0..shape.rows {
        for head in 0..24 {
            for slot in 0..slots {
                let offset = ((row * 24 + head) * slots + slot) * 258;
                let record = &partial[offset..offset + 258];
                let visible = slot < active && tiles * slot / active * 32 <= shape.past + row;
                if visible {
                    ensure!(
                        record[0].is_finite()
                            && record[1].is_finite()
                            && record[1] > 0.0
                            && record[2..].iter().all(|value| value.is_finite()),
                        "invalid active partial at row {row} head {head} slot {slot}"
                    );
                } else {
                    ensure!(
                        record[0] == f32::NEG_INFINITY
                            && record[1..].iter().all(|value| value.to_bits() == 0),
                        "nonneutral partial at row {row} head {head} slot {slot}"
                    );
                }
            }
        }
    }
    Ok(())
}
