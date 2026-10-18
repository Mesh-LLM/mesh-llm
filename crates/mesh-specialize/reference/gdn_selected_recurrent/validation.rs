use anyhow::{Context, Result, ensure};

use super::{Input, Shape, WIDTH, arithmetic::decode};

pub(super) struct Layout {
    pub output: usize,
    pub qkv_row: usize,
    pub value_offset: usize,
    pub ratio: usize,
}

pub(super) fn extent(left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right)
        .context("selected recurrence extent overflow")
}

pub(super) fn validate(input: &Input<'_>, initial: &[f32], shape: &Shape) -> Result<Layout> {
    ensure!((1..=5).contains(&shape.rows), "rows must be 1..=5");
    ensure!(shape.width == WIDTH, "width must be 128");
    ensure!(
        (1..=64).contains(&shape.key_heads),
        "key heads must be 1..=64"
    );
    ensure!(
        (1..=256).contains(&shape.value_heads),
        "value heads must be 1..=256"
    );
    ensure!(
        shape.value_heads.is_multiple_of(shape.key_heads),
        "invalid head ratio"
    );
    let key_row = extent(shape.key_heads, WIDTH)?;
    let q_len = extent(shape.rows, key_row)?;
    let gates = extent(shape.rows, shape.value_heads)?;
    let state_len = extent(shape.value_heads, extent(WIDTH, WIDTH)?)?;
    let heads = shape
        .key_heads
        .checked_mul(2)
        .and_then(|count| count.checked_add(shape.value_heads))
        .context("QKV heads overflow")?;
    let qkv_row = extent(heads, WIDTH)?;
    let qkv_len = extent(shape.rows, qkv_row)?;
    let value_offset = extent(2, key_row)?;
    for (label, actual, expected) in [
        ("Q", input.q.len(), q_len),
        ("K", input.k.len(), q_len),
        ("QKV", input.qkv.len(), qkv_len),
        ("beta", input.beta.len(), gates),
        ("decay", input.decay.len(), gates),
        ("S0", initial.len(), state_len),
    ] {
        ensure!(
            actual == expected,
            "{label} extent {actual}, expected {expected}"
        );
    }
    for (label, values, row_width, head_width) in [
        ("Q", input.q, key_row, WIDTH),
        ("K", input.k, key_row, WIDTH),
        ("decay", input.decay, shape.value_heads, 1),
        ("S0", initial, state_len, WIDTH * WIDTH),
    ] {
        for (index, &value) in values.iter().enumerate() {
            ensure!(
                value.is_finite(),
                "nonfinite {label} row={} head={} coordinate={} flat={index}",
                index / row_width,
                index % row_width / head_width,
                index % head_width
            );
        }
    }
    for (label, values, row_width) in [
        ("QKV", input.qkv, qkv_row),
        ("beta", input.beta, shape.value_heads),
    ] {
        for (index, &bits) in values.iter().enumerate() {
            ensure!(
                decode(bits).is_finite(),
                "nonfinite {label} row={} coordinate={} flat={index}",
                index / row_width,
                index % row_width
            );
        }
    }
    for (index, &bits) in input.beta.iter().enumerate() {
        ensure!(
            (0.0..=1.0).contains(&decode(bits)),
            "beta domain at row={} head={}",
            index / shape.value_heads,
            index % shape.value_heads
        );
    }
    for (index, &value) in input.decay.iter().enumerate() {
        ensure!(
            (0.0..=1.0).contains(&value),
            "decay domain at row={} head={}",
            index / shape.value_heads,
            index % shape.value_heads
        );
    }
    Ok(Layout {
        output: extent(gates, WIDTH)?,
        qkv_row,
        value_offset,
        ratio: shape.value_heads / shape.key_heads,
    })
}
