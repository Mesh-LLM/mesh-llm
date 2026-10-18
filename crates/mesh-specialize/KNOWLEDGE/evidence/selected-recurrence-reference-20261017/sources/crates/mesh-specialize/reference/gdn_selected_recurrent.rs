//! Independent finite host model of the selected width-128 FP32 recurrence.
//!
//! Prepared Q already includes query scaling. No normalization, gate preparation,
//! production deltas, folds, or device arithmetic helpers enter this reference.
//! Host `mul_add` must implement correctly rounded FP32 FMA, with round-to-nearest
//! ties-to-even and gradual underflow for FMA, multiplication, and addition.
//! Host conformance tests do not qualify another host or GPU arithmetic.

use anyhow::Result;

#[path = "gdn_selected_recurrent/arithmetic.rs"]
mod arithmetic;
#[path = "gdn_selected_recurrent/history.rs"]
mod history;
#[path = "gdn_selected_recurrent/validation.rs"]
mod validation;

use arithmetic::{At, Dot, bf16, decode, dot, finite, selected};
pub use history::{HistoryInput, history_prefixes};

/// Fixed selected-schedule key and value width.
pub const WIDTH: usize = 128;

/// Bounded shape: rows 1..=5, key heads 1..=64, value heads 1..=256.
/// Value heads must be divisible by key heads; width must equal 128.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub rows: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub width: usize,
}

/// Independent prepared operands, all row-major.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    /// FP32 `[row, key_head, key]`, already scaled.
    pub q: &'a [f32],
    /// FP32 `[row, key_head, key]`.
    pub k: &'a [f32],
    /// BF16 `[row, (2 * key_heads + value_heads) * 128]`, full conv stride.
    pub qkv: &'a [u16],
    /// BF16 `[row, value_head]`, finite in [0, 1].
    pub beta: &'a [u16],
    /// FP32 `[row, value_head]`, finite in [0, 1], already computed.
    pub decay: &'a [f32],
}

/// Owned expectations; `states[p]` is the complete state after prefix p.
#[derive(Debug)]
pub struct Output {
    /// Independent owned FP32 `[value_head, key, column]` snapshots, including S0.
    pub states: Vec<Vec<f32>>,
    /// FP32 `[row, value_head, column]` selected from lane `column % 4`.
    pub readout: Vec<f32>,
    /// BF16 RNE of each selected FP32 readout.
    pub readout_bf16: Vec<u16>,
    /// Independently computed FP32 records, same layout and lane selection.
    pub delta: Vec<f32>,
}

/// Derive all prefix states and row outputs from prepared operands and S0 only.
///
/// Maximum retained state payload is six * 256 * 128 * 128 FP32 values, 96 MiB.
/// Prefix zero is a bit-preserving copy, not an arithmetic transition.
///
/// # Errors
/// Rejects invalid shapes/extents, nonfinite inputs or operation results, gate
/// domain violations, and BF16 output overflow. Operation errors identify the
/// row, value head, column, key/lane, and reduction stage where applicable.
pub fn run(input: &Input<'_>, initial: &[f32], shape: &Shape) -> Result<Output> {
    let layout = validation::validate(input, initial, shape)?;
    let mut state = initial.to_vec();
    let mut output = Output {
        states: Vec::with_capacity(shape.rows + 1),
        readout: Vec::with_capacity(layout.output),
        readout_bf16: Vec::with_capacity(layout.output),
        delta: Vec::with_capacity(layout.output),
    };
    output.states.push(state.clone());
    for row in 0..shape.rows {
        for head in 0..shape.value_heads {
            let key_start = (row * shape.key_heads + head / layout.ratio) * WIDTH;
            let gate = row * shape.value_heads + head;
            let value_start = row * layout.qkv_row + layout.value_offset + head * WIDTH;
            for column in 0..WIDTH {
                let at = At {
                    row,
                    head,
                    column,
                    key: 0,
                    lane: 0,
                };
                let key = &input.k[key_start..key_start + WIDTH];
                let query = &input.q[key_start..key_start + WIDTH];
                let column_dot = Dot { at, vector: key };
                let predictions = dot(&state, &column_dot, "prediction")?;
                let value = decode(input.qkv[value_start + column]);
                let beta = decode(input.beta[gate]);
                let decay = input.decay[gate];
                let deltas = transition(&mut state, column_dot, (decay, beta, value), predictions)?;
                let readouts = dot(&state, &Dot { at, vector: query }, "readout")?;
                let lane = column % 4;
                let result = selected(readouts, column);
                output.readout.push(result);
                output.readout_bf16.push(bf16(result, At { lane, ..at })?);
                output.delta.push(selected(deltas, column));
            }
        }
        output.states.push(state.clone());
    }
    Ok(output)
}

fn transition(
    state: &mut [f32],
    dot: Dot<'_>,
    gates: (f32, f32, f32),
    predictions: [f32; 32],
) -> Result<[f32; 32]> {
    let (decay, beta, value) = gates;
    let mut deltas = [0.0; 32];
    for (lane, prediction) in predictions.into_iter().enumerate() {
        let at = At {
            lane,
            key: lane * 4,
            ..dot.at
        };
        let residual = finite((-decay).mul_add(prediction, value), "residual FMA", at)?;
        let delta = finite(beta * residual, "beta multiply", at)?;
        deltas[lane] = delta;
        for offset in 0..4 {
            let key = lane * 4 + offset;
            let at = At { key, ..at };
            let index = (at.head * WIDTH + key) * WIDTH + at.column;
            let update = finite(delta * dot.vector[key], "delta-key multiply", at)?;
            state[index] = finite(decay.mul_add(state[index], update), "state FMA", at)?;
        }
    }
    Ok(deltas)
}

#[cfg(test)]
#[path = "gdn_selected_recurrent/arithmetic_tests.rs"]
mod arithmetic_tests;
#[cfg(test)]
#[path = "gdn_selected_recurrent/layout_tests.rs"]
mod layout_tests;
#[cfg(test)]
#[path = "gdn_selected_recurrent/prefix_tests.rs"]
mod prefix_tests;
#[cfg(test)]
#[path = "gdn_selected_recurrent/rejection_tests.rs"]
mod rejection_tests;
#[cfg(test)]
#[path = "gdn_selected_recurrent/test_fixture.rs"]
mod test_fixture;
