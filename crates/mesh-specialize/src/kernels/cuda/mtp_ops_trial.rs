//! Independent scalar norm checks plus byte-exact old/new comparisons.
use super::{
    driver::{Buffer, Context, Module},
    embedding_norm,
};
use crate::{
    entry_reference::{self, round_bf16},
    residual_norm_reference,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

fn upload<'a>(ctx: &'a Context, data: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, data.len())?;
    buffer.upload(data)?;
    Ok(buffer)
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn fixture(count: usize, seed: usize) -> Vec<u16> {
    (0..count)
        .map(|i| round_bf16(((i * 37 + seed) % 257) as f32 / 64.0 - 2.0))
        .collect()
}

fn launch(
    ctx: &Context,
    module: &Module<'_>,
    entry: &str,
    inputs: [&Buffer<'_>; 3],
    rows: usize,
) -> Result<[Vec<u8>; 3]> {
    let lengths = [rows * 5120 * 2, rows * 5120 * 2, rows * 5120 * 4];
    let outputs = [
        upload(ctx, &vec![0xa5; lengths[0] + 64])?,
        upload(ctx, &vec![0xa5; lengths[1] + 64])?,
        upload(ctx, &vec![0xa5; lengths[2] + 64])?,
    ];
    embedding_norm::launch(
        &module.function(entry)?,
        &[
            inputs[0],
            inputs[1],
            inputs[2],
            &outputs[0],
            &outputs[1],
            &outputs[2],
        ],
        rows,
        5120,
        1e-6,
    )?;
    ctx.synchronize()?;
    let mut data = [Vec::new(), Vec::new(), Vec::new()];
    for i in 0..3 {
        data[i].resize(lengths[i] + 64, 0);
        outputs[i].download(&mut data[i])?;
        ensure!(
            data[i][lengths[i]..].iter().all(|b| *b == 0xa5),
            "norm guard overwritten"
        );
        data[i].truncate(lengths[i]);
    }
    Ok(data)
}

fn case(ctx: &Context, module: &Module<'_>, rows: usize, residual: bool) -> Result<Value> {
    let left = fixture(rows * 5120, 7);
    let right = fixture(rows * 5120, 53);
    let gamma = fixture(5120, 101);
    let ids: Vec<u32> = (0..u32::try_from(rows)?).collect();
    let a = upload(ctx, &bytes(&left))?;
    let b = upload(
        ctx,
        &if residual {
            bytes(&right)
        } else {
            ids.iter().flat_map(|i| i.to_le_bytes()).collect()
        },
    )?;
    let w = upload(ctx, &bytes(&gamma))?;
    let (old, new) = if residual {
        ("residual_norm_bf16", "mtp_residual_norm_wide")
    } else {
        ("embedding_norm_bf16", "mtp_embedding_norm_wide")
    };
    let baseline = launch(ctx, module, old, [&a, &b, &w], rows)?;
    let candidate = launch(ctx, module, new, [&a, &b, &w], rows)?;
    let repeat = launch(ctx, module, new, [&a, &b, &w], rows)?;
    let expected = if residual {
        let value = residual_norm_reference::run(&left, &right, &gamma, rows, 5120, 1e-6)?;
        entry_reference::EntryReference {
            residual: value.residual,
            normalized: value.normalized,
            unrounded: value.unrounded,
        }
    } else {
        entry_reference::embedding_norm(&bytes(&left), &ids, &bytes(&gamma), 5120, 1e-6)?
    };
    let words = |b: &[u8]| {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|w| u16::from_le_bytes(*w))
            .collect::<Vec<_>>()
    };
    let raw: Vec<_> = candidate[2]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect();
    let oracle = embedding_norm::compare(
        &ids,
        &words(&candidate[0]),
        &words(&candidate[1]),
        &raw,
        &expected,
    )?;
    let exact = baseline == candidate && candidate == repeat;
    Ok(
        json!({"rows":rows,"residual":residual,"byte_exact":exact,"oracle":oracle,
        "all_passed":exact && oracle["passed"]==true}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = Module::load(&ctx, ptx)?;
    let mut cases = Vec::new();
    for rows in 1..=5 {
        for residual in [false, true] {
            cases.push(case(&ctx, &module, rows, residual)?);
        }
    }
    Ok(
        json!({"all_passed":cases.iter().all(|c|c["all_passed"]==true),"cases":cases,
        "class":"EXACT","reference":"independent scalar FP64 norms; complete BF16 and FP32 bytes against control"}),
    )
}
