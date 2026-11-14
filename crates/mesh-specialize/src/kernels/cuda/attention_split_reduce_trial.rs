//! G-1 three-way zero-tolerance merge check. Old `attention_split_reduce_bf16` and new
//! `attention_split_reduce_bf16_v2` read the same workspace and must agree on every
//! BF16 and FP32 output word. Workspaces come from the real decode/verify partial
//! (`attention_split_fine_bf16_v2`) at model shapes and capacities, and from synthetic
//! headers covering every row count, the 512-slot ceiling, interleaved empty records
//! (accumulators poisoned with NaN, never read) and wide maxima. The third way is
//! the independent FP64 oracle gate on the real-partial cases and a host FP64 merge on
//! the synthetic ones. Synthetic timings are kernel-only, not model throughput.
use super::driver::{Buffer, Context, Event, Module};
use crate::kernels::candidate_checks::attention_split_reduce::{V1, V2};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

use super::canonical_bf16_attention_trial::reference;

const RECORD: usize = 258;
const QUERY_ROW: usize = 24 * 256;
const POISON: u8 = 0x5a;

fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

fn download(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.download(&mut bytes)?;
    Ok(bytes)
}

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn launch(
    module: &Module<'_>,
    name: &str,
    grid: [u32; 3],
    block: u32,
    mut args: Vec<u64>,
) -> Result<()> {
    let mut pointers: Vec<*mut c_void> = args
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    // SAFETY: Each slot holds one argument in little-endian low bytes in ABI order; the
    // buffers named by the pointers are live and cover the extents of the launch.
    unsafe {
        module
            .function(name)?
            .launch(grid, [block, 1, 1], 0, &mut pointers)
    }
}

/// One merge workspace and both merges' outputs.
struct Merge<'a> {
    partial: Buffer<'a>,
    outputs: [[Buffer<'a>; 2]; 2],
    rows: usize,
    slots: usize,
}

impl<'a> Merge<'a> {
    fn new(ctx: &'a Context, partial: Buffer<'a>, rows: usize, slots: usize) -> Result<Self> {
        let plane = |bytes| upload(ctx, &vec![POISON; bytes]);
        let pair = || -> Result<[Buffer<'a>; 2]> {
            Ok([plane(rows * QUERY_ROW * 2)?, plane(rows * QUERY_ROW * 4)?])
        };
        Ok(Self {
            partial,
            outputs: [pair()?, pair()?],
            rows,
            slots,
        })
    }

    fn enqueue(&self, module: &Module<'_>, which: usize) -> Result<()> {
        let [bf16, raw] = &self.outputs[which];
        launch(
            module,
            [V1, V2][which],
            [u32::try_from(self.rows * 24)?, 1, 1],
            256,
            vec![
                self.partial.pointer(),
                bf16.pointer(),
                raw.pointer(),
                u64::try_from(self.rows)?,
                u64::try_from(self.slots)?,
            ],
        )
    }

    /// Run both merges; return `(bf16, raw)` of each and the zero-tolerance verdict.
    fn compare(&self, ctx: &Context, module: &Module<'_>) -> Result<(Value, [Vec<u8>; 2])> {
        self.enqueue(module, 0)?;
        self.enqueue(module, 1)?;
        ctx.synchronize()?;
        let [old_bf16, old_raw] = [
            download(&self.outputs[0][0])?,
            download(&self.outputs[0][1])?,
        ];
        let [new_bf16, new_raw] = [
            download(&self.outputs[1][0])?,
            download(&self.outputs[1][1])?,
        ];
        let differ = |a: &[u8], b: &[u8], width: usize| {
            a.chunks(width)
                .zip(b.chunks(width))
                .filter(|(x, y)| x != y)
                .count()
        };
        let bf16 = differ(&old_bf16, &new_bf16, 2);
        let raw = differ(&old_raw, &new_raw, 4);
        let written = !old_raw.chunks(4).any(|w| w == [POISON; 4]);
        Ok((
            json!({"passed": bf16 == 0 && raw == 0 && written, "bf16_word_mismatches": bf16,
                "fp32_word_mismatches": raw, "every_word_written": written}),
            [old_bf16, old_raw],
        ))
    }
}

/// Real partials of the ordinary v2 split entry at `past` with frozen `slots`.
fn real_case(
    ctx: &Context,
    module: &Module<'_>,
    [rows, past, capacity, slots]: [usize; 4],
) -> Result<Value> {
    let cache = reference::fixture(capacity, past, false);
    let q = reference::queries(rows);
    let [qb, kb, vb] = [
        upload(ctx, &words(&q))?,
        upload(ctx, &words(&cache.key))?,
        upload(ctx, &words(&cache.value))?,
    ];
    let partial = upload(ctx, &vec![POISON; rows * 24 * slots * RECORD * 4])?;
    let mut args = vec![qb.pointer(), kb.pointer(), vb.pointer(), partial.pointer()];
    args.extend([rows, 24, 4, 256, past, capacity, slots].map(|v| v as u64));
    args.push(u64::from(0.0625_f32.to_bits()));
    launch(
        module,
        "attention_split_fine_bf16_v2",
        [4, u32::try_from(slots)?, 1],
        192,
        args,
    )?;
    let merge = Merge::new(ctx, partial, rows, slots)?;
    let (exact, [bf16, raw]) = merge.compare(ctx, module)?;
    let expected = reference::run(&q, &cache.key, &cache.value, rows, past, capacity)?;
    let bits: Vec<u16> = bf16
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let raw: Vec<f32> = raw
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let oracle = reference::compare(&raw, &bits, &expected)?;
    let passed = exact["passed"] == true && oracle["all_passed"] == true;
    Ok(
        json!({"source":"attention_split_fine_bf16_v2","rows":rows,"past":past,"capacity":capacity,
        "slots":slots,"old_vs_new":exact,"oracle":oracle,"all_passed":passed}),
    )
}

fn mix(index: usize, seed: u32) -> u32 {
    let mut x = (index as u32).wrapping_mul(0x9e37_79b9) ^ seed;
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn unit(index: usize, seed: u32) -> f32 {
    (mix(index, seed) % 65_537) as f32 / 65_536.0
}

/// Synthetic records: about one third empty (NaN accumulators), the rest finite with
/// maxima spread over `spread`; split 0 of every query is nonempty.
fn synthetic(rows: usize, slots: usize, spread: f32, seed: u32) -> Vec<f32> {
    let mut records = Vec::with_capacity(rows * 24 * slots * RECORD);
    for record in 0..rows * 24 * slots {
        let empty = !record.is_multiple_of(slots) && mix(record, seed).is_multiple_of(3);
        if empty {
            records.extend([f32::NEG_INFINITY, 0.0]);
            records.extend([f32::NAN; 256]);
            continue;
        }
        records.push((unit(record, seed ^ 1) - 0.5) * spread);
        records.push(1.0e-3 + 32.0 * unit(record, seed ^ 2));
        records.extend((0..256).map(|c| (unit(record * 256 + c, seed ^ 3) - 0.5) * 64.0));
    }
    records
}

/// Host FP64 merge of the same records (independent of either kernel's order).
fn host_merge(records: &[f32], rows: usize, slots: usize) -> Vec<f64> {
    let mut output = vec![0.0; rows * QUERY_ROW];
    for query in 0..rows * 24 {
        let live: Vec<&[f32]> = (0..slots)
            .map(|s| &records[(query * slots + s) * RECORD..][..RECORD])
            .filter(|r| r[1] != 0.0)
            .collect();
        let top = live
            .iter()
            .map(|r| f64::from(r[0]))
            .fold(f64::NEG_INFINITY, f64::max);
        let weight = |r: &[f32]| (f64::from(r[0]) - top).exp();
        let total: f64 = live.iter().map(|r| f64::from(r[1]) * weight(r)).sum();
        for channel in 0..256 {
            let sum: f64 = live
                .iter()
                .map(|r| f64::from(r[2 + channel]) * weight(r))
                .sum();
            output[query * 256 + channel] = sum / total;
        }
    }
    output
}

fn synthetic_case(
    ctx: &Context,
    module: &Module<'_>,
    [rows, slots]: [usize; 2],
    spread: f32,
) -> Result<Value> {
    let records = synthetic(
        rows,
        slots,
        spread,
        0x51ed_270b ^ (rows * 977 + slots) as u32,
    );
    let merge = Merge::new(ctx, upload(ctx, &floats(&records))?, rows, slots)?;
    let (exact, [_, raw]) = merge.compare(ctx, module)?;
    let expected = host_merge(&records, rows, slots);
    let error = raw.chunks(4).zip(&expected).map(|(c, e)| {
        let v = f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        if v.is_finite() {
            (v - e).abs() / e.abs().max(1.0)
        } else {
            f64::INFINITY
        }
    });
    let max_error = error.fold(0.0, f64::max);
    // Loose bound: ex2.approx plus FP32 accumulation over up to 512 splits.
    let oracle = max_error <= 1.0e-4;
    Ok(
        json!({"source":"synthetic","rows":rows,"slots":slots,"max_spread":spread,"old_vs_new":exact,
        "host_fp64_max_relative_error":max_error,"host_fp64_passed":oracle,
        "all_passed":exact["passed"] == true && oracle}),
    )
}

/// Real-partial plans: every decode/verify row count at the default frozen slot
/// counts of the model capacities (16 tokens per slot, at most 85) and long context.
fn real_plans(safety: bool) -> Vec<[usize; 4]> {
    if safety {
        return vec![[1, 30, 64, 4], [5, 63, 96, 6]];
    }
    let mut plans = Vec::new();
    for capacity in [16_usize, 65, 2048, 8192, 40_960] {
        let slots = capacity.div_ceil(16).min(85);
        for past in [0, 1, 31, 32, 2687, 2688, 8191, 32_763] {
            for rows in [1, 2, 5, 8] {
                if past + rows <= capacity {
                    plans.push([rows, past, capacity, slots]);
                }
            }
        }
    }
    plans
}

fn timing(ctx: &Context, module: &Module<'_>, [rows, slots]: [usize; 2]) -> Result<Value> {
    let records = synthetic(rows, slots, 16.0, 7);
    let merge = Merge::new(ctx, upload(ctx, &floats(&records))?, rows, slots)?;
    let mut us = [0.0_f32; 2];
    for (which, slot) in us.iter_mut().enumerate() {
        merge.enqueue(module, which)?;
        ctx.synchronize()?;
        let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
        start.record()?;
        for _ in 0..32 {
            merge.enqueue(module, which)?;
        }
        end.record()?;
        end.synchronize()?;
        *slot = end.elapsed_since(&start)? * 1000.0 / 32.0;
    }
    Ok(
        json!({"rows":rows,"slots":slots,"v1_us":us[0],"v2_us":us[1],
        "scope":"synthetic merge only, CUDA events, 32 iterations; not model throughput"}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let mut cases = Vec::new();
    for plan in real_plans(safety) {
        cases.push(real_case(&ctx, &module, plan)?);
    }
    let synthetic_rows: &[usize] = if safety {
        &[1, 8]
    } else {
        &[1, 2, 3, 4, 5, 6, 7, 8]
    };
    let synthetic_slots: &[usize] = if safety {
        &[1, 3]
    } else {
        &[
            1, 2, 3, 4, 5, 7, 8, 9, 85, 128, 255, 256, 257, 340, 511, 512,
        ]
    };
    for &rows in synthetic_rows {
        for &slots in synthetic_slots {
            for spread in [1.0, 60.0] {
                cases.push(synthetic_case(&ctx, &module, [rows, slots], spread)?);
            }
        }
    }
    let timings = if safety {
        Vec::new()
    } else {
        [[1, 85], [5, 85], [8, 512]]
            .into_iter()
            .map(|p| timing(&ctx, &module, p))
            .collect::<Result<_>>()?
    };
    let resources = [V1, V2].map(|name| -> Result<Value> {
        Ok(json!({"entry":name,"resources":module.function(name)?.resources()?}))
    });
    let [r1, r2] = resources;
    Ok(json!({"kind":"attention-reduce-v2-exact-check",
        "all_passed":!cases.is_empty() && cases.iter().all(|c| c["all_passed"] == true),
        "device":ctx.info(),"jit_log":module.jit_log(),
        "tolerance":"zero between v1 and v2: every BF16 and FP32 output word",
        "authority":"attention_split_reduce_bf16 (v1); third way: FP64 attention oracle / host FP64 merge",
        "case_count":cases.len(),"cases":cases,"resources":[r1?, r2?],"timings":timings,
        "scope":if safety {"bounded sanitizer cases"} else {"standalone exact operator; no model claim"}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_records_keep_one_live_split_and_poison_empty_accumulators() {
        let records = synthetic(2, 9, 60.0, 3);
        assert_eq!(records.len(), 2 * 24 * 9 * RECORD);
        let mut empty = 0;
        for (index, record) in records.chunks(RECORD).enumerate() {
            if index % 9 == 0 {
                assert!(record[1] > 0.0);
            }
            if record[1] == 0.0 {
                empty += 1;
                assert_eq!(record[0], f32::NEG_INFINITY);
                assert!(record[2..].iter().all(|v| v.is_nan()));
            }
        }
        assert!(empty > 0);
        let merged = host_merge(&records, 2, 9);
        assert!(merged.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn real_plans_cover_every_capacity_and_the_long_context() {
        let plans = real_plans(false);
        assert!(
            plans
                .iter()
                .any(|p| p[2] == 40_960 && p[1] == 32_763 && p[3] == 85)
        );
        assert!(plans.iter().any(|p| p[3] == 1));
        assert!(plans.iter().all(|p| p[1] + p[0] <= p[2]));
        assert!(
            [1, 2, 5, 8]
                .iter()
                .all(|r| plans.iter().any(|p| p[0] == *r))
        );
    }
}
