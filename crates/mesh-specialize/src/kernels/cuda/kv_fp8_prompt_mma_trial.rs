//! CUDA operator check; timings are synthetic kernel events, not model prefill.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::{
    entry_reference::round_bf16,
    kernels::{kv_fp8_prompt_mma as plan, kv_fp8_prompt_mma_check::reference},
    kv_fp8_reference as codec,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;

#[path = "kv_fp8_prompt_mma_v2_trial.rs"]
pub(crate) mod v2;
#[path = "kv_fp8_prompt_mma_v3_trial.rs"]
pub(crate) mod v3;
#[path = "prefill_attn_vector_io_trial.rs"]
pub(crate) mod vector_io;

fn words(data: &[u16]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn upload<'a>(ctx: &'a Context, data: &[u8]) -> Result<Buffer<'a>> {
    let b = Buffer::new(ctx, data.len())?;
    b.upload(data)?;
    Ok(b)
}
fn scratch(ctx: &Context, bytes: usize) -> Result<Buffer<'_>> {
    upload(ctx, &vec![0xa5; bytes + GUARD])
}
fn download(b: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut data = vec![0; b.len()];
    b.download(&mut data)?;
    Ok(data)
}
fn guarded(b: &Buffer<'_>) -> Result<(Vec<u8>, bool)> {
    let mut data = download(b)?;
    let tail = data.split_off(data.len() - GUARD);
    Ok((data, tail.iter().all(|&x| x == 0xa5)))
}

struct Fixture {
    rows: usize,
    past: usize,
    capacity: usize,
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
}
impl Fixture {
    fn new(rows: usize, past: usize) -> Self {
        let generate = |n, seed| {
            (0..n)
                .map(|i: usize| {
                    let mut x = (i as u32).wrapping_add(seed);
                    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
                    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
                    let value = ((x % 2049) as f32 - 1024.0) / 1024.0;
                    round_bf16(if (i / 256).is_multiple_of(97) {
                        0.0
                    } else {
                        value
                    })
                })
                .collect()
        };
        let live = (rows + past) * 4 * 256;
        Self {
            rows,
            past,
            capacity: rows + past + 67,
            q: generate(rows * 24 * 256, 17),
            k: generate(live, 311),
            v: generate(live, 971),
        }
    }
}

struct Buffers<'a> {
    q: Buffer<'a>,
    input: Buffer<'a>,
    k: Buffer<'a>,
    v: Buffer<'a>,
    ks: Buffer<'a>,
    vs: Buffer<'a>,
    status: Buffer<'a>,
    work: Buffer<'a>,
    output: Buffer<'a>,
    raw: Buffer<'a>,
    unrotated_codes: Buffer<'a>,
    unrotated_scales: Buffer<'a>,
    decoded_k: Buffer<'a>,
    decoded_v: Buffer<'a>,
}

impl<'a> Buffers<'a> {
    fn new(ctx: &'a Context, f: &Fixture) -> Result<Self> {
        let live = (f.rows + f.past) * 4;
        let encoded = codec::encode_bf16_rows(&f.v, live)?;
        let codes = codec::encode_bf16_rows(&f.k, live)?;
        Ok(Self {
            q: upload(ctx, &words(&f.q))?,
            input: upload(ctx, &words(&f.k))?,
            k: scratch(ctx, f.capacity * 4 * 256)?,
            v: upload(ctx, &encoded.codes)?,
            ks: scratch(ctx, f.capacity * 4 * 2)?,
            vs: upload(ctx, &words(&encoded.scales_f16))?,
            status: scratch(ctx, f.capacity * 4 * 4)?,
            work: scratch(ctx, plan::workspace_bytes(f.rows))?,
            output: scratch(ctx, f.rows * 24 * 256 * 2)?,
            raw: scratch(ctx, f.rows * 24 * 256 * 4)?,
            unrotated_codes: upload(ctx, &codes.codes)?,
            unrotated_scales: upload(ctx, &words(&codes.scales_f16))?,
            decoded_k: scratch(ctx, f.capacity * 4 * 256 * 2)?,
            decoded_v: scratch(ctx, f.capacity * 4 * 256 * 2)?,
        })
    }
}

struct Kernels<'m, 'a> {
    v2: bool,
    append: Function<'m, 'a>,
    partial: Function<'m, 'a>,
    merge: Function<'m, 'a>,
    decode: Function<'m, 'a>,
    control: Function<'m, 'a>,
}
impl<'m, 'a> Kernels<'m, 'a> {
    fn new(module: &'m Module<'a>) -> Result<Self> {
        let partial = module.function(plan::KERNEL)?;
        partial.set_max_dynamic_shared(plan::SHARED)?;
        let control = module.function("attention_prompt_bf16_tiled")?;
        control.set_max_dynamic_shared(98304)?;
        Ok(Self {
            v2: false,
            partial,
            control,
            append: module.function(plan::APPEND)?,
            merge: module.function(plan::MERGE)?,
            decode: module.function("kv_fp8_decode_bf16_width256")?,
        })
    }
    fn append(&self, b: &Buffers<'_>, f: &Fixture) -> Result<()> {
        launch(
            &self.append,
            [u32::try_from((f.rows + f.past) * 4)?, 1, 1],
            [32, 1, 1],
            0,
            &[
                b.input.pointer(),
                b.k.pointer(),
                b.ks.pointer(),
                b.status.pointer(),
            ],
            &[u32::try_from((f.rows + f.past) * 4)?],
            None,
        )
    }
    fn candidate(&self, b: &Buffers<'_>, f: &Fixture, splits: usize, raw: bool) -> Result<()> {
        launch(
            &self.partial,
            [
                u32::try_from(f.rows.div_ceil(128))?,
                24,
                u32::try_from(splits)?,
            ],
            [256, 1, 1],
            if self.v2 {
                crate::kernels::kv_fp8_prompt_mma_v2::SHARED
            } else {
                plan::SHARED
            },
            &[
                b.q.pointer(),
                b.k.pointer(),
                b.v.pointer(),
                b.ks.pointer(),
                b.vs.pointer(),
                b.work.pointer(),
            ],
            &[
                u32::try_from(f.rows)?,
                u32::try_from(f.past)?,
                u32::try_from(f.capacity)?,
                u32::try_from(splits)?,
            ],
            Some(0.0625),
        )?;
        launch(
            &self.merge,
            if self.v2 {
                crate::kernels::kv_fp8_prompt_mma_v2::merge_grid(f.rows)?
            } else {
                [u32::try_from(f.rows)?, 24, 1]
            },
            [256, 1, 1],
            0,
            &[
                b.work.pointer(),
                b.output.pointer(),
                if raw { b.raw.pointer() } else { 0 },
            ],
            &[u32::try_from(f.rows)?, u32::try_from(splits)?],
            Some(0.0625),
        )
    }
    fn control(&self, b: &Buffers<'_>, f: &Fixture) -> Result<()> {
        for (codes, scales, output) in [
            (&b.unrotated_codes, &b.unrotated_scales, &b.decoded_k),
            (&b.v, &b.vs, &b.decoded_v),
        ] {
            launch(
                &self.decode,
                [u32::try_from((f.past + f.rows) * 4)?, 1, 1],
                [256, 1, 1],
                0,
                &[
                    codes.pointer(),
                    scales.pointer(),
                    output.pointer(),
                    b.status.pointer(),
                ],
                &[u32::try_from((f.past + f.rows) * 4)?],
                None,
            )?;
        }
        launch(
            &self.control,
            [u32::try_from(f.rows.div_ceil(64))?, 24, 1],
            [128, 1, 1],
            98304,
            &[
                b.q.pointer(),
                b.decoded_k.pointer(),
                b.decoded_v.pointer(),
                b.output.pointer(),
                0,
            ],
            &[
                u32::try_from(f.rows)?,
                u32::try_from(f.past)?,
                u32::try_from(f.capacity)?,
            ],
            Some(0.0625),
        )
    }
}

fn launch(
    function: &Function<'_, '_>,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    pointers: &[u64],
    dims: &[u32],
    scale: Option<f32>,
) -> Result<()> {
    let mut pointers = pointers.to_vec();
    let mut dims = dims.to_vec();
    let mut scale = scale;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| (p as *mut u64).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| (d as *mut u32).cast()));
    if let Some(s) = &mut scale {
        args.push((s as *mut f32).cast());
    }
    // SAFETY: Callers supply the exact entry ABI and allocations retained through synchronization.
    unsafe { function.launch(grid, block, shared, &mut args) }
}

fn e4m3(code: u8) -> f64 {
    let magnitude = code & 127;
    let exponent = magnitude >> 3;
    let fraction = magnitude & 7;
    let value = if exponent == 0 {
        f64::from(fraction) / 512.0
    } else {
        (1.0 + f64::from(fraction) / 8.0) * 2.0_f64.powi(i32::from(exponent) - 7)
    };
    if code & 128 == 0 { value } else { -value }
}
fn f16(bits: u16) -> f64 {
    let exponent = (bits >> 10) & 31;
    let fraction = bits & 1023;
    if exponent == 0 {
        f64::from(fraction) * 2.0_f64.powi(-24)
    } else {
        (1.0 + f64::from(fraction) / 1024.0) * 2.0_f64.powi(i32::from(exponent) - 15)
    }
}
fn decoded(codes: &[u8], scales: &[u8], live: usize, rotate: bool) -> Vec<f64> {
    let mut data = vec![0.0; live * 256];
    for (r, row) in data.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let scale = f16(u16::from_le_bytes([scales[r * 2], scales[r * 2 + 1]]));
        for (d, v) in row.iter_mut().enumerate() {
            *v = e4m3(codes[r * 256 + d]) * scale;
        }
        if rotate {
            reference::hadamard(row);
        }
    }
    data
}

fn errors(actual: &[u8], expected: &[f64], f: &Fixture) -> (f64, f64, bool, usize) {
    let (mut max, mut sum, mut finite, mut worst_row) = (0.0_f64, 0.0, true, 0);
    for (sample, row) in reference::rows(f.rows).into_iter().enumerate() {
        for i in 0..24 * 256 {
            let at = (row * 24 * 256 + i) * 4;
            let value = f64::from(f32::from_le_bytes([
                actual[at],
                actual[at + 1],
                actual[at + 2],
                actual[at + 3],
            ]));
            let error = (value - expected[sample * 24 * 256 + i]).abs();
            finite &= value.is_finite();
            if error > max || !value.is_finite() {
                max = if value.is_finite() {
                    error
                } else {
                    f64::INFINITY
                };
                worst_row = row;
            }
            sum += error;
        }
    }
    (max, sum / expected.len() as f64, finite, worst_row)
}

fn timed(ctx: &Context, call: impl Fn() -> Result<()>) -> Result<f32> {
    call()?;
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    start.record()?;
    call()?;
    end.record()?;
    end.synchronize()?;
    end.elapsed_since(&start)
}

fn partition(
    ctx: &Context,
    k: &Kernels<'_, '_>,
    b: &Buffers<'_>,
    f: &Fixture,
    splits: usize,
    expected: &[f64],
) -> Result<Value> {
    k.candidate(b, f, splits, true)?;
    ctx.synchronize()?;
    let (raw, rg) = guarded(&b.raw)?;
    let (bits, bg) = guarded(&b.output)?;
    let (maximum, mean, finite, worst_row) = errors(&raw, expected, f);
    let rounded: Vec<_> = bits
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|x| f32::from_bits(u32::from(u16::from_le_bytes(*x)) << 16).to_le_bytes())
        .collect();
    let (bf16_maximum, bf16_mean, bf16_finite, bf16_worst_row) = errors(&rounded, expected, f);
    k.candidate(b, f, splits, false)?;
    ctx.synchronize()?;
    let repeated = guarded(&b.output)?;
    let unchanged = download(&b.raw)?;
    let guards = rg && bg && repeated.1;
    let repeat = bits == repeated.0 && unchanged[..raw.len()] == raw;
    let raw_pass = maximum <= 2e-2 && mean <= 2e-3 && finite;
    let bf16_pass = bf16_maximum <= 2e-2 && bf16_mean <= 2e-3 && bf16_finite;
    let pass = raw_pass && bf16_pass && guards && repeat;
    Ok(
        json!({"splits":splits,"max_abs":maximum,"mean_abs":mean,"finite":finite,
            "worst_row":worst_row,"bf16_worst_row":bf16_worst_row,
            "bf16_max_abs":bf16_maximum,"bf16_mean_abs":bf16_mean,
            "repeat_and_null_raw":repeat,"all_passed":pass}),
    )
}

fn case(ctx: &Context, k: &Kernels<'_, '_>, f: &Fixture) -> Result<Value> {
    let b = Buffers::new(ctx, f)?;
    k.append(&b, f)?;
    ctx.synchronize()?;
    let live = (f.rows + f.past) * 4;
    let status = download(&b.status)?;
    let append_ok = status[..live * 4].iter().all(|&x| x == 0);
    let key = decoded(&download(&b.k)?, &download(&b.ks)?, live, true);
    let value = decoded(&download(&b.v)?, &download(&b.vs)?, live, false);
    let oracle_start = std::time::Instant::now();
    let expected = reference::oracle(&f.q, &key, &value, f.rows, f.past);
    let oracle_seconds = oracle_start.elapsed().as_secs_f64();
    let chosen = plan::splits(f.rows, f.rows + f.past);
    let mut partitions = vec![1, chosen, 8];
    partitions.sort_unstable();
    partitions.dedup();
    let mut checks = Vec::new();
    let mut all = append_ok;
    for splits in partitions {
        let check = partition(ctx, k, &b, f, splits, &expected)?;
        all &= check["all_passed"] == true;
        checks.push(check);
    }
    let summary = case_errors(&checks);
    let control_ms = timed(ctx, || k.control(&b, f))?;
    let candidate_ms = timed(ctx, || k.candidate(&b, f, chosen, false))?;
    let guards = [
        &b.k,
        &b.ks,
        &b.status,
        &b.work,
        &b.output,
        &b.raw,
        &b.decoded_k,
        &b.decoded_v,
    ]
    .into_iter()
    .map(guarded)
    .collect::<Result<Vec<_>>>()?
    .iter()
    .all(|x| x.1);
    Ok(
        json!({"rows":f.rows,"past":f.past,"oracle_query_rows":reference::rows(f.rows),"partitions":checks,
        "errors":summary,"oracle_seconds":oracle_seconds,
        "append_status_ok":append_ok,"guards_intact":guards,"all_passed":all&&guards,
        "scratch_decode_plus_tiled_bf16_ms":control_ms,"prompt_mma_plus_merge_ms":candidate_ms,
        "timing_scope":"informational synthetic CUDA events; append excluded; not model prefill"}),
    )
}

/// Conservative case summary across split schedules and raw/BF16 outputs.
fn case_errors(checks: &[Value]) -> Value {
    let (mut maximum, mut mean, mut worst_row) = (0.0_f64, 0.0_f64, 0);
    for check in checks {
        for (max_key, mean_key, row_key) in [
            ("max_abs", "mean_abs", "worst_row"),
            ("bf16_max_abs", "bf16_mean_abs", "bf16_worst_row"),
        ] {
            let error = check[max_key].as_f64().unwrap_or(f64::INFINITY);
            if error > maximum {
                maximum = error;
                worst_row = check[row_key].as_u64().unwrap_or(0);
            }
            mean = mean.max(check[mean_key].as_f64().unwrap_or(f64::INFINITY));
        }
    }
    json!({"max_abs":maximum,"mean_abs":mean,"worst_row":worst_row,
        "scope":"maximum of split-schedule/raw/BF16 maxima and means"})
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "FP8 prompt MMA requires SM120a"
    );
    let module = Module::load(&ctx, ptx)?;
    let kernels = Kernels::new(&module)?;
    let mut cases = Vec::new();
    for rows in [64, 512, 2048, 513] {
        for past in [0, 2048, 30719] {
            cases.push(case(&ctx, &kernels, &Fixture::new(rows, past))?);
        }
    }
    Ok(
        json!({"kind":"kv-fp8-prompt-mma","arithmetic_class":"CHANGED","device":info,
        "all_passed":cases.iter().all(|v|v["all_passed"]==true),"cases":cases,
        "reference":"independent host FP64 dot/softmax/PV on inverse-H256 dequantized rotated cache; first/last two rows, 63/64/127/128/129 and sixteen stride points, every head/channel",
        "limits":{"max_abs":2e-2,"mean_abs":2e-3},
        "resources":{"partial":kernels.partial.resources()?,"merge":kernels.merge.resources()?,"append":kernels.append.resources()?}}),
    )
}
