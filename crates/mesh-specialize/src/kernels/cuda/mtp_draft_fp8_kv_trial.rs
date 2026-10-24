//! Draft attention for rows 1..=4 at several pasts: FP8 draft cache vs BF16 draft cache vs host FP64.
//! Neither device path is the oracle: the host recomputes attention from the original K/V and
//! from the dequantized FP8 planes. Cache planes start poisoned (0xa5) so unwritten rows fail.
use super::{
    driver::{Buffer, Context, Module},
    resident_attention_core::{self, Input, Shape},
    resident_state::ResidentState,
};
use crate::{
    engine::layout::Layout,
    entry_reference::round_bf16,
    kernels::{
        kv_dtype::{KvDtype, grouped},
        kv_v_format::{SessionScope, SessionVFormat},
        mtp_draft_fp8_kv::{self as layout, K_SCALE, K_STATUS, V_SCALE, V_STATUS},
        mtp_draft_fp8_kv_check::reference::{
            self as host, BF16, Bound, KERNEL, KV_HEADS, QUANTIZATION, QUERY_HEADS, WIDTH,
        },
        session_zero::Mode as ZeroMode,
    },
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const PASTS: [usize; 4] = [0, 2047, 8191, 32766];
const CHUNK: usize = 2048;

fn fixture(rows: usize, width: usize, seed: u32) -> Vec<u16> {
    (0..rows * width)
        .map(|i| {
            let x = u32::try_from(i)
                .unwrap_or(0)
                .wrapping_add(seed)
                .wrapping_mul(0x9e37_79b9);
            round_bf16((f32::from((x >> 22) as u16) - 512.0) / 512.0)
        })
        .collect()
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn upload<'a>(ctx: &'a Context, words: &[u16]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, words.len() * 2)?;
    buffer.upload(&bytes(words))?;
    Ok(buffer)
}

fn state<'a>(ctx: &'a Context, capacity: usize, fp8: bool) -> Result<ResidentState<'a>> {
    let dtype = if fp8 { KvDtype::Fp8 } else { KvDtype::Bf16 };
    let format = SessionVFormat::continuation(SessionScope::Bf16Draft, dtype)?;
    let regions = layout::regions(fp8, capacity, KV_HEADS, WIDTH)?;
    let mut state = ResidentState::new_with_format(ctx, &Layout::new(regions)?, format)?;
    state.poison_and_initialize(0xa5, ZeroMode::Selective)?;
    Ok(state)
}

fn shape(rows: usize, past: usize, capacity: usize) -> Shape {
    Shape {
        rows,
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        width: WIDTH,
        past,
        capacity,
    }
}

struct Inputs {
    k: Vec<u16>,
    v: Vec<u16>,
    q: Vec<u16>,
}

fn run_path<'a>(
    ctx: &'a Context,
    module: &Module<'_>,
    inputs: &Inputs,
    (rows, past): (usize, usize),
    fp8: bool,
) -> Result<(Vec<u16>, ResidentState<'a>)> {
    let capacity = past + rows;
    let mut state = state(ctx, capacity, fp8)?;
    let row = KV_HEADS * WIDTH;
    for begin in (0..past).step_by(CHUNK) {
        let count = (past - begin).min(CHUNK);
        let range = begin * row..(begin + count) * row;
        let (k, v) = (
            upload(ctx, &inputs.k[range.clone()])?,
            upload(ctx, &inputs.v[range])?,
        );
        resident_attention_core::append_kv(
            ctx,
            module,
            &k,
            &v,
            &mut state,
            "mtp",
            &shape(count, begin, capacity),
        )?;
    }
    let tail = past * row..(past + rows) * row;
    let (q, k, v) = (
        upload(ctx, &inputs.q)?,
        upload(ctx, &inputs.k[tail.clone()])?,
        upload(ctx, &inputs.v[tail])?,
    );
    let output = resident_attention_core::run(
        ctx,
        module,
        Input {
            q: &q,
            k: &k,
            v: &v,
        },
        &mut state,
        "mtp",
        &shape(rows, past, capacity),
    )?;
    ctx.synchronize()?;
    let mut raw = vec![0; output.len()];
    output.download(&mut raw)?;
    let words = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| u16::from_le_bytes(*x));
    Ok((words.collect(), state))
}

fn plane(state: &ResidentState<'_>, name: &str, len: usize) -> Result<Vec<u8>> {
    let mut data = vec![0; len];
    state.read_region_at(name, 0, &mut data)?;
    Ok(data)
}

fn words(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|x| u16::from_le_bytes(*x))
        .collect()
}

fn case(ctx: &Context, module: &Module<'_>, rows: usize, past: usize) -> Result<Value> {
    let live = past + rows;
    let inputs = Inputs {
        k: fixture(live, KV_HEADS * WIDTH, 311),
        v: fixture(live, KV_HEADS * WIDTH, 971),
        q: fixture(rows, QUERY_HEADS * WIDTH, 17),
    };
    let (bf16_out, _) = run_path(ctx, module, &inputs, (rows, past), false)?;
    let (fp8_out, state) = run_path(ctx, module, &inputs, (rows, past), true)?;
    let cache_rows = live * KV_HEADS;
    let key = plane(&state, layout::K, cache_rows * WIDTH)?;
    let value = plane(&state, layout::V, cache_rows * WIDTH)?;
    let key_scale = words(&plane(&state, K_SCALE, cache_rows * 2)?);
    let value_scale = words(&plane(&state, V_SCALE, cache_rows * 2)?);
    let statuses_zero =
        [K_STATUS, V_STATUS]
            .iter()
            .try_fold(true, |all, name| -> Result<bool> {
                Ok(all && plane(&state, name, cache_rows * 4)?.iter().all(|b| *b == 0))
            })?;
    let dequantized = (
        host::decode(&key, &key_scale, cache_rows, true),
        host::decode(&value, &value_scale, cache_rows, false),
    );
    let original = |plane: &[u16]| plane.iter().map(|x| host::bf16(*x)).collect::<Vec<_>>();
    let originals = (original(&inputs.k), original(&inputs.v));
    let from_original = host::attention(&inputs.q, (&originals.0, &originals.1), rows, past);
    let from_codes = host::attention(&inputs.q, (&dequantized.0, &dequantized.1), rows, past);
    let as_f64 = |out: &[u16]| out.iter().map(|x| host::bf16(*x)).collect::<Vec<_>>();
    let (bf16_out, fp8_out) = (as_f64(&bf16_out), as_f64(&fp8_out));
    let measure = |name: &'static str, (a, b): (&[f64], &[f64]), bound: Bound| {
        let (max, mean) = host::errors(a, b);
        json!({"comparison": name, "max_abs": max, "mean_abs": mean, "bound_max": bound.max,
            "bound_mean": bound.mean, "passed": bound.admits((max, mean))})
    };
    let results = [
        measure("bf16_path_vs_host_fp64", (&bf16_out, &from_original), BF16),
        measure(
            "fp8_path_vs_host_fp64_dequantized",
            (&fp8_out, &from_codes),
            KERNEL,
        ),
        measure("fp8_path_vs_bf16_path", (&fp8_out, &bf16_out), QUANTIZATION),
        measure(
            "fp8_path_vs_host_fp64_original",
            (&fp8_out, &from_original),
            QUANTIZATION,
        ),
    ];
    let passed = statuses_zero && results.iter().all(|r| r["passed"] == true);
    Ok(
        json!({"rows": rows, "past": past, "statuses_zero": statuses_zero,
        "comparisons": results, "all_passed": passed}),
    )
}

fn resources(module: &Module<'_>) -> Result<Value> {
    let names = [
        grouped::KERNELS[0],
        grouped::KERNELS[2],
        grouped::APPEND[0],
        grouped::APPEND[1],
    ];
    let mut report = Vec::new();
    for name in names.into_iter().chain(["attention_split_reduce_bf16"]) {
        let r = module.function(name)?.resources()?;
        report.push(
            json!({"kernel": name, "registers": r.registers, "local_bytes": r.local_bytes,
            "static_shared_bytes": r.static_shared_bytes}),
        );
    }
    Ok(Value::Array(report))
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = Module::load(&ctx, ptx)?;
    let mut cases = Vec::new();
    for past in PASTS {
        for rows in 1..=4 {
            cases.push(case(&ctx, &module, rows, past)?);
        }
    }
    ensure!(cases.len() == 16, "incomplete draft FP8 KV check coverage");
    // Both grouped kernels predate this path and spill on the base build too (rows 2..=4:
    // 248 B, rows 1: 88 B, 6ff61c633), so the gate covers only the entries this path adds.
    let preexisting = [grouped::KERNELS[0], grouped::KERNELS[2]];
    let local_zero = resources(&module)?.as_array().is_some_and(|all| {
        all.iter()
            .filter(|r| !preexisting.iter().any(|name| r["kernel"] == *name))
            .all(|r| r["local_bytes"] == 0)
    });
    let all_passed = local_zero && cases.iter().all(|c| c["all_passed"] == true);
    Ok(json!({"class": "CHANGED", "flag": layout::ENV,
        "reference": "host FP64 attention over original BF16 K/V and over dequantized FP8 planes (K inverse-rotated); BF16 path = existing draft split attention",
        "resources": resources(&module)?, "local_memory_rejected": !local_zero,
        "preexisting_spill_exempt": preexisting, "cases": cases,
        "all_passed": all_passed}))
}
