//! Synthetic operator qualification, not a model prefill measurement.
use super::driver::{
    Buffer, Context, Function, Module,
    graph::tensor_map::{Promotion, Swizzle, Tiled2d},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const N: usize = 17408;
const K: usize = 5120;
const GUARD: usize = 64;

fn random_codes(count: usize, mut state: u32) -> Vec<u8> {
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            // Finite E4M3 values spanning signs, subnormals, and exponents 0..7.
            ((state & 0x8000) >> 8) as u8 | (state % 64) as u8
        })
        .collect()
}

fn upload<'a>(ctx: &'a Context, data: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, data.len())?;
    buffer.upload(data)?;
    Ok(buffer)
}

fn tensor_map<'a>(
    ctx: &'a Context,
    buffer: &Buffer<'_>,
    rows: usize,
    box_rows: u32,
) -> Result<Buffer<'a>> {
    let encoded = Tiled2d {
        address: buffer.pointer(),
        rows: rows as u64,
        columns: K as u64,
        row_bytes: K as u64,
        box_rows,
        box_columns: 128,
        swizzle: Swizzle::Bytes128,
        promotion: Promotion::None,
    }
    .encode(ctx)?;
    upload(ctx, &encoded.0)
}

struct Inputs<'a> {
    a: Buffer<'a>,
    gate: Buffer<'a>,
    up: Buffer<'a>,
    gs: Buffer<'a>,
    us: Buffer<'a>,
    scales: Buffer<'a>,
}
impl<'a> Inputs<'a> {
    fn new(ctx: &'a Context, rows: usize) -> Result<Self> {
        let weight_scales = |seed: usize| {
            (0..N)
                .flat_map(|i| {
                    let value = 0.0625 + ((i * seed % 31) as f32) / 512.0;
                    crate::entry_reference::round_bf16(value).to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        Ok(Self {
            a: upload(ctx, &random_codes(rows * K, 0x1234_5678))?,
            gate: upload(ctx, &random_codes(N * K, 0x8765_4321))?,
            up: upload(ctx, &random_codes(N * K, 0x9abc_def0))?,
            gs: upload(ctx, &weight_scales(17))?,
            us: upload(ctx, &weight_scales(23))?,
            scales: upload(
                ctx,
                &(0..rows)
                    .flat_map(|i| (0.0625 + (i % 19) as f32 / 512.0).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
        })
    }
    fn launch(
        &self,
        function: &Function<'_, '_>,
        output: &Buffer<'_>,
        rows: usize,
        maps: &[Buffer<'_>],
    ) -> Result<()> {
        let mut pointers = [
            self.a.pointer(),
            self.gate.pointer(),
            self.gs.pointer(),
            self.up.pointer(),
            self.us.pointer(),
            self.scales.pointer(),
            output.pointer(),
        ];
        let mut dims = [u32::try_from(rows)?, u32::try_from(N)?, u32::try_from(K)?];
        let mut map_ptrs: Vec<_> = maps.iter().map(Buffer::pointer).collect();
        let mut args: Vec<*mut c_void> = pointers
            .iter_mut()
            .map(|p| (p as *mut u64).cast())
            .collect();
        args.extend(dims.iter_mut().map(|p| (p as *mut u32).cast()));
        args.extend(map_ptrs.iter_mut().map(|p| (p as *mut u64).cast()));
        let tile = if maps.is_empty() { 64 } else { 128 };
        let grid = [u32::try_from(N / tile * rows.div_ceil(tile))?, 1, 1];
        // SAFETY: Both entry ABIs share these seven pointers and three dimensions;
        // only the TMA entry adds the three encoded maps. All buffers outlive synchronization.
        unsafe {
            function.launch(
                grid,
                [256, 1, 1],
                if maps.is_empty() { 0 } else { 99_392 },
                &mut args,
            )
        }
    }
}

fn compare(actual: &[u8], expected: &[u8]) -> Value {
    let mut max_abs = 0.0_f32;
    let mut mismatches = 0_usize;
    let mut outside_ulp = 0_usize;
    let mut finite = true;
    for (a, b) in actual
        .as_chunks::<2>()
        .0
        .iter()
        .zip(expected.as_chunks::<2>().0)
    {
        let a = u16::from_le_bytes(*a);
        let b = u16::from_le_bytes(*b);
        let av = f32::from_bits(u32::from(a) << 16);
        let bv = f32::from_bits(u32::from(b) << 16);
        let diff = (av - bv).abs();
        // One reference BF16 ULP, including subnormal spacing and signed zero.
        let exponent = i32::from((b >> 7) & 255);
        let ulp = 2.0_f32.powi(exponent.max(1) - 134);
        finite &= av.is_finite() && bv.is_finite();
        max_abs = max_abs.max(diff);
        mismatches += usize::from(a != b);
        outside_ulp += usize::from(!diff.is_finite() || diff > ulp);
    }
    let count = actual.len() / 2;
    json!({"max_abs_diff":max_abs,"mismatch_count":mismatches,
        "outside_one_bf16_ulp":outside_ulp,"outputs":count,"finite":finite,
        "all_passed":finite && outside_ulp * 1000 <= count})
}

fn case(
    ctx: &Context,
    reference: &Function<'_, '_>,
    candidate: &Function<'_, '_>,
    rows: usize,
) -> Result<Value> {
    let inputs = Inputs::new(ctx, rows)?;
    let bytes = rows * N * 2;
    let expected = upload(ctx, &vec![0xa5; bytes + GUARD])?;
    let actual = upload(ctx, &vec![0xa5; bytes + GUARD])?;
    let maps = [
        tensor_map(ctx, &inputs.a, rows, 128)?,
        tensor_map(ctx, &inputs.gate, N, 32)?,
        tensor_map(ctx, &inputs.up, N, 32)?,
    ];
    inputs.launch(reference, &expected, rows, &[])?;
    inputs.launch(candidate, &actual, rows, &maps)?;
    ctx.synchronize()?;
    let mut control = vec![0; bytes + GUARD];
    let mut output = vec![0; bytes + GUARD];
    expected.download(&mut control)?;
    actual.download(&mut output)?;
    let guards = control[bytes..]
        .iter()
        .chain(&output[bytes..])
        .all(|&b| b == 0xa5);
    let mut result = compare(&output[..bytes], &control[..bytes]);
    let passed = result["all_passed"] == true && guards;
    result["all_passed"] = json!(passed);
    result["guards_intact"] = json!(guards);
    result["rows"] = json!(rows);
    Ok(result)
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "SwiGLU Bulk requires SM120a"
    );
    let module = Module::load(&ctx, ptx)?;
    let reference = module.function("fp8_a8_swiglu_prefill_mxf8")?;
    let candidate = module.function("fp8_a8_swiglu_prefill_tma_t128r256")?;
    candidate.set_max_dynamic_shared(99_392)?;
    let mut cases = Vec::new();
    for rows in [193, 512, 2048] {
        cases.push(case(&ctx, &reference, &candidate, rows)?);
    }
    Ok(
        json!({"kind":"fp8-swiglu-tma-check","n_interleaved":34816,"k":K,
        "layout":"separate gate/up tensors, 32 gate then 32 up rows per shared warp tile",
        "reference":"fp8_a8_swiglu_prefill_mxf8","cases":cases,
        "all_passed":cases.iter().all(|c|c["all_passed"]==true),
        "resources":candidate.resources()?,"bound":"at least 99.9% within one BF16 ULP of reference"}),
    )
}
