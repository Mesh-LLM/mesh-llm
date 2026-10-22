//! `kv-fp8-hw-decode-check`: the hardware `cvt.rn.f16x2.e4m3x2` FP8 KV decode against the
//! software bit decode, bit for bit. (a) Every E4M3FN code times a scale set through
//! `kv_fp8_hw_decode_probe`, also against an independent host FP64 decode, then the prefix
//! decode kernel and its `_hw` twin over 1, 5 and 2048 rows against the host codec
//! reference. (b) Every changed split/verify partial entry and its `_hw` twin on the same
//! random FP8 cache at past 0, 2047 and 32767, comparing the whole partial workspace.
use super::driver::{Buffer, Context, Function, Module};
use crate::entry_reference::round_bf16;
use anyhow::Result;
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
const FILL: u8 = 0xa5;
/// FP16 scales: smallest subnormals, largest subnormal, smallest normal, typical KV scales,
/// one, one plus an ulp, large and largest finite.
const SCALES: [u16; 12] = [
    0x0001, 0x0002, 0x03ff, 0x0400, 0x1c00, 0x2e66, 0x3555, 0x3c00, 0x3c01, 0x4900, 0x7800, 0x7bff,
];
const DECODE_ROWS: [usize; 3] = [1, 5, 2048];
const PASTS: [usize; 3] = [0, 2047, 32767];
const SPARE: usize = 19;
const SLOTS: u32 = 85;
const VERIFY_ROWS: usize = 5;
const ATTENTION_SCALE: f32 = 0.0625;
/// (software entry, rows, block): each runs by value and in its `_position` form.
const SPLIT_ENTRIES: [(&str, usize, u32); 5] = [
    ("attention_split_decode_fp8", 1, 192),
    ("attention_split_fp8", VERIFY_ROWS, 192),
    ("attention_split_fine_fp8", VERIFY_ROWS, 192),
    ("attention_split_fine_fp8_v2", VERIFY_ROWS, 192),
    ("attention_split_fine_fp8_mma", VERIFY_ROWS, 128),
];

fn mix(index: usize, seed: u32) -> u32 {
    let mut x = (index as u32).wrapping_mul(0x9e37_79b9).wrapping_add(seed);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Random finite E4M3FN code; the NaN codes 0x7f/0xff become the adjacent +-448.
fn random_code(index: usize, seed: u32) -> u8 {
    let code = mix(index, seed) as u8;
    if code & 0x7f == 0x7f { code - 1 } else { code }
}

/// Random positive normal FP16 scale in [2^-10, 2^-4).
fn random_scale(index: usize, seed: u32) -> u16 {
    0x1400 + (mix(index, seed) % 0x1800) as u16
}

/// Independent host E4M3FN value (finite codes only).
fn host_e4m3(code: u8) -> f64 {
    let exponent = i32::from((code >> 3) & 0xf);
    let mantissa = f64::from(code & 7);
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2_f64.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2_f64.powi(exponent - 7)
    };
    if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// Independent host binary16 value (finite positive scales only).
fn host_f16(bits: u16) -> f64 {
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f64::from(bits & 0x3ff);
    if exponent == 0 {
        fraction * 2_f64.powi(-24)
    } else {
        (1.0 + fraction / 1024.0) * 2_f64.powi(exponent - 15)
    }
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn halves(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|x| u16::from_le_bytes(*x))
        .collect()
}

fn upload<'a>(ctx: &'a Context, data: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, data.len())?;
    buffer.upload(data)?;
    Ok(buffer)
}

fn scratch(ctx: &Context, size: usize) -> Result<Buffer<'_>> {
    let buffer = Buffer::new(ctx, size + GUARD)?;
    buffer.upload(&vec![FILL; size + GUARD])?;
    Ok(buffer)
}

/// Payload and whether the trailing guard is intact.
fn guarded(buffer: &Buffer<'_>) -> Result<(Vec<u8>, bool)> {
    let mut data = vec![0; buffer.len()];
    buffer.download(&mut data)?;
    let guard = data.split_off(data.len() - GUARD);
    Ok((data, guard.iter().all(|&x| x == FILL)))
}

/// Count of differing `width`-byte elements and the first differing element index.
fn mismatches(a: &[u8], b: &[u8], width: usize) -> (usize, Option<usize>) {
    let (a, b) = (a.chunks(width), b.chunks(width));
    let differing: Vec<usize> = a
        .zip(b)
        .enumerate()
        .filter_map(|(index, (x, y))| (x != y).then_some(index))
        .collect();
    (differing.len(), differing.first().copied())
}

/// Launch with pointer arguments, then u32 arguments, then an optional trailing f32.
///
/// # Safety
/// The argument list must match the entry ABI and every pointer must stay live until the
/// caller synchronizes.
unsafe fn launch(
    function: &Function<'_, '_>,
    (grid, block): ([u32; 3], u32),
    mut pointers: Vec<u64>,
    mut dims: Vec<u32>,
    scale: Option<f32>,
) -> Result<()> {
    let mut scale = scale;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| (p as *mut u64).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| (d as *mut u32).cast::<c_void>()));
    if let Some(value) = scale.as_mut() {
        args.push((value as *mut f32).cast());
    }
    // SAFETY: Forwarded contract; all entries use static shared memory only.
    unsafe { function.launch(grid, [block, 1, 1], 0, &mut args) }
}

/// (a1) All 256 codes times every scale: software vs hardware vs host FP64.
fn code_table(ctx: &Context, module: &Module<'_>) -> Result<Value> {
    let probe = module.function("kv_fp8_hw_decode_probe")?;
    let count = SCALES.len();
    let scales = upload(ctx, &bytes(&SCALES))?;
    let (software, hardware) = (scratch(ctx, count * 512)?, scratch(ctx, count * 512)?);
    let pointers = vec![scales.pointer(), software.pointer(), hardware.pointer()];
    // SAFETY: Probe ABI; outputs hold `count * 128` u32 each and are synchronized below.
    let launched = unsafe {
        launch(
            &probe,
            ([count as u32, 1, 1], 128),
            pointers,
            vec![count as u32],
            None,
        )
    };
    let sync = ctx.synchronize();
    launched?;
    sync?;
    let ((software, software_guard), (hardware, hardware_guard)) =
        (guarded(&software)?, guarded(&hardware)?);
    let (software, hardware) = (halves(&software), halves(&hardware));
    let mut finite_mismatch = Vec::new();
    let mut reference_mismatch = Vec::new();
    let mut nan_codes = Vec::new();
    for (row, &scale) in SCALES.iter().enumerate() {
        for code in 0..=255_u8 {
            let index = row * 256 + usize::from(code);
            let (sw, hw) = (software[index], hardware[index]);
            if code & 0x7f == 0x7f {
                nan_codes
                    .push(json!({"scale": scale, "code": code, "software": sw, "hardware": hw}));
                continue;
            }
            let expected = round_bf16((host_e4m3(code) * host_f16(scale)) as f32);
            if sw != hw {
                finite_mismatch
                    .push(json!({"scale": scale, "code": code, "software": sw, "hardware": hw}));
            }
            if sw != expected {
                reference_mismatch.push(
                    json!({"scale": scale, "code": code, "software": sw, "reference": expected}),
                );
            }
        }
    }
    let passed = finite_mismatch.is_empty()
        && reference_mismatch.is_empty()
        && software_guard
        && hardware_guard;
    Ok(json!({"scales_f16": SCALES, "finite_codes_per_scale": 254,
        "software_vs_hardware_mismatches": finite_mismatch,
        "software_vs_host_fp64_mismatches": reference_mismatch,
        "nan_codes_observed": nan_codes,
        "nan_codes_note": "0x7f/0xff: software decodes 480*scale, hardware NaN; never encoded, rejected by the decode status, excluded by every reader contract",
        "guards_intact": software_guard && hardware_guard, "all_passed": passed}))
}

/// Prefix decode codes/scales: random finite rows, plus one NaN-code row and one invalid
/// scale row whenever `rows > 7`, so the status/zero path is compared too.
fn decode_inputs(rows: usize) -> (Vec<u8>, Vec<u16>) {
    let mut codes: Vec<u8> = (0..rows * 256).map(|i| random_code(i, 41)).collect();
    let mut scales: Vec<u16> = (0..rows).map(|i| random_scale(i, 43)).collect();
    if rows > 7 {
        codes[3 * 256 + 17] = 0x7f;
        scales[7] = 0;
    }
    (codes, scales)
}

/// Run one prefix decode entry; returns (BF16 bytes, status bytes, guards intact).
fn run_decode(
    ctx: &Context,
    function: &Function<'_, '_>,
    codes: &Buffer<'_>,
    scales: &Buffer<'_>,
    rows: usize,
) -> Result<(Vec<u8>, Vec<u8>, bool)> {
    let (output, status) = (scratch(ctx, rows * 512)?, scratch(ctx, rows * 4)?);
    let pointers = vec![
        codes.pointer(),
        scales.pointer(),
        output.pointer(),
        status.pointer(),
    ];
    // SAFETY: Decode ABI with exact row extents; synchronized below.
    let launched = unsafe {
        launch(
            function,
            ([rows as u32, 1, 1], 256),
            pointers,
            vec![rows as u32],
            None,
        )
    };
    let sync = ctx.synchronize();
    launched?;
    sync?;
    let ((values, values_guard), (status, status_guard)) = (guarded(&output)?, guarded(&status)?);
    Ok((values, status, values_guard && status_guard))
}

/// (a2) `kv_fp8_decode_bf16_width256` vs `_hw` vs the host codec reference.
fn prefix_decode(ctx: &Context, module: &Module<'_>, rows: usize) -> Result<Value> {
    let software = module.function("kv_fp8_decode_bf16_width256")?;
    let hardware = module.function("kv_fp8_decode_bf16_width256_hw")?;
    let (codes, scales) = decode_inputs(rows);
    let reference = crate::kv_fp8_reference::decode_bf16_rows(&codes, &scales, rows)?;
    let (codes_buffer, scales_buffer) = (upload(ctx, &codes)?, upload(ctx, &bytes(&scales))?);
    let (sw_values, sw_status, sw_guard) =
        run_decode(ctx, &software, &codes_buffer, &scales_buffer, rows)?;
    let (hw_values, hw_status, hw_guard) =
        run_decode(ctx, &hardware, &codes_buffer, &scales_buffer, rows)?;
    let (value_mismatches, first) = mismatches(&sw_values, &hw_values, 2);
    let status_identical = sw_status == hw_status;
    let reference_values = bytes(&reference.values_bf16);
    let reference_status: Vec<u8> = reference
        .status
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let (reference_mismatches, _) = mismatches(&sw_values, &reference_values, 2);
    let reference_status_identical = sw_status == reference_status;
    let invalid_rows = reference.status.iter().filter(|&&s| s != 0).count();
    let passed = value_mismatches == 0
        && status_identical
        && reference_mismatches == 0
        && reference_status_identical
        && sw_guard
        && hw_guard;
    Ok(json!({"rows": rows, "invalid_rows": invalid_rows,
        "bf16_mismatches_hw_vs_sw": value_mismatches, "first_mismatch": first,
        "status_identical": status_identical,
        "bf16_mismatches_sw_vs_host_reference": reference_mismatches,
        "status_matches_host_reference": reference_status_identical,
        "guards_intact": sw_guard && hw_guard, "all_passed": passed}))
}

/// One random FP8 cache shared by every split pair at one past.
struct Cache<'ctx> {
    q: Buffer<'ctx>,
    k: Buffer<'ctx>,
    v: Buffer<'ctx>,
    k_scale: Buffer<'ctx>,
    v_scale: Buffer<'ctx>,
    position: Buffer<'ctx>,
    past: usize,
    capacity: usize,
}

impl<'ctx> Cache<'ctx> {
    /// Rows past the initialized prefix hold NaN codes and NaN scales and must never be read.
    fn new(ctx: &'ctx Context, past: usize) -> Result<Self> {
        let capacity = past + VERIFY_ROWS + SPARE;
        let live = (past + VERIFY_ROWS) * 4;
        let codes = |seed| {
            let mut codes: Vec<u8> = (0..live * 256).map(|i| random_code(i, seed)).collect();
            codes.resize(capacity * 4 * 256, 0x7f);
            codes
        };
        let scales = |seed| {
            let mut scales: Vec<u16> = (0..live).map(|i| random_scale(i, seed)).collect();
            scales.resize(capacity * 4, 0x7e00);
            bytes(&scales)
        };
        let q: Vec<u16> = (0..VERIFY_ROWS * 24 * 256)
            .map(|i| round_bf16(((mix(i, 17) % 1025) as f32 - 512.0) / 512.0))
            .collect();
        Ok(Self {
            q: upload(ctx, &bytes(&q))?,
            k: upload(ctx, &codes(311))?,
            v: upload(ctx, &codes(971))?,
            k_scale: upload(ctx, &scales(313))?,
            v_scale: upload(ctx, &scales(977))?,
            position: upload(ctx, &(past as u32).to_le_bytes())?,
            past,
            capacity,
        })
    }

    /// Launch one split partial entry into `workspace`.
    fn launch(
        &self,
        function: &Function<'_, '_>,
        (rows, block, positional): (usize, u32, bool),
        workspace: &Buffer<'_>,
    ) -> Result<()> {
        let mut pointers = vec![
            self.q.pointer(),
            self.k.pointer(),
            self.v.pointer(),
            self.k_scale.pointer(),
            self.v_scale.pointer(),
            workspace.pointer(),
        ];
        let mut dims = vec![rows as u32, 24, 4, 256, self.past as u32];
        dims.extend([self.capacity as u32, SLOTS]);
        if positional {
            pointers.push(self.position.pointer());
            dims.remove(4);
        }
        // SAFETY: Split partial ABI (by value or device position) with admitted extents;
        // the caller synchronizes before any buffer is released.
        unsafe {
            launch(
                function,
                ([4, SLOTS, 1], block),
                pointers,
                dims,
                Some(ATTENTION_SCALE),
            )
        }
    }
}

/// (b) One software entry and its `_hw` twin into fresh guarded workspaces.
fn split_pair(
    ctx: &Context,
    module: &Module<'_>,
    cache: &Cache<'_>,
    (base, rows, block): (&str, usize, u32),
    positional: bool,
) -> Result<Value> {
    let (software, hardware) = if positional {
        (format!("{base}_position"), format!("{base}_hw_position"))
    } else {
        (base.to_owned(), format!("{base}_hw"))
    };
    let bytes = rows * 24 * SLOTS as usize * 258 * 4;
    let mut outputs = Vec::new();
    for name in [&software, &hardware] {
        let function = module.function(name)?;
        let workspace = scratch(ctx, bytes)?;
        let launched = cache.launch(&function, (rows, block, positional), &workspace);
        let sync = ctx.synchronize();
        launched?;
        sync?;
        outputs.push(guarded(&workspace)?);
    }
    let (count, first) = mismatches(&outputs[0].0, &outputs[1].0, 4);
    let written = outputs[0].0.iter().any(|&x| x != FILL);
    let guards = outputs[0].1 && outputs[1].1;
    Ok(
        json!({"software": software, "hardware": hardware, "rows": rows, "past": cache.past,
        "capacity": cache.capacity, "split_slots": SLOTS, "block": block,
        "workspace_written": written, "f32_mismatches": count, "first_mismatch": first,
        "guards_intact": guards, "all_passed": count == 0 && guards}),
    )
}

/// Hardware vs software FP8 KV decode qualification; see the module docs.
pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    let module = Module::load(&ctx, ptx)?;
    let codes = code_table(&ctx, &module)?;
    let mut decode = Vec::new();
    for rows in DECODE_ROWS {
        decode.push(prefix_decode(&ctx, &module, rows)?);
    }
    let mut split = Vec::new();
    for past in PASTS {
        let cache = Cache::new(&ctx, past)?;
        for entry in SPLIT_ENTRIES {
            for positional in [false, true] {
                split.push(split_pair(&ctx, &module, &cache, entry, positional)?);
            }
        }
    }
    let passed = [&codes]
        .into_iter()
        .chain(&decode)
        .chain(&split)
        .all(|case| case["all_passed"] == true);
    Ok(
        json!({"kind": "kv-fp8-hw-decode", "device": info, "all_passed": passed,
        "env": crate::kernels::kv_dtype::HW_DECODE_ENV, "code_table": codes,
        "prefix_decode": decode, "split_partials": split,
        "scope": "bit equality of software and hardware E4M3FN decode; no timing"}),
    )
}
