//! Opt-in launch bounds of the default NVFP4 down and FP8 SwiGLU prefill entries
//! (`MESH_SPECIALIZE_PREFILL_LAUNCH_BOUNDS=on`): each entry loaded with its header against itself
//! loaded without it, on the same operands. Launch bounds change only register allocation and
//! scheduling, so every BF16 output word must be bit-identical. The down entry runs the static-K
//! check's N = 5120, K = 17,408 rows (with its in-place residual subset); the SwiGLU runs its
//! production shape (17,408 gate/up channels, K = 5120).
use super::driver::{Context, Function, Module};
mod down_reference;
use crate::kernels::ptx_diagnostics::prepare_ptx_bounded;
use crate::kernels::ptx_launch_bounds::prefill_launch_bounds::{KERNELS, THREADS, directives};
use anyhow::{Result, anyhow, ensure};
use down_reference::{self as down, Guarded, entry_header};
use serde_json::{Value, json};
use std::ffi::c_void;

const SWIGLU_N: usize = 17_408;
const SWIGLU_K: usize = 5120;
const SWIGLU_TOKENS: usize = 64;
const SWIGLU_CHANNELS: usize = 64;
/// The entry returns without work outside these rows.
const SWIGLU_ADMITTED: std::ops::RangeInclusive<usize> = 9..=2048;
const SWIGLU_ROWS: [usize; 9] = [1, 64, 65, 106, 128, 129, 192, 512, 2048];
const POISON_WORD: u16 = 0xa5a5;
const CASE_COUNT: usize = down::CASE_COUNT + SWIGLU_ROWS.len();

/// Finite E4M3 codes spanning signs, subnormals and exponents 0..7 (xorshift32).
fn codes(count: usize, mut state: u32) -> Vec<u8> {
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state & 0x8000) >> 8) as u8 | (state % 64) as u8
        })
        .collect()
}

fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<super::driver::Buffer<'a>> {
    let buffer = super::driver::Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

/// SwiGLU activation (sized for the largest case), gate/up weights and their scales.
struct SwigluOperands<'a> {
    a: super::driver::Buffer<'a>,
    gate: super::driver::Buffer<'a>,
    up: super::driver::Buffer<'a>,
    gate_scales: super::driver::Buffer<'a>,
    up_scales: super::driver::Buffer<'a>,
    row_scales: super::driver::Buffer<'a>,
}

impl<'a> SwigluOperands<'a> {
    fn new(ctx: &'a Context) -> Result<Self> {
        let rows = SWIGLU_ROWS[SWIGLU_ROWS.len() - 1];
        let weight_scales = |seed: usize| -> Vec<u8> {
            (0..SWIGLU_N)
                .flat_map(|i| {
                    let value = 0.0625 + ((i * seed % 31) as f32) / 512.0;
                    crate::entry_reference::round_bf16(value).to_le_bytes()
                })
                .collect()
        };
        let row_scales: Vec<u8> = (0..rows)
            .flat_map(|i| (0.0625 + (i % 19) as f32 / 512.0).to_le_bytes())
            .collect();
        Ok(Self {
            a: upload(ctx, &codes(rows * SWIGLU_K, 0x1234_5678))?,
            gate: upload(ctx, &codes(SWIGLU_N * SWIGLU_K, 0x8765_4321))?,
            up: upload(ctx, &codes(SWIGLU_N * SWIGLU_K, 0x9abc_def0))?,
            gate_scales: upload(ctx, &weight_scales(17))?,
            up_scales: upload(ctx, &weight_scales(23))?,
            row_scales: upload(ctx, &row_scales)?,
        })
    }
}

/// The host caller's grid: 64-channel tiles times 64-token tiles.
const fn swiglu_grid(m: usize) -> usize {
    SWIGLU_N / SWIGLU_CHANNELS * m.div_ceil(SWIGLU_TOKENS)
}

/// Runs the SwiGLU entry into a fresh poisoned output and returns its words and guard state.
fn run_swiglu(
    ctx: &Context,
    function: &Function<'_, '_>,
    m: usize,
    operands: &SwigluOperands<'_>,
) -> Result<(Vec<u16>, bool)> {
    let out = Guarded::new(ctx, None, m * SWIGLU_N * 2)?;
    let mut slots: [u64; 10] = [
        operands.a.pointer(),
        operands.gate.pointer(),
        operands.gate_scales.pointer(),
        operands.up.pointer(),
        operands.up_scales.pointer(),
        operands.row_scales.pointer(),
        out.pointer(),
        u64::try_from(m)?,
        u64::try_from(SWIGLU_N)?,
        u64::try_from(SWIGLU_K)?,
    ];
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let grid = u32::try_from(swiglu_grid(m))?;
    // SAFETY: Slots pack the entry ABI (seven 8-byte pointers, then m, n, k as u32 in the low
    // bytes of a little-endian u64). Operands cover the largest case's rows and, with the
    // guarded output, outlive the synchronize below; static shared only.
    unsafe {
        function.launch([grid, 1, 1], [THREADS, 1, 1], 0, &mut args)?;
    }
    ctx.synchronize()?;
    let (bytes, guards) = out.read()?;
    let words = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|w| u16::from_le_bytes(*w))
        .collect();
    Ok((words, guards))
}

fn swiglu_case(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    m: usize,
    operands: &SwigluOperands<'_>,
) -> Result<Value> {
    let (old, old_guards) = run_swiglu(ctx, functions[0], m, operands)?;
    let (new, new_guards) = run_swiglu(ctx, functions[1], m, operands)?;
    let mismatches = old.iter().zip(&new).filter(|(x, y)| x != y).count();
    let unwritten = old.iter().filter(|&&w| w == POISON_WORD).count();
    let admitted = SWIGLU_ADMITTED.contains(&m);
    // Outside admission the entry must leave the output untouched; inside it must write all.
    let coverage = if admitted {
        unwritten == 0
    } else {
        unwritten == old.len()
    };
    let finite = new.iter().all(|&w| w & 0x7f80 != 0x7f80);
    let guards = old_guards && new_guards;
    let passed = mismatches == 0 && coverage && finite && guards;
    Ok(json!({"rows":m,"admitted":admitted,"grid":swiglu_grid(m),
        "bit_mismatch_count":mismatches,"compared_words":new.len(),
        "unbounded_unwritten_words":unwritten,"coverage":coverage,"finite":finite,
        "guards":guards,"all_passed":passed}))
}

/// Both prepared headers and both builds' driver resources of `kernel`, plus the pass
/// conditions: header only when on, no local memory in either build, a full block when bounded
/// and, for `.minnctapersm 2`, few enough registers for two 256-thread CTAs per SM.
fn entry_report(
    prepared: [&str; 2],
    (kernel, min_blocks): (&str, u32),
    functions: [&Function<'_, '_>; 2],
) -> Result<Value> {
    let header = |ptx: &str| entry_header(ptx, kernel).ok_or_else(|| anyhow!("PTX lacks {kernel}"));
    let (off, on) = (header(prepared[0])?, header(prepared[1])?);
    let resources = [functions[0].resources()?, functions[1].resources()?];
    let applied = on == directives(min_blocks) && off.is_empty();
    let spill_free = resources.iter().all(|r| r.local_bytes == 0);
    let threads = u32::try_from(resources[1].max_threads_per_block).is_ok_and(|t| t >= THREADS);
    let occupancy = i64::from(resources[1].registers) * i64::from(THREADS * min_blocks) <= 65_536;
    Ok(json!({"kernel":kernel,
        "header":{"unbounded":off,"bounded":on,"expected":directives(min_blocks),"applied":applied},
        "resources":{"unbounded":resources[0],"bounded":resources[1]},
        "registers":{"unbounded":resources[0].registers,"bounded":resources[1].registers},
        "local_bytes":{"unbounded":resources[0].local_bytes,"bounded":resources[1].local_bytes},
        "spill_free":spill_free,"max_threads_ok":threads,"min_blocks_register_fit":occupancy,
        "all_passed":applied && spill_free && threads && occupancy}))
}

/// `[unbounded, bounded]` of `kernel`, with `shared` dynamic bytes allowed when nonzero.
fn pair<'m, 'ctx>(
    modules: &'m [Module<'ctx>; 2],
    kernel: &str,
    shared: u32,
) -> Result<[Function<'m, 'ctx>; 2]> {
    let load = |module: &'m Module<'ctx>| -> Result<Function<'m, 'ctx>> {
        let function = module.function(kernel)?;
        if shared != 0 {
            function.set_max_dynamic_shared(shared)?;
        }
        Ok(function)
    };
    Ok([load(&modules[0])?, load(&modules[1])?])
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    // Each module is loaded with the flag set explicitly, independent of the process env; the
    // headers are prepared here only to report them.
    let prepared = [
        prepare_ptx_bounded(ptx, false, false)?,
        prepare_ptx_bounded(ptx, false, true)?,
    ];
    let modules = [
        Module::load_with_prefill_launch_bounds(&ctx, ptx, false)?,
        Module::load_with_prefill_launch_bounds(&ctx, ptx, true)?,
    ];
    let [down_entry, swiglu_entry] = KERNELS;
    let down_fns = pair(&modules, down_entry.0, down::SHARED)?;
    let swiglu_fns = pair(&modules, swiglu_entry.0, 0)?;
    let headers = [prepared[0].as_str(), prepared[1].as_str()];
    let entries = [
        entry_report(headers, down_entry, [&down_fns[0], &down_fns[1]])?,
        entry_report(headers, swiglu_entry, [&swiglu_fns[0], &swiglu_fns[1]])?,
    ];
    let mut down_cases = Vec::with_capacity(down::CASE_COUNT);
    {
        let operands = down::Operands::new(&ctx)?;
        for case in down::case_inventory() {
            let fns = [&down_fns[0], &down_fns[1]];
            down_cases.push(down::run_case(&ctx, fns, case, &operands)?);
        }
    }
    let mut swiglu_cases = Vec::with_capacity(SWIGLU_ROWS.len());
    let operands = SwigluOperands::new(&ctx)?;
    for m in SWIGLU_ROWS {
        let fns = [&swiglu_fns[0], &swiglu_fns[1]];
        swiglu_cases.push(swiglu_case(&ctx, fns, m, &operands)?);
    }
    let completed = down_cases.len() + swiglu_cases.len();
    let passed = entries.iter().all(|e| e["all_passed"] == true)
        && completed == CASE_COUNT
        && down_cases
            .iter()
            .chain(&swiglu_cases)
            .all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"prefill-launch-bounds-check","arithmetic_class":"EXACT",
        "all_passed":passed,"expected_case_count":CASE_COUNT,"completed_case_count":completed,
        "entries":entries,
        "down":{"entry":down_entry.0,"n":5120,"k":17_408,"cases":down_cases},
        "swiglu":{"entry":swiglu_entry.0,"n":SWIGLU_N,"k":SWIGLU_K,"cases":swiglu_cases},
        "gpu":ctx.info(),
        "reference":"BF16 bitwise vs the same entry loaded without launch bounds"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swiglu_grid_matches_the_host_caller() {
        assert_eq!(swiglu_grid(1), 272);
        assert_eq!(swiglu_grid(106), 544);
        assert_eq!(swiglu_grid(2048), 272 * 32);
        assert_eq!(CASE_COUNT, 14 + 9);
    }

    #[test]
    fn headers_follow_the_explicit_flag_only() {
        for (kernel, min_blocks) in KERNELS {
            let raw = format!(".entry {kernel}(\n.param .u64 p\n)\n{{ ret; }}");
            let on = prepare_ptx_bounded(&raw, false, true).unwrap();
            assert_eq!(entry_header(&on, kernel).unwrap(), directives(min_blocks));
            let off = prepare_ptx_bounded(&raw, false, false).unwrap();
            assert_eq!(entry_header(&off, kernel).unwrap(), "");
        }
    }
}
