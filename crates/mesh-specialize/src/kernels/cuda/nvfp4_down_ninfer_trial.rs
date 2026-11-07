//! Static-K NVFP4 down candidates (`MESH_SPECIALIZE_NVFP4_DOWN_NINFER=on|ua|fold`), each against the default
//! `nvfp4_a4_linear_add_prefill_t32ldm_r128` on the same operands: bitwise BF16 equality of every
//! output word at the real MLP down shape (N = 5120, K = 17,408), poisoned guard bands around the
//! output and residual, residual left untouched when distinct (production passes `post_sum` as
//! residual and `hidden` as output), plus in-place cases. The default is the qualified reference;
//! this check only certifies that the candidate reproduces it bit for bit.
use super::driver::{Buffer, Context, Function, Module};
use crate::kernels::ptx_diagnostics::prepare_ptx;
use crate::kernels::ptx_launch_bounds::nvfp4_down_ninfer::{
    FOLD_KERNEL, KERNEL, UA_KERNEL, directives,
};
use crate::nvfp4_linear_reference::swizzle_weight_scales;
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const CURRENT: &str = "nvfp4_a4_linear_add_prefill_t32ldm_r128";
const CANDIDATES: [&str; 3] = [KERNEL, UA_KERNEL, FOLD_KERNEL];
pub(super) const SHARED: u32 = 46_080;
const THREADS: u32 = 256;
const TOKENS: usize = 32;
const N: usize = 5120;
const K: usize = 17_408;
const FACTOR: f32 = 0.012_345_678;
const ROWS: [usize; 11] = [1, 31, 32, 33, 64, 106, 128, 129, 192, 512, 2048];
/// Rows also run with `residual == out`, the epilogue's in-place contract.
const IN_PLACE_ROWS: [usize; 3] = [33, 106, 2048];
pub(super) const CASE_COUNT: usize = ROWS.len() + IN_PLACE_ROWS.len();
const GUARD: usize = 256;
const POISON: u8 = 0xa5;

/// SplitMix64.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn bytes(&mut self, count: usize) -> Vec<u8> {
        (0..count).map(|_| self.next() as u8).collect()
    }

    /// Positive finite UE4M3 group scales in [0.5, 1.875].
    fn scales(&mut self, count: usize) -> Vec<u8> {
        (0..count)
            .map(|_| 0x30 + (self.next() % 0x10) as u8)
            .collect()
    }

    /// Finite BF16 residuals in [-8, 8].
    fn residual(&mut self, count: usize) -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                let value = (self.next() % 2049) as f32 / 128.0 - 8.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }
}

/// A device buffer with `GUARD` poisoned bytes on both sides of its payload.
pub(super) struct Guarded<'a> {
    buffer: Buffer<'a>,
    bytes: usize,
}

impl<'a> Guarded<'a> {
    pub(super) fn new(ctx: &'a Context, payload: Option<&[u8]>, bytes: usize) -> Result<Self> {
        let buffer = Buffer::new(ctx, bytes + 2 * GUARD)?;
        buffer.upload(&vec![POISON; bytes + 2 * GUARD])?;
        if let Some(payload) = payload {
            buffer.upload_at(GUARD, payload)?;
        }
        Ok(Self { buffer, bytes })
    }

    pub(super) fn pointer(&self) -> u64 {
        self.buffer.pointer() + GUARD as u64
    }

    /// Payload and whether both guard bands still hold the poison byte.
    pub(super) fn read(&self) -> Result<(Vec<u8>, bool)> {
        let mut bytes = vec![0; self.bytes + 2 * GUARD];
        self.buffer.download(&mut bytes)?;
        let guards = bytes[..GUARD]
            .iter()
            .chain(&bytes[GUARD + self.bytes..])
            .all(|&b| b == POISON);
        Ok((bytes[GUARD..GUARD + self.bytes].to_vec(), guards))
    }
}

/// Weight codes and swizzled scales (shared by every case) and the largest activation set.
pub(super) struct Operands<'a> {
    w: Buffer<'a>,
    sw: Buffer<'a>,
    a: Buffer<'a>,
    sa: Buffer<'a>,
    residual: Vec<u8>,
}

impl<'a> Operands<'a> {
    pub(super) fn new(ctx: &'a Context) -> Result<Self> {
        let mut stream = Stream(0x5_eedd_0b41_7408);
        let rows = ROWS[ROWS.len() - 1];
        let swizzled = swizzle_weight_scales(N, K, &stream.scales(N * K / 16))?;
        Ok(Self {
            w: upload(ctx, &stream.bytes(N * K / 2))?,
            sw: upload(ctx, &swizzled)?,
            a: upload(ctx, &stream.bytes(rows * K / 2))?,
            sa: upload(ctx, &stream.scales(rows * K / 16))?,
            residual: stream.residual(rows * N),
        })
    }
}

fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

#[derive(Clone, Copy)]
pub(super) struct Case {
    m: usize,
    in_place: bool,
}

pub(super) fn case_inventory() -> Vec<Case> {
    let distinct = ROWS.map(|m| Case { m, in_place: false });
    let in_place = IN_PLACE_ROWS.map(|m| Case { m, in_place: true });
    distinct.into_iter().chain(in_place).collect()
}

const fn grid(m: usize) -> [usize; 2] {
    [N / 128, m.div_ceil(TOKENS)]
}

/// Output words (and the residual buffer after the launch) of one entry for one case.
struct Run {
    out: Vec<u8>,
    out_guards: bool,
    residual: Vec<u8>,
    residual_guards: bool,
}

fn run_entry(
    ctx: &Context,
    function: &Function<'_, '_>,
    case: Case,
    operands: &Operands<'_>,
) -> Result<Run> {
    let bytes = case.m * N * 2;
    let residual = Guarded::new(ctx, Some(&operands.residual[..bytes]), bytes)?;
    let distinct = Guarded::new(ctx, None, bytes)?;
    let out = if case.in_place { &residual } else { &distinct };
    let mut slots: [u64; 10] = [
        operands.a.pointer(),
        operands.w.pointer(),
        operands.sa.pointer(),
        operands.sw.pointer(),
        residual.pointer(),
        out.pointer(),
        u64::try_from(case.m)?,
        u64::try_from(N)?,
        u64::try_from(K)?,
        u64::from(FACTOR.to_bits()),
    ];
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let [x, y] = grid(case.m);
    // SAFETY: Slots pack the entry ABI (six 8-byte pointers, then m, n, k as u32 and the f32
    // factor, each in the low bytes of a little-endian u64). Operands and the guarded buffers
    // outlive the synchronize below; the activation buffers cover the largest case's rows.
    unsafe {
        function.launch(
            [u32::try_from(x)?, u32::try_from(y)?, 1],
            [THREADS, 1, 1],
            SHARED,
            &mut args,
        )?;
    }
    ctx.synchronize()?;
    let (out_bytes, out_guards) = out.read()?;
    let (residual_bytes, residual_guards) = residual.read()?;
    Ok(Run {
        out: out_bytes,
        out_guards,
        residual: residual_bytes,
        residual_guards,
    })
}

pub(super) fn run_case(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    case: Case,
    operands: &Operands<'_>,
) -> Result<Value> {
    let current = run_entry(ctx, functions[0], case, operands)?;
    let candidate = run_entry(ctx, functions[1], case, operands)?;
    let words = |run: &Run| -> Vec<u16> {
        run.out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| u16::from_le_bytes(*w))
            .collect()
    };
    let (old, new) = (words(&current), words(&candidate));
    let mismatches = old.iter().zip(&new).filter(|(x, y)| x != y).count();
    let unwritten = old
        .iter()
        .filter(|&&w| w == u16::from_le_bytes([POISON; 2]))
        .count();
    let finite = new.iter().all(|&w| w & 0x7f80 != 0x7f80);
    let guards = [&current, &candidate]
        .iter()
        .all(|run| run.out_guards && run.residual_guards);
    let source = &operands.residual[..case.m * N * 2];
    let residual_intact =
        case.in_place || (current.residual == source && candidate.residual == source);
    let passed = mismatches == 0 && unwritten == 0 && finite && guards && residual_intact;
    Ok(
        json!({"rows":case.m,"in_place":case.in_place,"grid":grid(case.m),
        "bit_mismatch_count":mismatches,"compared_words":new.len(),
        "default_unwritten_words":unwritten,"finite":finite,"guards":guards,
        "residual_intact":residual_intact,"all_passed":passed}),
    )
}

/// Every case of one candidate against the default, plus its resource gates.
fn check_candidate(
    ctx: &Context,
    module: &Module<'_>,
    current: &Function<'_, '_>,
    [name, header]: [&str; 2],
    operands: &Operands<'_>,
) -> Result<Value> {
    let candidate = module.function(name)?;
    candidate.set_max_dynamic_shared(SHARED)?;
    let resources = candidate.resources()?;
    let mut cases = Vec::with_capacity(CASE_COUNT);
    for case in case_inventory() {
        cases.push(run_case(ctx, [current, &candidate], case, operands)?);
    }
    let spill_free = resources.local_bytes == 0;
    let threads = u32::try_from(resources.max_threads_per_block).is_ok_and(|t| t >= THREADS);
    let bounded = header == directives();
    let passed = spill_free
        && threads
        && bounded
        && cases.len() == CASE_COUNT
        && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"entry":name,"all_passed":passed,"resources":resources,"spill_free":spill_free,
        "launch_bounds":{"applied":header,"expected":directives(),"matches":bounded},
        "completed_case_count":cases.len(),"cases":cases}),
    )
}

/// The prepared header of `entry`: the directives between its parameter list and body, compiler
/// comments removed. `None` when the PTX has no such entry.
pub(super) fn entry_header(prepared: &str, entry: &str) -> Option<String> {
    let rest = &prepared[prepared.find(&format!(".entry {entry}("))?..];
    let close = rest.find(')')? + 1;
    let open = close + rest[close..].find('{')?;
    let lines: Vec<&str> = rest[close..open]
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .collect();
    Some(lines.join("\n"))
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    // `Module::load` applies this same `prepare_ptx`; the headers are read here only to report them.
    let prepared = prepare_ptx(ptx)?;
    let header =
        |entry: &str| entry_header(&prepared, entry).ok_or_else(|| anyhow!("PTX lacks {entry}"));
    let current_header = header(CURRENT)?;
    let module = Module::load(&ctx, ptx)?;
    let current = module.function(CURRENT)?;
    current.set_max_dynamic_shared(SHARED)?;
    let resources = current.resources()?;
    let operands = Operands::new(&ctx)?;
    let mut candidates = Vec::with_capacity(CANDIDATES.len());
    for name in CANDIDATES {
        let applied = header(name)?;
        candidates.push(check_candidate(
            &ctx,
            &module,
            &current,
            [name, &applied],
            &operands,
        )?);
    }
    let passed = candidates.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"nvfp4-down-ninfer-check","arithmetic_class":"EXACT",
        "all_passed":passed,"expected_case_count":CASE_COUNT,
        "current":{"entry":CURRENT,"resources":resources,"launch_bounds":current_header},"candidates":candidates,
        "shape":{"n":N,"k":K,"factor":FACTOR},"gpu":ctx.info(),
        "reference":"BF16 bitwise vs nvfp4_a4_linear_add_prefill_t32ldm_r128 (runtime K, same grid/block/shared)"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_covers_every_row_count_and_in_place_subset() {
        let cases = case_inventory();
        assert_eq!(cases.len(), CASE_COUNT);
        for m in ROWS {
            assert!(cases.iter().any(|c| c.m == m && !c.in_place));
        }
        for m in IN_PLACE_ROWS {
            assert!(cases.iter().any(|c| c.m == m && c.in_place));
        }
    }

    #[test]
    fn grid_matches_the_host_t32_route() {
        assert_eq!(grid(106), [40, 4]);
        assert_eq!(grid(1), [40, 1]);
        assert_eq!(grid(2048), [40, 64]);
        assert_eq!(SHARED, 2 * (32 * 144 + 18_432));
    }

    #[test]
    fn prepared_candidates_get_ninfer_bounds_and_the_default_none() {
        let raw: String = [CURRENT, KERNEL, UA_KERNEL, FOLD_KERNEL]
            .map(|entry| format!(".entry {entry}(\n.param .u64 p\n)\n{{ ret; }}\n"))
            .concat();
        let prepared = prepare_ptx(&raw).unwrap();
        assert_eq!(entry_header(&prepared, CURRENT).unwrap(), "");
        for entry in CANDIDATES {
            assert_eq!(entry_header(&prepared, entry).unwrap(), directives());
            assert_eq!(entry_header(&raw, entry).unwrap(), "");
        }
        assert_eq!(directives(), ".maxntid 256, 1, 1\n.minnctapersm 1");
    }
}
