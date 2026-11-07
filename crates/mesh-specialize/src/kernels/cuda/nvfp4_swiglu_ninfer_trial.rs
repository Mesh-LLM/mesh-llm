//! Static-K NVFP4 gate/up SwiGLU candidate (`MESH_SPECIALIZE_NVFP4_SWIGLU_NINFER=on`) against the
//! default `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16` on the same operands: bitwise BF16 equality of
//! every output word at the real MLP gate/up shape (17,408 channels per matrix, K = 5,120). The two
//! outputs start from different poison bytes, so word-for-word equality also proves both entries
//! wrote every word; guard bands around each output must keep their poison. A foreign-K launch of
//! the candidate must leave its output untouched. The default is the qualified reference; this check
//! only certifies that the candidate reproduces it bit for bit.
use super::driver::{Buffer, Context, Function, Module};
use crate::kernels::ptx_diagnostics::prepare_ptx;
use crate::kernels::ptx_launch_bounds::nvfp4_swiglu_w16::{
    KERNEL as CURRENT, MAX_REGISTERS, NINFER_KERNEL as CANDIDATE, THREADS,
};
use crate::nvfp4_linear_reference::swizzle_weight_scales;
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

/// `SHARED_T128_R128`: two r128 stages of 128 tokens.
const SHARED: u32 = 73_728;
const TOKENS: usize = 128;
const CHANNELS_PER_CTA: usize = 64;
const N: usize = 17_408;
const K: usize = 5120;
/// A K the host never routes here; the candidate must return without writing.
const FOREIGN_K: usize = 4864;
const FACTOR: f32 = 0.012_345_678;
const ROWS: [usize; 9] = [1, 64, 65, 106, 128, 129, 192, 512, 2048];
const GUARD: usize = 256;
/// Output poison of the default and the candidate runs.
const POISON: [u8; 2] = [0xa5, 0x5a];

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
}

/// A device buffer with `GUARD` bytes of `poison` on both sides of a poisoned payload.
struct Guarded<'a> {
    buffer: Buffer<'a>,
    bytes: usize,
    poison: u8,
}

impl<'a> Guarded<'a> {
    fn new(ctx: &'a Context, bytes: usize, poison: u8) -> Result<Self> {
        let buffer = Buffer::new(ctx, bytes + 2 * GUARD)?;
        buffer.upload(&vec![poison; bytes + 2 * GUARD])?;
        Ok(Self {
            buffer,
            bytes,
            poison,
        })
    }

    fn pointer(&self) -> u64 {
        self.buffer.pointer() + GUARD as u64
    }

    /// Payload and whether both guard bands still hold the poison byte.
    fn read(&self) -> Result<(Vec<u8>, bool)> {
        let mut bytes = vec![0; self.bytes + 2 * GUARD];
        self.buffer.download(&mut bytes)?;
        let guards = bytes[..GUARD]
            .iter()
            .chain(&bytes[GUARD + self.bytes..])
            .all(|&b| b == self.poison);
        Ok((bytes[GUARD..GUARD + self.bytes].to_vec(), guards))
    }
}

fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

/// Gate and up codes and swizzled scales, and the largest activation set (row-major scales).
struct Operands<'a> {
    w: [Buffer<'a>; 2],
    sw: [Buffer<'a>; 2],
    a: Buffer<'a>,
    sa: Buffer<'a>,
}

impl<'a> Operands<'a> {
    fn new(ctx: &'a Context) -> Result<Self> {
        let mut stream = Stream(0x5eed_6a7e_5120);
        let rows = ROWS[ROWS.len() - 1];
        let mut matrix = || -> Result<(Buffer<'a>, Buffer<'a>)> {
            let codes = upload(ctx, &stream.bytes(N * K / 2))?;
            let scales = swizzle_weight_scales(N, K, &stream.scales(N * K / 16))?;
            Ok((codes, upload(ctx, &scales)?))
        };
        let (gate, gate_scales) = matrix()?;
        let (up, up_scales) = matrix()?;
        Ok(Self {
            w: [gate, up],
            sw: [gate_scales, up_scales],
            a: upload(ctx, &stream.bytes(rows * K / 2))?,
            sa: upload(ctx, &stream.scales(rows * K / 16))?,
        })
    }
}

const fn grid(m: usize) -> [usize; 2] {
    [N / CHANNELS_PER_CTA, m.div_ceil(TOKENS)]
}

/// One launch of `function` over `m` rows with input width `k` into a fresh guarded output.
fn run_entry(
    ctx: &Context,
    function: &Function<'_, '_>,
    [m, k]: [usize; 2],
    poison: u8,
    operands: &Operands<'_>,
) -> Result<(Vec<u8>, bool)> {
    let out = Guarded::new(ctx, m * N * 2, poison)?;
    let mut slots: [u64; 11] = [
        operands.a.pointer(),
        operands.sa.pointer(),
        operands.w[0].pointer(),
        operands.sw[0].pointer(),
        operands.w[1].pointer(),
        operands.sw[1].pointer(),
        out.pointer(),
        u64::try_from(m)?,
        u64::try_from(N)?,
        u64::try_from(k)?,
        u64::from(FACTOR.to_bits()),
    ];
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let [x, y] = grid(m);
    // SAFETY: Slots pack the entry ABI (seven 8-byte pointers, then m, n, k as u32 and the f32
    // factor, each in the low bytes of a little-endian u64). Operands cover K = 5120 for the
    // largest case's rows; a foreign K makes the candidate return before any access. Operands and
    // the guarded output outlive the synchronize below.
    unsafe {
        function.launch(
            [u32::try_from(x)?, u32::try_from(y)?, 1],
            [THREADS, 1, 1],
            SHARED,
            &mut args,
        )?;
    }
    ctx.synchronize()?;
    out.read()
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|w| u16::from_le_bytes(*w))
        .collect()
}

fn run_case(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    m: usize,
    operands: &Operands<'_>,
) -> Result<Value> {
    let (current, current_guards) = run_entry(ctx, functions[0], [m, K], POISON[0], operands)?;
    let (candidate, candidate_guards) = run_entry(ctx, functions[1], [m, K], POISON[1], operands)?;
    let (old, new) = (words(&current), words(&candidate));
    let mismatches = old.iter().zip(&new).filter(|(x, y)| x != y).count();
    let finite = new.iter().all(|&w| w & 0x7f80 != 0x7f80);
    let guards = current_guards && candidate_guards;
    let passed = mismatches == 0 && old.len() == m * N && finite && guards;
    Ok(
        json!({"rows":m,"grid":grid(m),"bit_mismatch_count":mismatches,
        "compared_words":new.len(),"finite":finite,"guards":guards,"all_passed":passed}),
    )
}

/// The candidate launched with `FOREIGN_K` must leave its whole guarded output poisoned.
fn foreign_k_untouched(
    ctx: &Context,
    candidate: &Function<'_, '_>,
    operands: &Operands<'_>,
) -> Result<bool> {
    let (out, guards) = run_entry(ctx, candidate, [ROWS[3], FOREIGN_K], POISON[1], operands)?;
    Ok(guards && out.iter().all(|&b| b == POISON[1]))
}

/// The prepared header of `entry`: the directives between its parameter list and body, compiler
/// comments removed. `None` when the PTX has no such entry.
fn entry_header(prepared: &str, entry: &str) -> Option<String> {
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

fn expected_header() -> String {
    format!(".maxntid {THREADS}, 1, 1\n.maxnreg {MAX_REGISTERS}")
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
    let headers = [header(CURRENT)?, header(CANDIDATE)?];
    let bounded = headers.iter().all(|header| *header == expected_header());
    let module = Module::load(&ctx, ptx)?;
    let current = module.function(CURRENT)?;
    let candidate = module.function(CANDIDATE)?;
    current.set_max_dynamic_shared(SHARED)?;
    candidate.set_max_dynamic_shared(SHARED)?;
    let resources = [current.resources()?, candidate.resources()?];
    let operands = Operands::new(&ctx)?;
    let mut cases = Vec::with_capacity(ROWS.len());
    for m in ROWS {
        cases.push(run_case(&ctx, [&current, &candidate], m, &operands)?);
    }
    let foreign = foreign_k_untouched(&ctx, &candidate, &operands)?;
    let spill_free = resources.iter().all(|r| r.local_bytes == 0);
    let registers = resources
        .iter()
        .all(|r| u32::try_from(r.registers).is_ok_and(|v| v <= MAX_REGISTERS));
    let threads = resources
        .iter()
        .all(|r| u32::try_from(r.max_threads_per_block).is_ok_and(|t| t >= THREADS));
    let passed = bounded
        && spill_free
        && registers
        && threads
        && foreign
        && cases.len() == ROWS.len()
        && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"nvfp4-swiglu-ninfer-check","arithmetic_class":"EXACT",
        "all_passed":passed,"expected_case_count":ROWS.len(),"completed_case_count":cases.len(),
        "launch_bounds":{"current":headers[0],"candidate":headers[1],"expected":expected_header(),
            "applied":bounded},
        "resources":{"current":resources[0],"candidate":resources[1]},"spill_free":spill_free,
        "registers_within_cap":registers,"max_registers":MAX_REGISTERS,
        "foreign_k_untouched":foreign,"shape":{"n":N,"k":K,"foreign_k":FOREIGN_K,"factor":FACTOR},
        "cases":cases,"gpu":ctx.info(),
        "reference":"BF16 bitwise vs nvfp4_a4_swiglu_prefill_t128ldm_r128_w16 (runtime K, same grid/block/shared)"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_matches_the_host_w16_route() {
        assert_eq!(grid(106), [272, 1]);
        assert_eq!(grid(129), [272, 2]);
        assert_eq!(grid(2048), [272, 16]);
        assert_eq!(SHARED, 2 * (128 * 144 + 18_432));
        assert_ne!(POISON[0], POISON[1]);
        const { assert!(FOREIGN_K.is_multiple_of(256) && FOREIGN_K != K) };
    }

    #[test]
    fn both_entries_get_the_w16_bounds() {
        let raw = format!(
            ".entry {CURRENT}(\n.param .u64 p\n)\n{{ ret; }}\n.entry {CANDIDATE}(\n.param .u64 p\n)\n{{ ret; }}\n"
        );
        let prepared = prepare_ptx(&raw).unwrap();
        for entry in [CURRENT, CANDIDATE] {
            assert_eq!(entry_header(&prepared, entry).unwrap(), expected_header());
            assert_eq!(entry_header(&raw, entry).unwrap(), "");
        }
    }
}
