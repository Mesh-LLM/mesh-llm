//! Compare the prefill norm entries with the existing `norm_v2` kernels, bit for bit.
use super::driver::{Buffer, Context, Event, Function, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
const POISON: u8 = 0xa5;
const WIDTH: u32 = 5120;
const VOCABULARY: u32 = 64;
const EPSILON: f32 = 1.0e-6;
const WARMUPS: usize = 5;
const REPETITIONS: usize = 30;

fn upload<'a>(ctx: &'a Context, data: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, data.len())?;
    buffer.upload(data)?;
    Ok(buffer)
}

fn random_bf16(ctx: &Context, words: usize, seed: u32) -> Result<Buffer<'_>> {
    let mut state = seed;
    let mut data = Vec::with_capacity(words * 2);
    for _ in 0..words {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let value = (f32::from(u16::try_from(state & 2047)?) - 1024.0) / 512.0;
        data.extend(crate::entry_reference::round_bf16(value).to_le_bytes());
    }
    upload(ctx, &data)
}

/// Old and new copies of one BF16 output, each followed by a poisoned guard.
struct Output<'a> {
    old: Buffer<'a>,
    new: Buffer<'a>,
    bytes: usize,
}

impl<'a> Output<'a> {
    fn new(ctx: &'a Context, elements: usize) -> Result<Self> {
        let bytes = elements * 2;
        let data = vec![POISON; bytes + GUARD];
        Ok(Self {
            old: upload(ctx, &data)?,
            new: upload(ctx, &data)?,
            bytes,
        })
    }

    fn compare(&self) -> Result<Value> {
        let mut old = vec![0; self.bytes + GUARD];
        let mut new = old.clone();
        self.old.download(&mut old)?;
        self.new.download(&mut new)?;
        Ok(compare_bytes(&old, &new, self.bytes))
    }
}

/// Bitwise comparison of two output images whose last `GUARD` bytes must stay poisoned.
fn compare_bytes(old: &[u8], new: &[u8], bytes: usize) -> Value {
    let guards = old[bytes..]
        .iter()
        .chain(&new[bytes..])
        .all(|&b| b == POISON);
    let word = |b: &[u8]| {
        f64::from(f32::from_bits(
            u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
        ))
    };
    let mut maximum = 0.0_f64;
    let mut mismatches = 0_u64;
    let mut finite = true;
    for (a, b) in old[..bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(new[..bytes].as_chunks::<2>().0)
    {
        mismatches += u64::from(a != b);
        let (a, b) = (word(a), word(b));
        finite &= a.is_finite() && b.is_finite();
        maximum = maximum.max((a - b).abs());
    }
    json!({"max_abs_diff": maximum, "bit_mismatch_count": mismatches, "guards": guards,
        "finite": finite, "all_passed": guards && finite && mismatches == 0})
}

fn launch(function: &Function<'_, '_>, pointers: &[u64], rows: u32, threads: u32) -> Result<()> {
    let mut pointers = pointers.to_vec();
    let mut width = WIDTH;
    let mut epsilon = EPSILON;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .collect();
    args.push(std::ptr::from_mut(&mut width).cast());
    args.push(std::ptr::from_mut(&mut epsilon).cast());
    // SAFETY: Callers pass the exact eight-argument norm ABI and keep every buffer alive
    // through the synchronize that follows.
    unsafe { function.launch([rows, 1, 1], [threads, 1, 1], 0, &mut args) }
}

fn summarize(
    name: &str,
    rows: u32,
    outputs: Vec<(&str, Value)>,
    new: &Function<'_, '_>,
) -> Result<Value> {
    let passed = outputs.iter().all(|(_, o)| o["all_passed"] == true);
    let maximum = outputs
        .iter()
        .filter_map(|(_, o)| o["max_abs_diff"].as_f64())
        .fold(0.0_f64, f64::max);
    let mismatches: u64 = outputs
        .iter()
        .filter_map(|(_, o)| o["bit_mismatch_count"].as_u64())
        .sum();
    let outputs: serde_json::Map<String, Value> = outputs
        .into_iter()
        .map(|(label, value)| (label.to_owned(), value))
        .collect();
    Ok(
        json!({"case": name, "rows": rows, "outputs": outputs, "max_abs_diff": maximum,
        "bit_mismatch_count": mismatches, "all_passed": passed,
        "resources": new.resources()?}),
    )
}

fn residual_case(ctx: &Context, module: &Module<'_>, rows: u32) -> Result<Value> {
    let n = usize::try_from(rows * WIDTH)?;
    let (residual, branch) = (random_bf16(ctx, n, 71)?, random_bf16(ctx, n, 73)?);
    let weight = random_bf16(ctx, usize::try_from(WIDTH)?, 79)?;
    let (sum, normalized) = (Output::new(ctx, n)?, Output::new(ctx, n)?);
    let (old, new) = (
        module.function("residual_norm_bf16_v2")?,
        module.function("residual_norm_bf16_prefill")?,
    );
    let raw = Buffer::new(ctx, 16)?;
    let inputs = [residual.pointer(), branch.pointer(), weight.pointer()];
    for (function, threads, pick) in [(&old, 512, false), (&new, 256, true)] {
        let out = |o: &Output<'_>| {
            if pick {
                o.new.pointer()
            } else {
                o.old.pointer()
            }
        };
        let pointers = [
            inputs[0],
            inputs[1],
            inputs[2],
            out(&sum),
            out(&normalized),
            raw.pointer(),
        ];
        launch(function, &pointers, rows, threads)?;
    }
    ctx.synchronize()?;
    let outputs = vec![
        ("sum", sum.compare()?),
        ("normalized", normalized.compare()?),
    ];
    let mut report = summarize("residual_norm", rows, outputs, &new)?;
    let pointers = [
        inputs[0],
        inputs[1],
        inputs[2],
        sum.new.pointer(),
        normalized.new.pointer(),
        raw.pointer(),
    ];
    report["median_event_us"] = json!(residual_timing(ctx, &new, &pointers, rows)?);
    Ok(report)
}

fn residual_timing(
    ctx: &Context,
    function: &Function<'_, '_>,
    pointers: &[u64],
    rows: u32,
) -> Result<f64> {
    for _ in 0..WARMUPS {
        launch(function, pointers, rows, 256)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = [0.0; REPETITIONS];
    for sample in &mut samples {
        start.record()?;
        launch(function, pointers, rows, 256)?;
        end.record()?;
        end.synchronize()?;
        *sample = f64::from(end.elapsed_since(&start)?) * 1000.0;
    }
    samples.sort_by(f64::total_cmp);
    Ok((samples[(REPETITIONS - 1) / 2] + samples[REPETITIONS / 2]) * 0.5)
}

/// Embedding gather case. `Residual::Null` passes a null residual to the candidate only
/// and compares just `normalized`; `Residual::Alias` runs both with `table == residual`
/// and identity token ids.
#[derive(Clone, Copy)]
enum Residual {
    Separate,
    Null,
    Alias,
}

fn tokens(ctx: &Context, rows: u32, residual: Residual) -> Result<Buffer<'_>> {
    let mut state = 83_u32;
    let mut data = Vec::new();
    for row in 0..rows {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let id = match residual {
            Residual::Alias => row,
            Residual::Separate | Residual::Null => state % VOCABULARY,
        };
        data.extend(id.to_le_bytes());
    }
    upload(ctx, &data)
}

fn embedding_case(ctx: &Context, module: &Module<'_>, rows: u32, mode: Residual) -> Result<Value> {
    let n = usize::try_from(rows * WIDTH)?;
    let table_rows = match mode {
        Residual::Alias => rows,
        Residual::Separate | Residual::Null => VOCABULARY,
    };
    let table_words = usize::try_from(table_rows * WIDTH)?;
    let (old_table, new_table) = (
        random_bf16(ctx, table_words, 89)?,
        random_bf16(ctx, table_words, 89)?,
    );
    let ids = tokens(ctx, rows, mode)?;
    let weight = random_bf16(ctx, usize::try_from(WIDTH)?, 97)?;
    let (copy, normalized) = (Output::new(ctx, n)?, Output::new(ctx, n)?);
    let (old, new) = (
        module.function("embedding_norm_bf16_v2")?,
        module.function("embedding_norm_bf16_prefill")?,
    );
    let raw = Buffer::new(ctx, 16)?;
    let old_copy = match mode {
        Residual::Alias => old_table.pointer(),
        Residual::Separate | Residual::Null => copy.old.pointer(),
    };
    let new_copy = match mode {
        Residual::Alias => new_table.pointer(),
        Residual::Separate => copy.new.pointer(),
        Residual::Null => 0,
    };
    let [shared_ids, shared_weight] = [ids.pointer(), weight.pointer()];
    let old_args = [
        old_table.pointer(),
        shared_ids,
        shared_weight,
        old_copy,
        normalized.old.pointer(),
        raw.pointer(),
    ];
    let new_args = [
        new_table.pointer(),
        shared_ids,
        shared_weight,
        new_copy,
        normalized.new.pointer(),
        raw.pointer(),
    ];
    launch(&old, &old_args, rows, 512)?;
    launch(&new, &new_args, rows, 256)?;
    ctx.synchronize()?;
    let mut outputs = vec![("normalized", normalized.compare()?)];
    match mode {
        Residual::Separate => outputs.push(("residual", copy.compare()?)),
        Residual::Alias => outputs.push(("residual", alias_compare(&old_table, &new_table, n)?)),
        Residual::Null => {}
    }
    let name = match mode {
        Residual::Separate => "embedding_norm",
        Residual::Null => "embedding_norm_null_residual",
        Residual::Alias => "embedding_norm_identity_alias",
    };
    summarize(name, rows, outputs, &new)
}

fn alias_compare(old: &Buffer<'_>, new: &Buffer<'_>, elements: usize) -> Result<Value> {
    let bytes = elements * 2;
    let (mut a, mut b) = (vec![0; bytes], vec![0; bytes]);
    old.download(&mut a)?;
    new.download(&mut b)?;
    a.extend([POISON; GUARD]);
    b.extend([POISON; GUARD]);
    Ok(compare_bytes(&a, &b, bytes))
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut checks = Vec::new();
    for rows in [1, 7, 2048] {
        checks.push(residual_case(&ctx, &module, rows)?);
        for mode in [Residual::Separate, Residual::Null, Residual::Alias] {
            checks.push(embedding_case(&ctx, &module, rows, mode)?);
        }
    }
    let passed = checks.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"all_passed": passed, "checks": checks, "width": WIDTH,
        "reference": "existing residual_norm_bf16_v2 / embedding_norm_bf16_v2 at 512 threads; bitwise",
        "gpu": ctx.info()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_reports_a_flipped_bit_and_a_clobbered_guard() {
        let mut old = vec![0x3f; 8 + GUARD];
        old[8..].fill(POISON);
        let new = old.clone();
        assert_eq!(compare_bytes(&old, &new, 8)["all_passed"], true);
        let mut flipped = new.clone();
        flipped[2] ^= 1;
        let report = compare_bytes(&old, &flipped, 8);
        assert_eq!(report["bit_mismatch_count"], 1);
        assert_eq!(report["all_passed"], false);
        let mut clobbered = new;
        clobbered[8] = 0;
        assert_eq!(compare_bytes(&old, &clobbered, 8)["guards"], false);
    }

    #[test]
    fn compare_rejects_non_finite_outputs() {
        let mut old = vec![POISON; 2 + GUARD];
        old[..2].copy_from_slice(&0x7f80_u16.to_le_bytes());
        let report = compare_bytes(&old, &old, 2);
        assert_eq!(report["finite"], false);
        assert_eq!(report["all_passed"], false);
    }
}
