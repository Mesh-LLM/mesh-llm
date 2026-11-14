//! Callable inactive operator check. Parent registers this module and CLI routing.
//! Synthetic attention timings are not model throughput.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::kernels::canonical_bf16_attention::{
    ENTRIES, Plan, QUERY_ROW, RECORD, SHARED_BYTES, SHARED_ENTRIES, THREADS,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

#[path = "../../../reference/canonical_bf16_attention.rs"]
pub(super) mod reference;
mod shared;
pub(crate) use shared::run as run_shared;

/// Each CUDA argument points to storage of its declared scalar type and size.
enum Arg {
    Pointer(u64),
    U32(u32),
    F32(f32),
}

fn launch(
    function: &Function<'_, '_>,
    grid: [u32; 3],
    threads: u32,
    shared: u32,
    args: &mut [Arg],
) -> Result<()> {
    let mut pointers: Vec<*mut c_void> = args
        .iter_mut()
        .map(|arg| match arg {
            Arg::Pointer(value) => std::ptr::from_mut(value).cast(),
            Arg::U32(value) => std::ptr::from_mut(value).cast(),
            Arg::F32(value) => std::ptr::from_mut(value).cast(),
        })
        .collect();
    // SAFETY: Callers supply exact ABIs and validated extents, same-context buffers
    // remain live until synchronization, and argument storage lives through launch.
    unsafe { function.launch(grid, [threads, 1, 1], shared, &mut pointers) }
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn allocate<'ctx>(ctx: &'ctx Context, data: &[u8]) -> Result<Buffer<'ctx>> {
    let buffer = Buffer::new(ctx, data.len())?;
    buffer.upload(data)?;
    Ok(buffer)
}

fn download(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut data = vec![0; buffer.len()];
    buffer.download(&mut data)?;
    Ok(data)
}

#[derive(Clone, Copy)]
enum Mode {
    Canonical,
    Position,
    Ordinary,
    Verify,
    Shared,
    SharedPosition,
}

struct Operator<'ctx> {
    planes: [Buffer<'ctx>; 2],
    q: Buffer<'ctx>,
    partial: Buffer<'ctx>,
    output: Buffer<'ctx>,
    raw: Buffer<'ctx>,
    position: Buffer<'ctx>,
    plan: Plan,
}

impl<'ctx> Operator<'ctx> {
    fn new(ctx: &'ctx Context, plan: Plan, cache: &reference::Cache) -> Result<Self> {
        Ok(Self {
            planes: [
                allocate(ctx, &bytes(&cache.key))?,
                allocate(ctx, &bytes(&cache.value))?,
            ],
            q: allocate(ctx, &bytes(&reference::queries(plan.rows)))?,
            partial: allocate(ctx, &vec![0xa5; plan.partial_floats() * 4])?,
            output: allocate(ctx, &vec![0xa5; plan.rows * QUERY_ROW * 2])?,
            raw: allocate(ctx, &vec![0xa5; plan.rows * QUERY_ROW * 4])?,
            position: allocate(ctx, &u32::try_from(plan.past)?.to_le_bytes())?,
            plan,
        })
    }

    fn partial(&self, module: &Module<'ctx>, mode: Mode, token: usize) -> Result<()> {
        let plan = self.plan;
        let serial = matches!(mode, Mode::Ordinary);
        let rows = if serial { 1 } else { plan.rows };
        let offset = if serial { token } else { 0 };
        let (name, shared) = match mode {
            Mode::Canonical => (ENTRIES[0], SHARED_BYTES),
            Mode::Position => (ENTRIES[1], SHARED_BYTES),
            Mode::Shared => (SHARED_ENTRIES[0], SHARED_BYTES),
            Mode::SharedPosition => (SHARED_ENTRIES[1], SHARED_BYTES),
            Mode::Ordinary | Mode::Verify => ("attention_split_fine_bf16_v2", SHARED_BYTES),
        };
        let position = matches!(mode, Mode::Position | Mode::SharedPosition);
        let function = module.function(name)?;
        let mut args = vec![Arg::Pointer(
            self.q.pointer() + u64::try_from(offset * QUERY_ROW * 2)?,
        )];
        args.extend(self.planes.iter().map(|p| Arg::Pointer(p.pointer())));
        args.push(Arg::Pointer(
            self.partial.pointer() + u64::try_from(offset * 24 * plan.slots * RECORD * 4)?,
        ));
        if position {
            args.push(Arg::Pointer(self.position.pointer()));
        }
        args.extend([
            Arg::U32(u32::try_from(rows)?),
            Arg::U32(24),
            Arg::U32(4),
            Arg::U32(256),
        ]);
        if !position {
            args.push(Arg::U32(u32::try_from(plan.past + offset)?));
        }
        args.extend([
            Arg::U32(u32::try_from(plan.capacity)?),
            Arg::U32(u32::try_from(plan.slots)?),
            Arg::F32(0.0625),
        ]);
        // Extra Z CTAs on the shared entry must exit before touching memory.
        let grid = match mode {
            Mode::Canonical | Mode::Position => plan.grid()?,
            Mode::Shared | Mode::SharedPosition => [4, u32::try_from(plan.slots)?, 2],
            Mode::Ordinary | Mode::Verify => [4, u32::try_from(plan.slots)?, 1],
        };
        launch(&function, grid, THREADS, shared, &mut args)
    }

    fn reduce(&self, module: &Module<'ctx>, token: Option<usize>) -> Result<()> {
        let offset = token.unwrap_or(0);
        let rows = if token.is_some() { 1 } else { self.plan.rows };
        launch(
            &module.function("attention_split_reduce_bf16")?,
            [u32::try_from(rows * 24)?, 1, 1],
            256,
            0,
            &mut [
                Arg::Pointer(
                    self.partial.pointer()
                        + u64::try_from(offset * 24 * self.plan.slots * RECORD * 4)?,
                ),
                Arg::Pointer(self.output.pointer() + u64::try_from(offset * QUERY_ROW * 2)?),
                Arg::Pointer(self.raw.pointer() + u64::try_from(offset * QUERY_ROW * 4)?),
                Arg::U32(u32::try_from(rows)?),
                Arg::U32(u32::try_from(self.plan.slots)?),
            ],
        )
    }

    fn enqueue(&self, module: &Module<'ctx>, mode: Mode) -> Result<()> {
        match mode {
            Mode::Ordinary => {
                for token in 0..self.plan.rows {
                    self.partial(module, mode, token)?;
                    self.reduce(module, Some(token))?;
                }
            }
            Mode::Canonical
            | Mode::Position
            | Mode::Verify
            | Mode::Shared
            | Mode::SharedPosition => {
                self.partial(module, mode, 0)?;
                self.reduce(module, None)?;
            }
        }
        Ok(())
    }

    fn capture(
        &self,
        ctx: &Context,
        module: &Module<'ctx>,
        mode: Mode,
        poison: u8,
    ) -> Result<Snapshot> {
        self.partial.upload(&vec![poison; self.partial.len()])?;
        self.output.upload(&vec![poison; self.output.len()])?;
        self.raw.upload(&vec![poison; self.raw.len()])?;
        self.enqueue(module, mode)?;
        ctx.synchronize()?;
        Ok(Snapshot {
            partial: download(&self.partial)?,
            output: download(&self.output)?,
            raw: download(&self.raw)?,
        })
    }
}

struct Snapshot {
    partial: Vec<u8>,
    output: Vec<u8>,
    raw: Vec<u8>,
}

fn equality(plan: Plan, actual: &Snapshot, ordinary: &Snapshot) -> Result<Value> {
    let mut active_words = 0;
    let mut neutral_words = 0;
    for row in 0..plan.rows {
        for head in 0..24 {
            for split in 0..plan.slots {
                let base = ((row * 24 + head) * plan.slots + split) * RECORD * 4;
                for item in 0..RECORD {
                    let offset = base + item * 4;
                    let a = &actual.partial[offset..offset + 4];
                    let b = &ordinary.partial[offset..offset + 4];
                    ensure!(
                        a == b,
                        "partial bits differ row={row} head={head} split={split} item={item}"
                    );
                    if split < plan.active(row) {
                        active_words += 1;
                    } else {
                        let neutral = if item == 0 { f32::NEG_INFINITY } else { 0.0 };
                        ensure!(a == neutral.to_le_bytes(), "nonneutral unused slot");
                        neutral_words += 1;
                    }
                }
            }
        }
    }
    ensure!(actual.output == ordinary.output, "final BF16 bits differ");
    ensure!(actual.raw == ordinary.raw, "final raw FP32 bits differ");
    Ok(
        json!({"active_fp32_words_equal":active_words,"neutral_fp32_words_equal":neutral_words,
        "final_bf16_words_equal":plan.rows * QUERY_ROW}),
    )
}

fn timed(ctx: &Context, module: &Module<'_>, operator: &Operator<'_>, mode: Mode) -> Result<f32> {
    operator.enqueue(module, mode)?; // Warm up before recording.
    ctx.synchronize()?;
    let start = Event::new(ctx)?;
    let end = Event::new(ctx)?;
    start.record()?;
    for _ in 0..8 {
        operator.enqueue(module, mode)?;
    }
    end.record()?;
    end.synchronize()?;
    Ok(end.elapsed_since(&start)? * 1000.0 / 8.0)
}

fn poison_prefixes(
    ctx: &Context,
    module: &Module<'_>,
    plan: Plan,
    baseline: &Snapshot,
) -> Result<()> {
    for token in 0..plan.rows {
        let cache = reference::fixture(plan.capacity, plan.past + token, true);
        let changed = Operator::new(ctx, plan, &cache)?;
        for mode in [Mode::Canonical, Mode::Position] {
            let actual = changed.capture(ctx, module, mode, 0x3c)?;
            let partial_end = (token + 1) * 24 * plan.slots * RECORD * 4;
            let output_end = (token + 1) * QUERY_ROW * 2;
            ensure!(
                actual.partial[..partial_end] == baseline.partial[..partial_end],
                "future poison changed partial prefix through token {token}"
            );
            ensure!(
                actual.output[..output_end] == baseline.output[..output_end],
                "future poison changed BF16 prefix through token {token}"
            );
        }
    }
    Ok(())
}

fn timings(ctx: &Context, module: &Module<'_>, operator: &Operator<'_>) -> Result<Value> {
    let canonical = timed(ctx, module, operator, Mode::Canonical)?;
    let position = timed(ctx, module, operator, Mode::Position)?;
    let ordinary = timed(ctx, module, operator, Mode::Ordinary)?;
    let verify = if operator.plan.rows > 1 {
        Some(timed(ctx, module, operator, Mode::Verify)?)
    } else {
        None
    };
    Ok(
        json!({"scope":"synthetic partial plus unchanged reduce, CUDA events, 8 iterations",
        "canonical_us":canonical,"position_us":position,"ordinary_perquery_us":ordinary,
        "existing_bf16_v2_verify_us":verify,"canonical_launches":2,
        "ordinary_launches":2 * operator.plan.rows,
        "canonical_ctas":4 * operator.plan.slots * operator.plan.rows + 24 * operator.plan.rows,
        "hardware_counters":"not collected; parent profiler gate"}),
    )
}

fn case(ctx: &Context, module: &Module<'_>, plan: Plan, measure: bool) -> Result<Value> {
    let q = reference::queries(plan.rows);
    let mut first_row = None;
    let mut variants = Vec::new();
    for poison in [false, true] {
        let cache = reference::fixture(plan.capacity, plan.past, poison);
        let expected = reference::run(
            &q,
            &cache.key,
            &cache.value,
            plan.rows,
            plan.past,
            plan.capacity,
        )?;
        let operator = Operator::new(ctx, plan, &cache)?;
        let ordinary = operator.capture(ctx, module, Mode::Ordinary, 0x5a)?;
        let mut comparisons = Vec::new();
        for mode in [Mode::Canonical, Mode::Position] {
            let actual = operator.capture(ctx, module, mode, 0xa5)?;
            let comparison = equality(plan, &actual, &ordinary)?;
            let words: Vec<_> = actual
                .output
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            let raw: Vec<_> = actual
                .raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let oracle = reference::compare(&raw, &words, &expected)?;
            ensure!(
                oracle["all_passed"] == true,
                "independent BF16 attention bound failed: {oracle}"
            );
            if let Some(prefix) = &first_row {
                ensure!(
                    prefix == &actual.output[..QUERY_ROW * 2],
                    "future-cache poison changed query zero"
                );
            } else {
                first_row = Some(actual.output[..QUERY_ROW * 2].to_vec());
            }
            comparisons.push(
                json!({"position":matches!(mode, Mode::Position),"bits":comparison,
                "oracle":oracle,"all_passed":true}),
            );
        }
        // Independently move the poisoned suffix after every causal endpoint.
        // Keep the baseline prefix, including every active and unused partial slot.
        if !poison {
            poison_prefixes(ctx, module, plan, &ordinary)?;
        }
        let timings = if measure && !poison {
            timings(ctx, module, &operator)?
        } else {
            Value::Null
        };
        variants.push(json!({"future_poison":poison,"comparisons":comparisons,"timings":timings}));
    }
    Ok(
        json!({"rows":plan.rows,"past":plan.past,"capacity":plan.capacity,"slots":plan.slots,
        "workspace_bytes":plan.partial_floats() * 4,"variants":variants,"all_passed":true}),
    )
}

/// Run only via explicit parent-owned registration; never selected by model execution.
pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = Module::load(&ctx, ptx)?;
    let resources: Vec<_> = [
        ENTRIES[0],
        ENTRIES[1],
        "attention_split_fine_bf16_v2",
        "attention_split_reduce_bf16",
    ]
    .iter()
    .map(|name| Ok(json!({"entry":name,"resources":module.function(name)?.resources()?})))
    .collect::<Result<_>>()?;
    let mut cases = Vec::new();
    if crate::kernels::canonical_operator_scope::safety()? {
        for (rows, past, slots) in [(2, 14, 1), (5, 30, 7), (5, 63, 7)] {
            cases.push(case(
                &ctx,
                &module,
                Plan::new(rows, past, past + rows + 19, slots)?,
                false,
            )?);
        }
        return Ok(
            json!({"all_passed":true,"scope":"bounded sanitizer cases; not full operator coverage",
            "case_count":cases.len(),"cases":cases,"resources":resources,"dynamic_shared_bytes":SHARED_BYTES}),
        );
    }
    for (index, length) in [
        1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 2687, 2688, 2689,
        2719, 2720, 2721,
    ]
    .into_iter()
    .enumerate()
    {
        let rows = index % 5 + 1;
        let slots = [1, 7, 17, 84, 85][index % 5];
        cases.push(case(
            &ctx,
            &module,
            Plan::new(rows, length - 1, length + rows + 19, slots)?,
            false,
        )?);
    }
    for past in [2047, 8192, 32767] {
        for rows in 1..=5 {
            cases.push(case(
                &ctx,
                &module,
                Plan::new(rows, past, past + rows + 19, 85)?,
                true,
            )?);
        }
    }
    for past in [2686, 2687, 2688, 2718, 2719, 2720] {
        cases.push(case(
            &ctx,
            &module,
            Plan::new(5, past, past + 24, 85)?,
            false,
        )?);
    }
    Ok(
        json!({"status":"inactive candidate","class":"EXACT ordinary BF16 M1 v2 decode target, pending device qualification",
        "resources":resources,"dynamic_shared_bytes":SHARED_BYTES,"threads":THREADS,
        "oracle_bound":{"owner":"attention_v2_reference::compare, unchanged", "component_abs":5e-6,"component_value_relative":3e-5,"head_relative_l2_raw":1e-3},"cases":cases,"all_passed":true,
        "limits":"synthetic operator only; no model, graph replay, sanitizer or hardware-counter qualification"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn neutral(plan: Plan) -> Snapshot {
        let mut partial = vec![0; plan.partial_floats() * 4];
        for record in partial.as_chunks_mut::<{ RECORD * 4 }>().0 {
            record[..4].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        }
        Snapshot {
            partial,
            output: vec![0; plan.rows * QUERY_ROW * 2],
            raw: vec![0; plan.rows * QUERY_ROW * 4],
        }
    }

    #[test]
    fn comparison_rejects_when_any_partial_or_final_bit_changes() {
        // Given byte-identical snapshots, when one bit changes, then reject each location.
        let plan = Plan::new(1, 0, 16, 2).unwrap();
        let baseline = neutral(plan);
        assert!(equality(plan, &neutral(plan), &baseline).is_ok());
        for index in [0, RECORD * 4, plan.partial_floats() * 4 - 1] {
            let mut actual = neutral(plan);
            actual.partial[index] ^= 1;
            assert!(equality(plan, &actual, &baseline).is_err());
        }
        let mut actual = neutral(plan);
        actual.output[0] ^= 1;
        assert!(equality(plan, &actual, &baseline).is_err());
        let mut actual = neutral(plan);
        actual.raw[0] ^= 1;
        assert!(equality(plan, &actual, &baseline).is_err());
    }

    #[test]
    fn comparison_rejects_when_both_unused_slots_are_non_neutral() {
        // Given equal dirty unused records, when compared, then equality is insufficient.
        let plan = Plan::new(1, 0, 16, 2).unwrap();
        let mut actual = neutral(plan);
        actual.partial[RECORD * 4] ^= 1;
        assert!(equality(plan, &actual, &actual).is_err());
    }
}
