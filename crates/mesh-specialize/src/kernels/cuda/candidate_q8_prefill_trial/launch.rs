use super::{completion::Completion, fixture::Fixture, report};
use super::super::driver::{Buffer, Context, Function, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

pub(super) struct Case<'a> {
    pub(super) fixture: &'a Fixture,
    pub(super) table: &'a [Vec<u16>],
    pub(super) tokens: usize,
    pub(super) crosscheck: usize,
}

pub(super) fn run(context: &Context, module: &Module<'_>, case: Case<'_>) -> Result<Value> {
    let fixture = case.fixture;
    let input = fixture.input(case.tokens)?;
    fixture.admit(&input)?;
    let scale_bytes = report::bytes(&fixture.scales);
    let input_bytes = report::bytes(&input);
    let sources = [fixture.codes.as_slice(), scale_bytes.as_slice(), input_bytes.as_slice()];
    let mut inputs = Vec::new();
    for source in sources { inputs.push(Buffer::new(context, source.len())?); }
    let count = case.tokens * fixture.shape.rows();
    let extent = (count + 2 * report::GUARD_WORDS) * 2;
    let mut outputs = Vec::new();
    for _ in fixture.shape.first() { outputs.push(Buffer::new(context, extent)?); }
    ensure!(inputs.iter().chain(&outputs).all(|buffer| buffer.pointer().is_multiple_of(16)), "unaligned plane");
    let function = module.function(fixture.shape.entry())?;
    let grid = [fixture.shape.grid_x(), u32::try_from(case.tokens.div_ceil(128))?, 1];
    let mut runs = Vec::new();
    let mut completion = Completion::new(context);
    for (buffer, source) in inputs.iter().zip(sources) { buffer.upload(source)?; }
    for poison in [0x7fc1_u16, 0xffc2] {
        let mut words = vec![report::GUARD; count + 2 * report::GUARD_WORDS];
        words[report::GUARD_WORDS..report::GUARD_WORDS + count].fill(poison);
        let initial = report::bytes(&words);
        for output in &outputs { output.upload(&initial)?; }
        for repeat in 0..2 {
            submit(&function, grid, (&inputs, &outputs, case.tokens))?;
            context.synchronize()?;
            let mut planes = Vec::new();
            for (output, table) in outputs.iter().zip(case.table) {
                let mut actual = vec![0; extent];
                output.download(&mut actual)?;
                planes.push(report::output(&actual, table, fixture.shape.rows()));
            }
            let mut unchanged = Vec::new();
            for (buffer, source) in inputs.iter().zip(sources) {
                let mut actual = vec![0; source.len()];
                buffer.download(&mut actual)?;
                unchanged.push(report::unchanged(&actual, source));
            }
            runs.push(json!({ "poison_bits": poison, "same_buffer_repeat": repeat,
                "all_passed": planes.iter().chain(&unchanged).all(|item| item["all_passed"] == true),
                "planes": planes, "inputs": unchanged }));
        }
    }
    completion.finish();
    Ok(json!({ "fixture": fixture.kind.name(), "tokens": case.tokens,
        "grid": grid, "block": [256, 1, 1], "dynamic_shared_bytes": 0,
        "full_parent_code_bytes": fixture.codes.len(), "full_parent_scale_words": fixture.scales.len(),
        "input_words": input.len(), "output_plane_live_words": count,
        "output_planes": outputs.len(), "output_prefix_bytes": report::GUARD_WORDS * 2,
        "independent_reference_words_checked": case.crosscheck,
        "all_passed": runs.iter().all(|run| run["all_passed"] == true), "runs": runs }))
}

fn submit(function: &Function<'_, '_>, grid: [u32; 3], planes: (&[Buffer<'_>], &[Buffer<'_>], usize)) -> Result<()> {
    let (inputs, outputs, tokens) = planes;
    let mut pointers: Vec<_> = inputs.iter().map(Buffer::pointer).collect();
    for output in outputs {
        pointers.push(output.pointer().checked_add(u64::try_from(report::GUARD_WORDS * 2)?)
            .ok_or_else(|| anyhow::anyhow!("output prefix pointer overflow"))?);
    }
    let mut tokens = u32::try_from(tokens)?;
    let mut arguments: Vec<_> = pointers.iter_mut().map(|pointer| std::ptr::from_mut(pointer).cast::<c_void>()).collect();
    arguments.push(std::ptr::from_mut(&mut tokens).cast::<c_void>());
    // SAFETY: Exact full-parent bases and separate guarded output allocations match
    // the frozen five/six-argument ABI. The caller's armed drain retains all owners.
    unsafe { function.launch(grid, [256, 1, 1], 0, &mut arguments) }
}
