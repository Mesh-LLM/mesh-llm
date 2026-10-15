use super::{Candidate, SLOTS, buffers::{self, Buffers}, fixture::{Fixture, Spec}, launch::Launch, partial};
use super::super::driver::{Context, Module, graph::Stream};
use anyhow::Result;
use serde_json::{Value, json};
use std::panic::{AssertUnwindSafe, catch_unwind};

pub(super) struct Completion<'a>(pub(super) &'a Context);

impl Completion<'_> {
    fn drain(&self) {
        match catch_unwind(AssertUnwindSafe(|| self.0.synchronize())) {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => std::process::abort(),
        }
    }
}

impl Drop for Completion<'_> {
    fn drop(&mut self) {
        self.drain();
    }
}

pub(super) fn run(context: &Context, module: &Module<'_>, spec: Spec) -> Result<Value> {
    let positions = spec.candidate.positions(spec.rows);
    let first = Fixture::new(spec, positions[0])?;
    let buffers = Buffers::new(context, &first)?;
    let stream = Stream::new(context)?;
    let [eager_name, position_name, reduce_name] = spec.candidate.entries();
    let eager = module.function(eager_name)?;
    let position = module.function(position_name)?;
    let reduce = module.function(reduce_name)?;
    let launch = Launch { eager: &eager, position: &position, reduce: &reduce,
        buffers: &buffers, stream: &stream };
    let completion = Completion(context);
    let mut eager_checks = Vec::new();
    for &past in &positions {
        let fixture = Fixture::new(spec, past)?;
        let ingress_completion = Completion(context);
        for poison in [0xff, 0x7f] {
            buffers.ingress(&fixture, poison)?;
            launch.pair(&fixture, false)?;
            ingress_completion.drain();
            let fixed = check(&buffers, &fixture)?;
            buffers.ingress(&fixture, poison)?;
            launch.pair(&fixture, true)?;
            ingress_completion.drain();
            let device_position = check(&buffers, &fixture)?;
            eager_checks.push(json!({"past":past,"poison":poison,"eager":fixed,
                "device_position":device_position,
                "all_passed":fixed["all_passed"]==true && device_position["all_passed"]==true}));
        }
    }
    buffers.ingress(&first, 0xff)?;
    completion.drain();
    let capture = stream.begin_capture()?;
    launch.pair(&first, true)?;
    // SAFETY: Capture copies only kernel arguments. Module, stream and all
    // referenced allocations remain owned here until every replay has drained.
    let graph = unsafe { capture.finish()? };
    // SAFETY: The graph's module and stable allocations remain live in this scope.
    let executable = unsafe { graph.instantiate()? };
    let graph_completion = Completion(context);
    let mut replay_checks = Vec::new();
    let mut replay_positions = vec![super::CAPACITY - spec.rows, 1,
        super::CAPACITY - spec.rows - 1];
    replay_positions.extend(positions.iter().copied());
    replay_positions.extend([1, super::CAPACITY - spec.rows]);
    for past in replay_positions {
        let fixture = Fixture::new(spec, past)?;
        let ingress_completion = Completion(context);
        for poison in [0xff, 0x7f] {
            buffers.ingress(&fixture, poison)?;
            // SAFETY: Same graph, grid and addresses; ingress is outside capture,
            // and this iteration drains before fixture or any CUDA owner can drop.
            unsafe { executable.launch(&stream)?; }
            ingress_completion.drain();
            replay_checks.push(json!({"past":past,"poison":poison,
                "check":check(&buffers, &fixture)?}));
        }
    }
    graph_completion.drain();
    Ok(json!({"rows":spec.rows,"uniform_scores":spec.uniform,
        "tested_past":positions,"reduce_grid":[spec.rows*24,1,1],
        "workspace_bytes":spec.rows*24*SLOTS*258*4,
        "input_bytes":first.input_bytes().iter().map(Vec::len).collect::<Vec<_>>(),
        "output_elements":spec.rows*24*256,"partial_elements":spec.rows*24*SLOTS*258,
        "eager_and_device_position":eager_checks,"same_address_graph_replay":replay_checks,
        "graph_instances":1,"ingress_outside_capture":true,
        "all_passed":eager_checks.iter().all(|check|check["all_passed"]==true)
            && replay_checks.iter().all(|check|check["check"]["all_passed"]==true)}))
}

fn check(buffers: &Buffers<'_>, fixture: &Fixture) -> Result<Value> {
    let expected = fixture.expected()?;
    let raw = buffers::floats(&buffers::read(&buffers.raw)?);
    let bits = buffers::read(&buffers.output)?.as_chunks::<2>().0.iter()
        .map(|word| u16::from_le_bytes(*word)).collect::<Vec<_>>();
    let workspace = buffers::floats(&buffers::read(&buffers.partial)?);
    partial::validate(&workspace, fixture)?;
    let mut result = match fixture.spec.candidate {
        Candidate::M1 => crate::attention_v2_reference::compare(&raw, &bits, &expected)?,
        Candidate::Fp8 => crate::attention_split_fp8_v2_reference::compare(&raw, &bits, &expected)?,
    };
    let unchanged = buffers.unchanged(fixture)?;
    result["inputs_unchanged"] = json!(unchanged);
    result["all_partial_elements_checked"] = json!(workspace.len());
    result["active_and_neutral_partial_passed"] = json!(true);
    result["all_trailing_guards_passed"] = json!(true);
    result["all_passed"] = json!(unchanged && result["all_passed"] == true);
    Ok(result)
}
