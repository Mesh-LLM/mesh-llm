use self::fixtures::CANDIDATE;
use super::driver::{Context, Module};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[path = "candidate_fp8_add_trial/completion.rs"]
mod completion;
#[path = "candidate_fp8_add_trial/fixtures.rs"]
mod fixtures;
#[path = "candidate_fp8_add_trial/guarded_outputs.rs"]
mod guarded_outputs;
#[path = "candidate_fp8_add_trial/launch.rs"]
mod launch;

const K: usize = 17_408;
const POISONS: [u16; 2] = [0x7fc1, 0xffc2];

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let fixtures = fixtures::cases().context("resolve K17408 FP8 add fixtures")?;
    let ctx = Context::new(device).context("create CUDA context")?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "K17408 FP8 add trial requires SM120"
    );
    let module = Module::load(&ctx, ptx).context("load supplied PTX unchanged")?;
    let mut entries = BTreeMap::new();
    for name in fixtures
        .iter()
        .map(|fixture| fixture.control_entry)
        .chain([CANDIDATE])
    {
        if !entries.contains_key(name) {
            entries.insert(name, module.function(name)?.resources()?);
        }
    }
    let mut cases = Vec::new();
    for fixture in &fixtures {
        let n = fixture.rows();
        ensure!(n > 0, "fixture {} has no output channels", fixture.name);
        for (entry, candidate) in [(fixture.control_entry, false), (CANDIDATE, true)] {
            for in_place in [false, true] {
                for poison in POISONS {
                    let report = launch::check(&ctx, &module, fixture, entry, in_place, poison)
                        .with_context(|| format!("fixture {} entry {entry} in_place={in_place} poison=0x{poison:04x}", fixture.name))?;
                    let all_passed =
                        report.get("all_passed").and_then(Value::as_bool) == Some(true);
                    cases.push(
                        json!({"fixture":fixture.name,"entry":entry,"candidate":candidate,
                        "in_place":in_place,"poison":format!("0x{poison:04x}"),"n":n,"k":K,
                        "report":report,"all_passed":all_passed}),
                    );
                }
            }
        }
    }
    let all_passed = cases
        .iter()
        .all(|case| case.get("all_passed").and_then(Value::as_bool) == Some(true));
    Ok(
        json!({"kind":"candidate-fp8-add-k17408-operator-trial","version":1,"device":info,
        "cases":cases,"all_passed":all_passed,"candidate":CANDIDATE,"resources":entries,
        "limits":"Synthetic signed/tail/residual arithmetic and ownership trial only. Full model quality, unfiltered sanitizer, model throughput, paired speed, transient peak, and promotion NOTRUN."}),
    )
}
