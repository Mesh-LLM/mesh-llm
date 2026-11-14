//! Three-way zero-tolerance shared-cache attention check. Authority: ordinary M1 v2
//! (`attention_split_fine_bf16_v2`, rows=1) launched once per token at `past + z`
//! plus the unchanged reduce. The canonical per-token lift and the shared-cache
//! entry (by value and device position) must equal it on every partial record
//! word (max, sum, acc[256], active and neutral) and every final BF16/FP32 word.
//! Synthetic timing is kernel-only and not model throughput.
use super::super::driver::Context;
use super::{Mode, Module, Operator, Plan, Snapshot, equality, reference, timed};
use anyhow::Result;
use serde_json::{Value, json};

/// Plans whose rows straddle tile (32-key) and slot-cap boundaries, so `tiles_z`
/// and `active_z` differ across the rows of one launch.
fn plans(safety: bool) -> Result<Vec<Plan>> {
    let mut plans = Vec::new();
    if safety {
        for (rows, past, slots) in [(2, 30, 1), (5, 28, 7), (5, 63, 7)] {
            plans.push(Plan::new(rows, past, past + rows + 19, slots)?);
        }
        return Ok(plans);
    }
    for past in [0, 1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 2687, 2688, 8191] {
        for slots in [1, 7, 85] {
            for rows in [2, 5] {
                plans.push(Plan::new(rows, past, past + rows + 19, slots)?);
            }
        }
    }
    for rows in 1..=5 {
        plans.push(Plan::new(rows, 2683, 2720, 85)?);
    }
    // The model capacity at a long context.
    plans.push(Plan::new(5, 32763, 40960, 85)?);
    Ok(plans)
}

fn compare(plan: Plan, actual: &Snapshot, ordinary: &Snapshot) -> Value {
    match equality(plan, actual, ordinary) {
        Ok(words) => json!({"passed":true,"words":words}),
        Err(error) => json!({"passed":false,"error":error.to_string()}),
    }
}

fn case(ctx: &Context, module: &Module<'_>, plan: Plan) -> Result<Value> {
    let mut variants = Vec::new();
    for future_poison in [false, true] {
        let cache = reference::fixture(plan.capacity, plan.past, future_poison);
        let operator = Operator::new(ctx, plan, &cache)?;
        let m1 = operator.capture(ctx, module, Mode::Ordinary, 0x5a)?;
        let lift = operator.capture(ctx, module, Mode::Canonical, 0xa5)?;
        let shared = operator.capture(ctx, module, Mode::Shared, 0x3c)?;
        let position = operator.capture(ctx, module, Mode::SharedPosition, 0xc3)?;
        let checks = [
            ("token_row_vs_m1", compare(plan, &lift, &m1)),
            ("candidate_vs_m1", compare(plan, &shared, &m1)),
            ("candidate_vs_token_row", compare(plan, &shared, &lift)),
            ("candidate_position_vs_m1", compare(plan, &position, &m1)),
        ];
        let passed = checks.iter().all(|(_, c)| c["passed"] == true);
        let mut row = serde_json::Map::new();
        for (name, check) in checks {
            row.insert(name.into(), check);
        }
        row.insert("future_poison".into(), json!(future_poison));
        row.insert("all_passed".into(), json!(passed));
        variants.push(Value::Object(row));
    }
    Ok(
        json!({"rows":plan.rows,"past":plan.past,"capacity":plan.capacity,"slots":plan.slots,
        "active_per_row":(0..plan.rows).map(|z| plan.active(z)).collect::<Vec<_>>(),
        "variants":variants,
        "all_passed":variants.iter().all(|v|v["all_passed"]==true)}),
    )
}

fn timing(ctx: &Context, module: &Module<'_>, plan: Plan) -> Result<Value> {
    let cache = reference::fixture(plan.capacity, plan.past, false);
    let operator = Operator::new(ctx, plan, &cache)?;
    Ok(json!({"rows":plan.rows,"past":plan.past,"slots":plan.slots,
        "canonical_lift_us":timed(ctx, module, &operator, Mode::Canonical)?,
        "shared_us":timed(ctx, module, &operator, Mode::Shared)?,
        "scope":"synthetic partial plus unchanged reduce, CUDA events, 8 iterations; not model throughput"}))
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    anyhow::ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let resources: Vec<_> = super::ENTRIES
        .iter()
        .chain(&super::SHARED_ENTRIES)
        .chain(&[
            "attention_split_fine_bf16_v2",
            "attention_split_reduce_bf16",
        ])
        .map(|name| Ok(json!({"entry":name,"resources":module.function(name)?.resources()?})))
        .collect::<Result<_>>()?;
    let mut cases = Vec::new();
    for plan in plans(safety)? {
        cases.push(case(&ctx, &module, plan)?);
    }
    let timings = if safety {
        Vec::new()
    } else {
        [
            Plan::new(5, 8187, 40960, 85)?,
            Plan::new(5, 32763, 40960, 85)?,
        ]
        .into_iter()
        .map(|plan| timing(&ctx, &module, plan))
        .collect::<Result<_>>()?
    };
    Ok(json!({"kind":"verify-shared-attention-exact-check",
        "all_passed":!cases.is_empty() && cases.iter().all(|c|c["all_passed"]==true),
        "device":ctx.info(),"jit_log":module.jit_log(),
        "tolerance":"zero: every partial record word, final BF16 and FP32 word",
        "authority":"ordinary M1 v2 partial + reduce launched once per token at past+z",
        "case_count":cases.len(),"cases":cases,"resources":resources,"timings":timings,
        "scope":if safety {"bounded sanitizer cases; not full operator coverage"}
            else {"standalone exact operator over tile/slot boundaries and long context; no model claim"}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_straddle_partition_boundaries_and_stay_valid() {
        let full = plans(false).unwrap();
        // Some launch has rows whose active split counts differ.
        assert!(full.iter().any(|plan| {
            let first = plan.active(0);
            (1..plan.rows).any(|z| plan.active(z) != first)
        }));
        assert!(
            full.iter()
                .any(|plan| plan.slots == 85 && plan.active(0) == 85)
        );
        assert!(full.iter().any(|plan| plan.past == 0));
        let safety = plans(true).unwrap();
        assert!(safety.iter().all(|plan| plan.capacity < 100));
    }
}
