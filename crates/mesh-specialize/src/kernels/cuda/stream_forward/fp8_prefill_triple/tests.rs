use super::super::plan::{ArenaPlan, BufferSpec, Program};
use super::{INPUTS, OUTPUTS, parse, prepare};

fn template(rows: usize, reuse: bool) -> Vec<BufferSpec> {
    let mut program = Program::new();
    program
        .op(
            [].as_slice(),
            [("attn.norm.out", rows * 5120 * 2)].as_slice(),
        )
        .unwrap();
    program
        .op(
            ["attn.norm.out"].as_slice(),
            [("attn.q.codes", rows * 5120), ("attn.q.scales", rows * 4)].as_slice(),
        )
        .unwrap();
    for (prefix, channels) in [("q", 12_288), ("k", 1024), ("v", 1024)] {
        let values = format!("attn.{prefix}.values");
        let raw = format!("attn.{prefix}.raw");
        if !reuse && prefix != "q" {
            program
                .op(&["attn.norm.out"], &[("temporary", rows * 5120)])
                .unwrap();
        }
        program
            .op(
                &["attn.norm.out", "attn.q.codes", "attn.q.scales"],
                &[
                    (values.as_str(), rows * channels * 2),
                    (raw.as_str(), rows * channels * 4),
                ],
            )
            .unwrap();
    }
    program
        .op(
            OUTPUTS.as_slice(),
            [("prepared", rows * 6144 * 2)].as_slice(),
        )
        .unwrap();
    let mut specs = program.finish();
    if !reuse {
        let query_step = find(&specs, "attn.q.values").first;
        for spec in &mut specs {
            if matches!(spec.name.as_str(), "attn.q.codes" | "attn.q.scales") {
                spec.last = query_step;
            }
        }
    }
    specs
}

fn find<'a>(specs: &'a [BufferSpec], name: &str) -> &'a BufferSpec {
    specs.iter().find(|spec| spec.name == name).unwrap()
}

fn required_lifetimes(original: &[BufferSpec]) -> Vec<BufferSpec> {
    let mut required = original.to_vec();
    let first = find(original, "attn.q.values").first;
    let last = find(original, "attn.v.values").first;
    for spec in &mut required {
        if INPUTS.contains(&spec.name.as_str()) {
            spec.last = spec.last.max(last);
        }
        if OUTPUTS.contains(&spec.name.as_str()) {
            spec.first = first;
        }
    }
    required
}

#[test]
fn original_placement_allows_a_fused_output_to_alias_live_quantized_input() {
    let original = template(512, false);
    let plan = ArenaPlan::place(&original).unwrap();
    assert!(plan.validate(&required_lifetimes(&original)).is_err());
}

#[test]
fn fused_inputs_and_outputs_are_disjoint_when_prefill_is_enabled() {
    for rows in [
        9, 11, 12, 25, 63, 64, 65, 127, 128, 129, 511, 512, 513, 2047, 2048,
    ] {
        for reuse in [false, true] {
            let original = template(rows, reuse);
            let required = required_lifetimes(&original);
            let mut selected = original.clone();
            prepare(&mut selected, rows, true).unwrap();
            let plan = ArenaPlan::place(&selected).unwrap();
            plan.validate(&required).unwrap();
            for (before, after) in original.iter().zip(&selected) {
                assert_eq!(before.name, after.name);
                assert_eq!(before.bytes, after.bytes);
                if !INPUTS.contains(&before.name.as_str())
                    && !OUTPUTS.contains(&before.name.as_str())
                {
                    assert_eq!(before, after);
                }
            }
        }
    }
}

#[test]
fn disabled_and_decode_plans_keep_every_existing_interval() {
    for (rows, enabled) in [(2048, false), (1, true), (5, true), (8, true)] {
        let original = template(rows, false);
        let mut selected = original.clone();
        prepare(&mut selected, rows, enabled).unwrap();
        assert_eq!(selected, original);
    }
}

#[test]
fn missing_output_rejects_the_plan_without_partial_mutation() {
    let mut selected = template(512, false);
    selected.retain(|spec| spec.name != "attn.v.raw");
    let original = selected.clone();
    assert!(prepare(&mut selected, 512, true).is_err());
    assert_eq!(selected, original);
}

#[test]
fn triple_selection_defaults_off_and_rejects_malformed_values() {
    assert!(!parse(None).unwrap());
    assert!(!parse(Some("off")).unwrap());
    assert!(parse(Some("on")).unwrap());
    for value in ["", "On", "1", "on ", "baseline"] {
        assert!(parse(Some(value)).is_err());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn full_forward_template_protects_fused_outputs_with_both_quantization_modes() {
    use super::super::program::{Shapes, forward_program};
    let shapes = Shapes {
        hidden: 5120,
        intermediate: 17408,
        vocabulary: 248_320,
        gdn_key_heads: 16,
        gdn_value_heads: 48,
        gdn_head_width: 128,
        query_heads: 24,
        kv_heads: 4,
        attention_width: 256,
        rotary_dim: 64,
    };
    for rows in [9, 12, 25, 128, 512, 2048] {
        for reuse in [false, true] {
            let mut specs = forward_program(&shapes, rows, reuse).unwrap();
            let required = required_lifetimes(&specs);
            prepare(&mut specs, rows, true).unwrap();
            ArenaPlan::place(&specs)
                .unwrap()
                .validate(&required)
                .unwrap();
        }
    }
}
