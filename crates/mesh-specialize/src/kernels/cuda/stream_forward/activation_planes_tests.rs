use super::super::{
    plan::{ArenaPlan, BufferSpec, peak_live_bytes},
    prefill_fused_quant,
    program::{Shapes, forward_program},
    weights::ProjectionWeights,
};
use super::*;
use fp8_swiglu_prefill::Schedule as Fp8;
use nvfp4_swiglu_prefill::Schedule as Nvfp4;

const NINFER: (Nvfp4, Fp8) = (Nvfp4::Ninfer, Fp8::Ninfer);

fn qwen() -> Shapes {
    Shapes {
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
    }
}

fn projection(width: usize, channels: usize, arithmetic: Arithmetic) -> ProjectionWeights {
    ProjectionWeights {
        weight: 0,
        scale: 0,
        width,
        channels,
        arithmetic,
    }
}

fn mlp(nvfp4: bool, up_scale: f32) -> MlpWeights {
    let arithmetic = |input_scale| {
        if nvfp4 {
            Arithmetic::Nvfp4 {
                input_scale,
                factor: 3.0,
                inverse_weight_divisor: 1.0,
            }
        } else {
            Arithmetic::Fp8
        }
    };
    MlpWeights {
        gate: projection(5120, 17408, arithmetic(0.5)),
        up: projection(5120, 17408, arithmetic(up_scale)),
        down: projection(17408, 5120, arithmetic(0.25)),
        nvfp4,
    }
}

/// The 27B target: 56 NVFP4 MLPs and 8 FP8 MLPs with shared gate/up input scales.
fn model() -> Vec<MlpWeights> {
    (0..64).map(|layer| mlp(layer % 8 != 0, 0.5)).collect()
}

/// The production prefill plan hooks that touch the MLP section, then H-1.
fn plan(rows: usize, shrink_to: Option<usize>) -> Vec<BufferSpec> {
    let mut specs = forward_program(&qwen(), rows, false).unwrap();
    nvfp4_swiglu_prefill::extend_lifetimes(&mut specs).unwrap();
    fp8_swiglu_prefill::extend_lifetimes(&mut specs).unwrap();
    prefill_fused_quant::extend_lifetimes(&mut specs).unwrap();
    if let Some(planned) = shrink_to {
        shrink(&mut specs, &qwen(), planned).unwrap();
    }
    specs
}

fn bytes(specs: &[BufferSpec], name: &str) -> usize {
    specs.iter().find(|s| s.name == name).unwrap().bytes
}

#[test]
fn fused_model_plans_side_planes_for_eight_rows_only() {
    let model = model();
    for rows in [9, 16, 512, 2048] {
        assert_eq!(planned_rows(rows, &model, NINFER), 8, "{rows}");
    }
    for rows in 1..=8 {
        assert_eq!(planned_rows(rows, &model, NINFER), rows);
    }
}

#[test]
fn any_unfused_mlp_keeps_full_planes() {
    let target = model();
    for schedules in [
        (Nvfp4::Split, Fp8::Ninfer),
        (Nvfp4::Ninfer, Fp8::Split),
        (Nvfp4::Split, Fp8::Split),
    ] {
        assert_eq!(planned_rows(2048, &target, schedules), 2048);
    }
    let mut split_scales = model();
    split_scales[1] = mlp(true, 0.75);
    assert_eq!(planned_rows(2048, &split_scales, NINFER), 2048);
    let mut odd = model();
    odd[3].up.channels = 8704;
    assert_eq!(planned_rows(2048, &odd, NINFER), 2048);
    let mut mixed = model();
    mixed[2].nvfp4 = false;
    assert_eq!(planned_rows(2048, &mixed, NINFER), 2048);
}

/// Only `act.values` is written by every route above 8 rows: each fused SwiGLU entry
/// receives `activation[0]` alone, so the side planes are dead at 2048 rows.
#[test]
fn side_planes_shrink_and_the_plan_stays_valid_and_disjoint() {
    let full = plan(2048, None);
    let shrunk = plan(2048, Some(8));
    for section in ["mlp8", "mlp4"] {
        for (name, width) in PLANES {
            let name = format!("{section}.act.{name}");
            assert_eq!(bytes(&full, &name), 2048 * 17408 * width);
            assert_eq!(bytes(&shrunk, &name), 8 * 17408 * width);
        }
        let values = format!("{section}.act.values");
        assert_eq!(bytes(&shrunk, &values), 2048 * 17408 * 2);
    }
    let before = ArenaPlan::place(&full).unwrap();
    let after = ArenaPlan::place(&shrunk).unwrap();
    after.validate(&shrunk).unwrap();
    // 2048 x 17408 x (4 + 2 + 4) - 8 x 17408 x 10 per section; sections never overlap.
    let removed = (2048 - 8) * 17408 * 10;
    assert_eq!(removed, 355_123_200);
    assert!(peak_live_bytes(&shrunk) < peak_live_bytes(&full));
    assert!(after.total_bytes < before.total_bytes);
    let saved = before.total_bytes - after.total_bytes;
    assert!(saved >= 250 << 20, "saved {saved} bytes");
    assert!(saved <= removed + 256 * 6, "saved {saved} bytes");
}

/// The side planes are written by the SiLU-product step only and read by no later
/// step, so no consumer can observe their bytes; the down projection reads `act.values`.
#[test]
fn side_planes_have_no_reader_in_the_forward_template() {
    for rows in [1, 9, 2048] {
        let specs = plan(rows, None);
        for section in ["mlp8", "mlp4"] {
            let values = specs
                .iter()
                .find(|s| s.name == format!("{section}.act.values"))
                .unwrap();
            for (plane, _) in PLANES {
                let side = specs
                    .iter()
                    .find(|s| s.name == format!("{section}.act.{plane}"))
                    .unwrap();
                assert_eq!(
                    (side.first, side.last),
                    (values.first, values.first),
                    "{}",
                    side.name
                );
            }
            assert!(
                values.last > values.first,
                "{section}.act.values feeds the down projection"
            );
        }
    }
}

#[test]
fn shrink_rejects_a_plan_without_side_planes() {
    let mut specs = plan(16, None);
    specs.retain(|spec| spec.name != "mlp4.act.raw");
    assert!(shrink(&mut specs, &qwen(), 8).is_err());
}
