//! Compare round readers against BF16 readers fed the independent host FP16 image.
use super::{chain, data::Inputs, *};
use crate::attention_v_fp16_reference::fp16_value;
use crate::entry_reference::round_bf16;

fn counts(values: &[u16]) -> [u32; 3] {
    let mut counts = [0; 3];
    for &bits in values {
        let value = f32::from_bits(u32::from(bits) << 16);
        let half = fp16_value(bf16_to_fp16(bits));
        if value.is_nan() {
            counts[2] += 1;
        } else if half.is_infinite() {
            counts[0] += 1;
        } else if half.to_bits() != f64::from(value).to_bits() {
            counts[1] += 1;
        }
    }
    counts
}

pub(super) fn run(ctx: &Context, module: &Module<'_>) -> Result<Value> {
    let mut cases = Vec::new();
    for context in CONTEXTS {
        let capacity = context + TAIL;
        let mut input = Inputs::new(context, false);
        for (i, v) in input.v.iter_mut().enumerate() {
            if i % 97 == 0 {
                *v = [0x3381, 0xb381, 0x8001, 0x3300][i / 97 % 4];
            }
        }
        let reference = Inputs {
            k: input.k.clone(),
            v: input
                .v
                .iter()
                .map(|&v| round_bf16(fp16_value(bf16_to_fp16(v)) as f32))
                .collect(),
        };
        let source = chain::Source::new(ctx, &input)?;
        let reference_source = chain::Source::new(ctx, &reference)?;
        let off = chain::Arm::new(ctx, module, capacity, false)?;
        let round = chain::Arm::new(ctx, module, capacity, true)?;
        let mut prompt = Vec::new();
        for start in (0..context).step_by(CHUNK) {
            let rows = CHUNK.min(context - start);
            let q = allocate(ctx, &Inputs::bytes(&input.query(start, rows)))?;
            let a = off.prefill(ctx, &reference_source, q.pointer(), [start, rows])?;
            let b = round.prefill(ctx, &source, q.pointer(), [start, rows])?;
            prompt.push(chain::compare_outputs(
                &a,
                &b,
                json!({"past":start,"rows":rows}),
            ));
        }
        // Tail re-appends rounded inputs to both arms. The rounded reference is exactly
        // BF16 representable; the prompt already exercises subnormal loss on the device.
        let tail = chain::tail(
            ctx,
            module,
            [&off, &round],
            (&reference, &reference_source),
            context,
        )?;
        let actual = round.counts()?;
        let expected = counts(&input.v[..context * ROW]);
        let passed = actual == expected
            && actual[1] > 0
            && !stream_fp16::Policy::Round.rejects(actual)
            && stream_fp16::Policy::On.rejects(actual)
            && prompt.iter().all(|c| c["passed"] == true)
            && tail.iter().all(|c| c["all_passed"] == true);
        cases.push(
            json!({"context":context,"host_counts":expected,"device_counts":actual,
            "prompt":prompt,"tail":tail,"all_passed":passed}),
        );
    }
    let input = Inputs::new(CHUNK, true);
    let source = chain::Source::new(ctx, &input)?;
    let arm = chain::Arm::new(ctx, module, CHUNK + TAIL, true)?;
    arm.append(&source, [0, CHUNK], None)?;
    let position = allocate(ctx, &(CHUNK as u32).to_le_bytes())?;
    arm.append(&source, [CHUNK, TAIL], Some(position.pointer()))?;
    ctx.synchronize()?;
    let expected = counts(&input.v);
    let actual = arm.counts()?;
    let hostile_passed = actual == expected
        && actual.iter().all(|&c| c > 0)
        && stream_fp16::Policy::Round.rejects(actual);
    Ok(
        json!({"all_passed":hostile_passed && cases.iter().all(|c| c["all_passed"] == true),
        "cases":cases,"adversarial":{"host_counts":expected,"device_counts":actual,
            "forward_rejected":stream_fp16::Policy::Round.rejects(actual),"all_passed":hostile_passed},
        "tolerance":"zero BF16 and FP32 output word mismatches against host FP16-rounded BF16 reference"}),
    )
}
