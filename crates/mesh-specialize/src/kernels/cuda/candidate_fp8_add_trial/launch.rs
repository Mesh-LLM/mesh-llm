use super::{
    completion::Pending,
    fixtures::Fixture,
    guarded_outputs::{guarded_outputs, words},
};
use crate::kernels::cuda::driver::{Buffer, Context, Module};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

#[path = "launch/checks.rs"]
mod checks;

const K: usize = 17_408;
const GUARD: u8 = 0xa5;
const DYNAMIC: &str = "fp8_a16_linear_add_decode";
const STATIC: &str = "fp8_a16_linear_add_decode_k17408";
const CANDIDATE: &str = "fp8_a16_linear_add_decode_k17408_loads_first";

struct Storage<'ctx> {
    input: Buffer<'ctx>,
    weight: Buffer<'ctx>,
    scale: Buffer<'ctx>,
    residual: Buffer<'ctx>,
    output: Option<Buffer<'ctx>>,
    input_bytes: Vec<u8>,
    weight_bytes: Vec<u8>,
    scale_bytes: Vec<u8>,
    residual_bytes: Vec<u8>,
    output_bytes: Vec<u8>,
    input_readback: Vec<u8>,
    weight_readback: Vec<u8>,
    scale_readback: Vec<u8>,
    residual_readback: Vec<u8>,
    output_readback: Vec<u8>,
}

pub(super) fn check(
    ctx: &Context,
    module: &Module<'_>,
    fixture: &Fixture,
    entry: &str,
    in_place: bool,
    poison: u16,
) -> Result<Value> {
    let n = fixture.scale.len();
    ensure!(
        module.belongs_to(ctx),
        "FP8 add module belongs to another CUDA context"
    );
    ensure!(
        [DYNAMIC, STATIC, CANDIDATE].contains(&entry),
        "unauthorized FP8 add entry {entry}"
    );
    ensure!(
        [DYNAMIC, STATIC].contains(&fixture.control_entry),
        "fixture has unauthorized FP8 add control"
    );
    ensure!(
        entry == CANDIDATE || entry == fixture.control_entry,
        "entry is not this fixture's control or candidate"
    );
    ensure!(n > 0, "FP8 add output width must be nonzero");
    ensure!(fixture.input.len() == K, "FP8 add input extent mismatch");
    ensure!(
        fixture.weight.len() == n.checked_mul(K).context("FP8 add weight extent overflow")?,
        "FP8 add weight extent mismatch"
    );
    ensure!(
        fixture.residual.len() == n && fixture.expected.len() == n,
        "FP8 add output extent mismatch"
    );
    ensure!(
        entry != STATIC || n.is_multiple_of(16),
        "static FP8 add control requires N divisible by 16"
    );
    ensure!(
        fixture.control_entry != STATIC || n.is_multiple_of(16),
        "fixture static control requires N divisible by 16"
    );
    ensure!(
        entry != STATIC || fixture.control_entry == STATIC,
        "static launch requires the static fixture baseline"
    );
    let input_bytes = words(&fixture.input);
    let weight_bytes = fixture.weight.clone();
    let scale_bytes = words(&fixture.scale);
    let (residual_bytes, output_bytes) = guarded_outputs(&fixture.residual, poison, in_place);
    let output_extent = output_bytes.len();
    let input_bytes_len = input_bytes.len();
    let weight_bytes_len = weight_bytes.len();
    let scale_bytes_len = scale_bytes.len();
    let residual_bytes_len = residual_bytes.len();
    let output_readback_len = output_extent;
    let mut pending = Pending::new(
        Storage {
            input: Buffer::new(ctx, input_bytes_len)?,
            weight: Buffer::new(ctx, weight_bytes_len)?,
            scale: Buffer::new(ctx, scale_bytes_len)?,
            residual: Buffer::new(ctx, residual_bytes_len)?,
            output: if in_place {
                None
            } else {
                Some(Buffer::new(ctx, output_extent)?)
            },
            input_bytes,
            weight_bytes,
            scale_bytes,
            residual_bytes,
            output_bytes,
            input_readback: vec![0; input_bytes_len],
            weight_readback: vec![0; weight_bytes_len],
            scale_readback: vec![0; scale_bytes_len],
            residual_readback: vec![0; residual_bytes_len],
            output_readback: vec![0; output_readback_len],
        },
        || ctx.synchronize(),
    );
    let storage = pending.storage();
    ensure!(
        storage.input.pointer().is_multiple_of(16) && storage.weight.pointer().is_multiple_of(8),
        "FP8 add input/code alignment mismatch"
    );
    ensure!(
        storage.scale.pointer().is_multiple_of(2)
            && storage.residual.pointer().is_multiple_of(2)
            && storage
                .output
                .as_ref()
                .is_none_or(|buffer| buffer.pointer().is_multiple_of(2)),
        "FP8 add BF16 alignment mismatch"
    );
    storage.input.upload(&storage.input_bytes)?;
    storage.weight.upload(&storage.weight_bytes)?;
    storage.scale.upload(&storage.scale_bytes)?;
    storage.residual.upload(if in_place {
        &storage.output_bytes
    } else {
        &storage.residual_bytes
    })?;
    if let Some(output) = &storage.output {
        output.upload(&storage.output_bytes)?;
    }
    let function = module.function(entry)?;
    let resources = function.resources()?;
    ensure!(
        resources.max_threads_per_block >= 256,
        "FP8 add function supports fewer than 256 threads"
    );
    let mut pointers = [
        storage.input.pointer(),
        storage.weight.pointer(),
        storage.scale.pointer(),
        storage.residual.pointer(),
        match &storage.output {
            Some(output) => output.pointer(),
            None => storage.residual.pointer(),
        },
    ];
    let mut dimensions = [u32::try_from(n)?, u32::try_from(K)?];
    let mut arguments = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast::<c_void>())
        .chain(
            dimensions
                .iter_mut()
                .map(std::ptr::from_mut::<u32>)
                .map(|p| p.cast::<c_void>()),
        )
        .collect::<Vec<_>>();
    // SAFETY: The seven values are input, weight, scale, residual, output, N, K. Fixture boundary extents are validated above; K is 17408, pointer alignments match the ABI, and the only alias is exact residual/output equality for in-place. Pending owns every device allocation and host upload Vec until explicit context synchronization.
    unsafe {
        function.launch(
            [u32::try_from(n.div_ceil(16))?, 1, 1],
            [256, 1, 1],
            0,
            &mut arguments,
        )
    }
    .context("FP8 add launch failed")?;
    ctx.synchronize().context("FP8 add completion failed")?;
    {
        let storage = pending.storage_mut();
        let output = if in_place {
            &storage.residual
        } else {
            storage
                .output
                .as_ref()
                .context("output allocation missing")?
        };
        output.download(&mut storage.output_readback)?;
        storage.input.download(&mut storage.input_readback)?;
        storage.weight.download(&mut storage.weight_readback)?;
        storage.scale.download(&mut storage.scale_readback)?;
        storage.residual.download(&mut storage.residual_readback)?;
    }
    let storage = pending.storage();
    let actual = &storage.output_readback;
    let live_bytes = n
        .checked_mul(2)
        .context("FP8 add live output extent overflow")?;
    let first_mismatch = fixture
        .expected
        .iter()
        .enumerate()
        .find_map(|(i, expected)| {
            let start = i.checked_mul(2)?;
            let actual = u16::from_le_bytes(actual.get(start..start + 2)?.try_into().ok()?);
            (actual != *expected)
                .then(|| json!({"index":i,"actual_bits":actual,"expected_bits":expected}))
        });
    let guards_intact = actual
        .get(live_bytes..)
        .is_some_and(|tail| tail.iter().all(|byte| *byte == GUARD));
    let inputs_unchanged = checks::inputs_unchanged(
        checks::Readbacks {
            input: &storage.input_readback,
            weight: &storage.weight_readback,
            scale: &storage.scale_readback,
            residual: &storage.residual_readback,
            output: &storage.output_readback,
        },
        checks::Uploads {
            input: &storage.input_bytes,
            weight: &storage.weight_bytes,
            scale: &storage.scale_bytes,
            residual: &storage.residual_bytes,
        },
        in_place,
    );
    let all_passed = first_mismatch.is_none() && guards_intact && inputs_unchanged;
    let output = json!({"entry":entry,"in_place":in_place,"poison":poison,"channels":n,"width":K,"all_passed":all_passed,"first_mismatch":first_mismatch,"guards_intact":guards_intact,"inputs_unchanged":inputs_unchanged,"resources":resources});
    drop(pending.complete());
    Ok(output)
}
