//! Real retained FC weights against current C8. Direct qualification only.
//! Deterministic dense inputs are not captured model-stem activations.

use super::super::{
    driver::{Buffer, Context, Function, Module},
    resident_native_mtp::{NativeMtpParentBinding, NativeMtpQ8Binding, ResidentNativeMtp},
    resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
};
use super::fixture::{GROUPS, K, ROWS, filled};
use crate::packages::qwen3_8_27b::native_source::NativeModelSource;
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{ffi::c_void, path::Path};

pub(super) const CONTROL: &str = "native_mtp_q8_sliced_k_fc_c8";
pub(super) const PIPELINE: &str = "native_mtp_q8_sliced_k_fc_c8_pipeline";
const SHAPES: [usize; 6] = [1, 5, 127, 128, 129, 2048];
pub(super) const CHUNK_BYTES: usize = 1024 * 1024;
const GUARD_WORDS: usize = 128;
const GUARD_BITS: u16 = 0x5a93;
const POISONS: [u16; 2] = [0x7fc1, 0xffc2];

pub(super) fn run(artifact: &Path, ptx: &str, device: i32) -> Result<Value> {
    let mut source = NativeModelSource::open(artifact)?;
    let source_view = source.native_mtp_views()?.fc.clone();
    let context = Context::new(device)?;
    ensure!(context.info().major >= 8, "FC pipeline requires SM80+");
    let module = Module::load(&context, ptx)?;
    let resident = ResidentNativeMtp::load(&context, &mut source)?;
    ensure!(
        resident.belongs_to(&context),
        "FC resident context mismatch"
    );
    let binding = resident.q8(&resident.views().fc)?;
    ensure!(
        *binding.view() == source_view,
        "FC saved source view differs"
    );
    validate_binding(&binding)?;
    let control = module.function(CONTROL)?;
    let pipeline = module.function(PIPELINE)?;
    let resources = [control.resources()?, pipeline.resources()?];
    ensure!(
        resources
            .iter()
            .all(|item| item.max_threads_per_block >= 256),
        "FC C8 block exceeds JIT function limit"
    );
    ensure!(
        resources[1].static_shared_bytes >= 33_792,
        "FC pipeline lacks two staging slots"
    );
    let mut scratch = filled(CHUNK_BYTES, 0_u8)?;
    let initial_hash = hash_parent(binding.parent(), &mut scratch)?;
    ensure!(
        initial_hash == binding.parent().sha256(),
        "FC initial resident hash differs"
    );
    let mut cases = Vec::with_capacity(SHAPES.len());
    for tokens in SHAPES {
        let input_bytes = input_bytes(tokens)?;
        cases.push(run_case(
            &context,
            [&control, &pipeline],
            &binding,
            tokens,
            &input_bytes,
            &mut scratch,
        )?);
    }
    let view = binding.view();
    let parent = binding.parent();
    let mut verification = source.verification_report();
    if let Some(fields) = verification.as_object_mut() {
        fields.remove("startup_verification_seconds");
    }
    Ok(json!({
        "schema_version": 1, "kind": "native-mtp-q8-fc-c8-pipeline-real-weights-v1",
        "all_passed": true, "device": context.info(), "jit_log": module.jit_log(),
        "control": CONTROL, "candidate": PIPELINE,
        "control_resources": resources[0], "candidate_resources": resources[1],
        "shape": [ROWS, K], "block": [256, 1, 1], "dynamic_shared_bytes": 0,
        "physical_parent": {
            "object_id": parent.object_id(), "bytes": parent.bytes(),
            "expected_sha256": parent.sha256(), "initial_resident_sha256": initial_hash,
            "source_copy_verified": true, "saved_view_matches": true, "identity_row_map": true,
            "codes": {"offset": view.codes.offset, "bytes": view.codes.bytes},
            "scales": {"offset": view.scale_bits.offset, "bytes": view.scale_bits.bytes},
        },
        "source_verification": verification, "cases": cases,
        "input": {
            "kind": "seeded-dense-finite-bf16-nontrivial-mantissa-v1",
            "seed": "0x14285319", "captured_stem": false,
            "non_dyadic_scope": "outside simple half-integer fixtures; every finite BF16 is mathematically dyadic",
        },
        "readback_chunk_bytes": CHUNK_BYTES, "timing_claim": false,
        "native_mtp_admitted": false, "model_executable": false,
        "gate": "all live BF16 bits equal first current-C8 snapshot; any mismatch rejects",
        "limitations": [
            "captured actual stem inputs STILL MISSING",
            "current C8 is the differential control, not an independent arithmetic oracle",
            "strict memcheck/synccheck/racecheck and model qualification remain separate parent gates",
            "no model selection, timing, inference, acceptance or quality qualification"
        ],
    }))
}

pub(super) fn validate_binding(binding: &NativeMtpQ8Binding<'_, '_>) -> Result<()> {
    let view = binding.view();
    let code_bytes = u64::try_from(ROWS * K)?;
    let scale_bytes = u64::try_from(ROWS * GROUPS * 2)?;
    ensure!(
        view.shape == [ROWS, K] && view.padded_k == K && view.group_size == 32,
        "FC full packed geometry differs"
    );
    ensure!(binding.rows_are(0..ROWS), "FC row map must be identity");
    ensure!(
        view.codes.offset == 0
            && view.codes.bytes == code_bytes
            && view.scale_bits.offset == code_bytes
            && view.scale_bits.bytes == scale_bytes
            && view.scale_count == ROWS * GROUPS,
        "FC retained plane layout differs"
    );
    ensure!(
        binding.parent().object_id() == view.object_id
            && binding.parent().bytes() == code_bytes + scale_bytes,
        "FC physical parent identity/extent differs"
    );
    Ok(())
}

fn mix(mut word: u32) -> u32 {
    word ^= word >> 16;
    word = word.wrapping_mul(0x7feb_352d);
    word ^= word >> 15;
    word = word.wrapping_mul(0x846c_a68b);
    word ^ (word >> 16)
}

fn input_bytes(tokens: usize) -> Result<Vec<u8>> {
    let count = tokens.checked_mul(K).context("FC input extent overflow")?;
    let mut bytes = filled(
        count.checked_mul(2).context("FC input byte overflow")?,
        0_u8,
    )?;
    for (index, pair) in bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let seed = mix(u32::try_from(index)? ^ 0x1428_5319);
        let sign = u16::try_from((seed >> 16) & 0x8000)?;
        let exponent = u16::try_from(122 + ((seed >> 8) % 7))?;
        let mantissa = u16::try_from(seed % 127 + 1)?;
        *pair = (sign | (exponent << 7) | mantissa).to_le_bytes();
    }
    Ok(bytes)
}

pub(super) fn run_case(
    context: &Context,
    functions: [&Function<'_, '_>; 2],
    binding: &NativeMtpQ8Binding<'_, '_>,
    tokens: usize,
    input_bytes: &[u8],
    scratch: &mut [u8],
) -> Result<Value> {
    let expected_bytes = tokens
        .checked_mul(K)
        .and_then(|count| count.checked_mul(2))
        .context("FC input extent overflow")?;
    ensure!(
        input_bytes.len() == expected_bytes,
        "FC input extent differs"
    );
    let input_sha256 = hex::encode(Sha256::digest(input_bytes));
    let count = tokens
        .checked_mul(ROWS)
        .context("FC output extent overflow")?;
    let live_bytes = count.checked_mul(2).context("FC output byte overflow")?;
    let input = Buffer::new(context, input_bytes.len())?;
    let output = Buffer::new(context, live_bytes + GUARD_WORDS * 4)?;
    // Declared after the allocations: every failure drains before either owner drops.
    let completion = ChainCompletion::new(|| drain_chain_context(context));
    input.upload(input_bytes)?;
    let pointers = [
        binding.codes_pointer()?,
        binding.scale_bits_pointer()?,
        input.pointer(),
        output
            .pointer()
            .checked_add(u64::try_from(GUARD_WORDS * 2)?)
            .context("FC output guard pointer overflow")?,
    ];
    ensure!(
        pointers.iter().all(|pointer| pointer % 16 == 0),
        "FC plane alignment differs"
    );
    let mut baseline = filled(live_bytes, 0_u8)?;
    let mut runs = 0;
    for excess in [0_u32, 1] {
        for poison in POISONS {
            for (kind, function) in functions.iter().enumerate() {
                poison_output(&output, live_bytes, poison, scratch)?;
                for repeat in 0..2 {
                    launch(context, function, pointers, tokens, excess)?;
                    let checked = (|| -> Result<()> {
                        check_output(&output, &mut baseline, runs == 0, scratch)?;
                        check_input(&input, input_bytes, scratch)?;
                        ensure!(
                            hash_parent(binding.parent(), scratch)? == binding.parent().sha256(),
                            "FC immutable physical parent changed"
                        );
                        Ok(())
                    })();
                    checked.with_context(|| format!(
                        "FC real-weight T{tokens} entry {} poison {poison:#06x} repeat {repeat} excess-y {excess}",
                        [CONTROL, PIPELINE][kind]
                    ))?;
                    runs += 1;
                }
            }
        }
    }
    context.synchronize()?;
    completion.complete();
    Ok(json!({
        "tokens": tokens, "all_passed": true, "runs": runs,
        "grid": [320, tokens.div_ceil(5), 1],
        "excess_grid": [320, tokens.div_ceil(5) + 1, 1],
        "block": [256, 1, 1], "dynamic_shared_bytes": 0,
        "live_words_per_run": count, "exact_mismatches": 0, "nonfinite_outputs": 0,
        "guard_words_per_run": GUARD_WORDS * 2, "guard_mismatches": 0,
        "immutable_planes": ["entire FC physical parent including codes/scales", "all activation bytes"],
        "immutable_checks_per_run": true, "poisons": POISONS, "repeats_per_poison": 2,
        "input_bytes": input_bytes.len(), "input_sha256": input_sha256,
        "control_output_sha256": hex::encode(Sha256::digest(&baseline)),
        "tail_tokens": tokens % 5, "input_padding_bytes": 0,
    }))
}

fn launch(
    context: &Context,
    function: &Function<'_, '_>,
    mut pointers: [u64; 4],
    tokens: usize,
    excess: u32,
) -> Result<()> {
    let mut tokens = u32::try_from(tokens)?;
    let grid = [320, tokens.div_ceil(5) + excess, 1];
    let mut arguments = [std::ptr::null_mut(); 5];
    for (argument, pointer) in arguments[..4].iter_mut().zip(&mut pointers) {
        *argument = std::ptr::from_mut(pointer).cast::<c_void>();
    }
    arguments[4] = std::ptr::from_mut(&mut tokens).cast::<c_void>();
    // SAFETY: [Category 8 - FFI boundary] Checked saved full FC planes and owned
    // exact-sized input/guarded output match both entries' five-argument ABI.
    // All pointers are aligned and disjoint. run_case retains their owners and
    // arms ChainCompletion before launching, including error/unwind drain paths.
    unsafe { function.launch(grid, [256, 1, 1], 0, &mut arguments) }?;
    context.synchronize()
}

fn poison_output(
    output: &Buffer<'_>,
    live_bytes: usize,
    poison: u16,
    scratch: &mut [u8],
) -> Result<()> {
    let guards = [GUARD_BITS.to_le_bytes(); GUARD_WORDS].concat();
    output.upload_at(0, &guards)?;
    output.upload_at(GUARD_WORDS * 2 + live_bytes, &guards)?;
    for pair in scratch.as_chunks_mut::<2>().0 {
        *pair = poison.to_le_bytes();
    }
    for offset in (0..live_bytes).step_by(scratch.len()) {
        let length = (live_bytes - offset).min(scratch.len());
        output.upload_at(GUARD_WORDS * 2 + offset, &scratch[..length])?;
    }
    Ok(())
}

fn check_output(
    output: &Buffer<'_>,
    baseline: &mut [u8],
    capture: bool,
    scratch: &mut [u8],
) -> Result<()> {
    let mut guard = [0_u8; GUARD_WORDS * 2];
    for offset in [0, GUARD_WORDS * 2 + baseline.len()] {
        output.download_at(offset, &mut guard)?;
        ensure!(
            guard
                .as_chunks::<2>()
                .0
                .iter()
                .all(|pair| u16::from_le_bytes(*pair) == GUARD_BITS),
            "FC output guard changed at byte {offset}"
        );
    }
    for (chunk, expected) in baseline.chunks_mut(scratch.len()).enumerate() {
        let offset = chunk * scratch.len();
        let actual = &mut scratch[..expected.len()];
        output.download_at(GUARD_WORDS * 2 + offset, actual)?;
        for (lane, (pair, reference)) in actual
            .as_chunks::<2>()
            .0
            .iter()
            .zip(expected.as_chunks::<2>().0)
            .enumerate()
        {
            let word = u16::from_le_bytes(*pair);
            let index = offset / 2 + lane;
            ensure!(
                word & 0x7f80 != 0x7f80,
                "FC nonfinite output token {} row {}",
                index / ROWS,
                index % ROWS
            );
            ensure!(
                capture || pair == reference,
                "FC EXACT rejected token {} row {} currentC8={:#06x} actual={word:#06x}",
                index / ROWS,
                index % ROWS,
                u16::from_le_bytes(*reference)
            );
        }
        if capture {
            expected.copy_from_slice(actual);
        }
    }
    Ok(())
}

pub(super) fn check_input(input: &Buffer<'_>, expected: &[u8], scratch: &mut [u8]) -> Result<()> {
    for (chunk, expected) in expected.chunks(scratch.len()).enumerate() {
        let offset = chunk * scratch.len();
        let actual = &mut scratch[..expected.len()];
        input.download_at(offset, actual)?;
        if let Some(lane) = actual.iter().zip(expected).position(|(a, b)| a != b) {
            anyhow::bail!("FC immutable activation changed at byte {}", offset + lane);
        }
    }
    Ok(())
}

pub(super) fn hash_parent(
    parent: &NativeMtpParentBinding<'_, '_>,
    scratch: &mut [u8],
) -> Result<String> {
    let mut digest = Sha256::new();
    let mut offset = 0_u64;
    while offset < parent.bytes() {
        let length = usize::try_from((parent.bytes() - offset).min(u64::try_from(scratch.len())?))?;
        parent.read_range(offset, &mut scratch[..length])?;
        digest.update(&scratch[..length]);
        offset += u64::try_from(length)?;
    }
    Ok(hex::encode(digest.finalize()))
}
