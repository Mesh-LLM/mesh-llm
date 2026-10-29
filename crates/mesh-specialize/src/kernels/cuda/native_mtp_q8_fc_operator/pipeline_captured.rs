//! Captured stem operand replay against current C8, differential evidence only.
//! The caller's fixture label owns target-hidden versus frozen-input provenance.

use super::super::resident_native_mtp::NativeMtpQ8Binding;
use super::{
    fixture::{K, ROWS, filled},
    launch::DeviceInputRequest,
    pipeline_resident::{self, CHUNK_BYTES, CONTROL, PIPELINE},
};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};

pub(super) fn run(request: DeviceInputRequest<'_, '_, '_>) -> Result<Value> {
    let binding = validate_request(&request)?;
    let control = request.module.function(CONTROL)?;
    let pipeline = request.module.function(PIPELINE)?;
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
    let parent = binding.parent();
    let initial_hash = pipeline_resident::hash_parent(parent, &mut scratch)?;
    ensure!(
        initial_hash == parent.sha256(),
        "FC initial resident hash differs"
    );
    // Drain pending stem work before capturing the complete operand. No conversion
    // or synthetic activation generation occurs between capture and replay.
    request.context.synchronize()?;
    let mut input_bytes = filled(request.input.len(), 0_u8)?;
    for (chunk, destination) in input_bytes.chunks_mut(CHUNK_BYTES).enumerate() {
        let readback = &mut scratch[..destination.len()];
        request.input.download_at(chunk * CHUNK_BYTES, readback)?;
        destination.copy_from_slice(readback);
    }
    let case = pipeline_resident::run_case(
        request.context,
        [&control, &pipeline],
        &binding,
        request.tokens,
        &input_bytes,
        &mut scratch,
    )?;
    pipeline_resident::check_input(request.input, &input_bytes, &mut scratch)?;
    let final_hash = pipeline_resident::hash_parent(parent, &mut scratch)?;
    ensure!(final_hash == initial_hash, "FC captured parent changed");
    let view = binding.view();
    Ok(json!({
        "schema_version": 1, "kind": "native-mtp-q8-fc-c8-pipeline-captured-stem-v1",
        "all_passed": true, "captured_stem": true, "differential_only": true,
        "device": request.context.info(), "jit_log": request.module.jit_log(),
        "control": CONTROL, "candidate": PIPELINE,
        "control_resources": resources[0], "candidate_resources": resources[1],
        "shape": [ROWS, K], "block": [256, 1, 1], "dynamic_shared_bytes": 0,
        "input": {
            "kind": "captured-device-stem-concatenated-bf16",
            "captured_stem": true, "provenance": "caller fixture label",
            "bytes": input_bytes.len(), "sha256": case["input_sha256"],
            "original_device_input_unchanged": true,
        },
        "input_sha256": case["input_sha256"],
        "control_output_sha256": case["control_output_sha256"],
        "candidate_output_sha256": case["control_output_sha256"],
        "physical_parent": {
            "object_id": parent.object_id(), "bytes": parent.bytes(),
            "expected_sha256": parent.sha256(), "initial_resident_sha256": initial_hash,
            "final_resident_sha256": final_hash,
            "saved_view_matches": true, "identity_row_map": true,
            "codes": {"offset": view.codes.offset, "bytes": view.codes.bytes},
            "scales": {"offset": view.scale_bits.offset, "bytes": view.scale_bits.bytes},
        },
        "case": case, "readback_chunk_bytes": CHUNK_BYTES,
        "gate": "all live BF16 bits equal first current-C8 snapshot; any mismatch rejects",
        "independent_arithmetic_qualified": false, "timing_claim": false,
        "native_mtp_admitted": false, "model_executable": false,
        "limitations": [
            "current C8 is the differential control, not an independent arithmetic oracle",
            "captured stem operands include caller-labeled frozen and target-hidden fixtures",
            "strict memcheck/synccheck/racecheck and model qualification remain separate parent gates",
            "no model selection, timing, inference, acceptance or quality qualification"
        ],
    }))
}

fn validate_request<'request, 'ctx, 'owner>(
    request: &DeviceInputRequest<'request, 'ctx, 'owner>,
) -> Result<NativeMtpQ8Binding<'request, 'owner>> {
    ensure!(
        matches!(request.tokens, 1 | 5),
        "captured FC pipeline requires T1 or T5"
    );
    ensure!(
        request.context.info().major >= 8,
        "FC pipeline requires SM80+"
    );
    ensure!(
        request.module.belongs_to(request.context)
            && request.resident.belongs_to(request.context)
            && request.input.belongs_to(request.context),
        "captured FC owners belong to a different CUDA context"
    );
    ensure!(
        request.view == &request.resident.views().fc,
        "captured FC view differs from saved complete FC view"
    );
    let binding = request.resident.q8(request.view)?;
    pipeline_resident::validate_binding(&binding)?;
    let extent = request
        .tokens
        .checked_mul(K)
        .and_then(|count| count.checked_mul(2))
        .context("captured FC input extent overflow")?;
    ensure!(
        request.input.len() == extent && request.input.pointer().is_multiple_of(16),
        "captured FC device input extent or alignment mismatch"
    );
    Ok(binding)
}
