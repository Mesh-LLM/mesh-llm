# Selective session-state zeroing, 2026-10-23

Status: implemented, GPU qualification pending. Lane f5-selective-zero, base
1b7948d4c. NInfer reference: 64d10fbf. Local host: macOS arm64, Apple M4 Max;
no CUDA GPU. GPU, driver, clocks and timings: not measured in this lane.

## Contract and region audit

MESH_SPECIALIZE_SESSION_ZERO accepts host, device and selective. Unset remains
host. Host still uploads zeroes over the entire allocation in 1 MiB chunks;
device still calls cuMemsetD8_v2 over the entire allocation and synchronizes.
Selective uses that same device memset and synchronization on non-KV regions
only. No kernel arithmetic, launch dimensions or cursor semantics change.
Class EXACT, subject to the unrun GPU checks below.

The target schedule contains 48 GDN layers and 16 full-attention layers:

- layers.NN.gdn.history, NN % 4 != 3: 61,440 bytes per layer, the three
  BF16 convolution-history rows. Causal convolution reads history before
  replacing it. All 48 regions must start at zero.
- layers.NN.gdn.recurrent: 3,145,728 bytes per GDN layer, FP32 recurrence.
  Recurrence consumes the previous state on the first token. All 48 regions
  must start at zero.
- layers.NN.attention.k/v: BF16 rows or FP8 codes. Append writes each new
  row before attention reads it. These regions need no initial zero.
- FP8 attention.k_scale/v_scale and k_status/v_status: encode writes the
  scales and status for each new row; readers inspect only the live prefix
  or the newly appended rows. These also need no initial zero.
- mtp.attention.k/v: the native draft has only these BF16 KV planes. It has
  no recurrence in this arena, so selective construction clears zero bytes.
- Alignment padding is not read. Unknown non-KV regions remain zeroed, so
  adding a control or accumulator does not silently opt it out of initialization.

The target clears 153,944,064 bytes in 96 ranges, independent of KV capacity
and dtype. The measured whole-arena sizes were 643,850,496 target bytes and
160,962,816 draft bytes; those historical sizes are context, not newly measured
layout totals. No zero fill is removed from temporary/forward arenas or separate
controls such as graph positions, greedy selection, draft chains or scratch.

Source ownership and read-before-write evidence:

- src/packages/qwen3_8_27b/schedule.rs, append_layer_state, enumerates target
  state. cuda/resident_mtp.rs, mtp_state_layout, enumerates draft state.
- cuda/stream_forward/layers.rs, gdn, passes initial history and recurrence
  to convolution and recurrence. kernels/nvptx/causal_conv4.rs reads the
  history prefix before producing next_history.
- cuda/stream_forward/layers.rs, attention, enqueues append before attend.
  kernels/nvptx/causal_attention.rs:197-272 writes only the appended rows;
  :394-400 bounds reads by past + row + 1, not capacity.
- cuda/stream_forward/kv_fp8.rs, kv_fp8_store, encodes new rows first and
  decodes only [0, past + rows). check_encode_status reads only the appended
  range. Direct readers use the same past/rows bounds.
- cuda/resident_native_mtp_forward/execution/wide_kv.rs writes draft K/V
  before committing the cursor. Final-row and decode forwards append before
  attending. A failed transaction poisons the cursor instead of exposing rows.
- mtp_session_reuse::reset_regions already clears precisely the same 96 GDN
  regions on the target and none on the draft. That selection is unchanged;
  selective mode uses device memset when the existing reset runs.

NInfer clears only controls at startup in
N:models/qwen3_5/program/program_impl.cpp:222-230, with targeted page clears in
N:core/paged_kv_cache.cpp:646-668 and state-image clears in
N:core/state_image.cpp:21-26. This change adopts targeted initialization, not
NInfer's asynchronous stream lifecycle. Our completion boundary stays synchronous.

## Qualification commands

Run on Carrack with an existing native model artifact and SM120a PTX:

```sh
xtask specialize session-zero-check --ptx "$PTX" --device 0 --output zero-bytes.json
MESH_SPECIALIZE_SESSION_ZERO=selective MESH_SPECIALIZE_KV_DTYPE=bf16 \
  xtask specialize session-zero-model-check --artifact "$ARTIFACT" \
  --ptx "$PTX" --device 0 --output zero-model-bf16.json
MESH_SPECIALIZE_SESSION_ZERO=selective MESH_SPECIALIZE_KV_DTYPE=fp8 \
  xtask specialize session-zero-model-check --artifact "$ARTIFACT" \
  --ptx "$PTX" --device 0 --output zero-model-fp8.json
```

The byte check retains the existing full host/device trials. New cases poison
actual BF16/FP8 target layouts and the draft layout with 0xAB, apply selective
initialization, and verify every byte against an independent expected image:
GDN history/recurrence zero, all KV and padding still poison. Whole-arena zeroing
cannot pass. The full-model check loads the real target and native draft weights,
then tests 1/17/65-row prefill and three one-token decode steps with both 0xAB
and 0xFF poison. Capacity 128 leaves an unexposed poisoned suffix in every case.
0xFF is NaN poison for BF16 and FP8 codes, making masked/unbounded reads visible.
Each trial also resets the existing sessions for a second three-token request.

The independent control is the unchanged full host-zero path with identical
execution, weights, inputs and process-fixed arithmetic. Candidates use the
same selective initializer as construction. Full target last-row logits,
all target hidden rows, native draft logits/hidden, selected tokens, cursors,
all recurrence and every live KV/scale/status byte must match bit for bit.
Draft prefill uses the existing window KV-only path followed by final-row
attention; decode uses real native draft forwards. Unexposed KV suffixes are
intentionally different and excluded from state equality. JSON all_passed is
false on any comparison failure; the CLI retains it and returns a failure.

Local validation is recorded in the lane handoff. GPU checks and sanitizers
are not run here. Run both checks under compute-sanitizer before qualification.
The older residency diagnostic verifies the whole arena is zero and is not
compatible with selective mode; it remains a host/device diagnostic. Likewise,
legacy whole-capacity state hashes should not compare unwritten KV suffixes
across selective sessions.

## Expected performance and limits

Benchmark qwen-model-bench with MESH_SPECIALIZE_SESSION_ZERO=selective versus
host/device in fresh processes. Use MESH_SPECIALIZE_MTP_SESSION_REUSE=off to
expose allocation initialization cost, then repeat with reuse on. Expect lower
session-construction/full-request time, not faster kernel arithmetic. There are
96 small device clears instead of one whole-arena clear, so the savings versus
device mode need measurement. No speedup or token-equality GPU claim is made.
No PTX or assembly changes, so register count and shared memory are unchanged.
