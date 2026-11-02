# Current default identity: prerequisite and next diagnostic

Source-only conclusion: current default C1 PASS is unverified, not established
impossible. Historical default arithmetic failed the literal 2047 BF16 eager
case; canonical multirow arithmetic repaired that older bundle. No evidence read
here identifies one responsible kernel or proves the same failure persists in
frozen d712. Do not waive equality. If d712 reproduces the mismatch, active C1
requires an arithmetic/state repair of the default path, not a row-builder
exception. Canonical-on is a different candidate and cannot certify default-off.

## Check and dispatch locations

Paths below are relative to `crates/mesh-specialize/src/kernels/`.

- `cuda/stream_forward/prefill_boundary_check/execution.rs:198-224`: fork the
  prefilled target, produce ordinary reference tokens, then run real speculative
  continuation; serialize both vectors, acceptance, rounds, and states.
- `cuda/stream_forward/prefill_boundary_check/compare.rs:551-608`: compare Run
  and Skip boundaries and complete states, then require ordinary == speculative
  in BOTH trials and matching speculative vectors at lines 586-593. This
  returns before acceptance/cursor checks, `validate_rounds` (611 onward), and
  final target/draft equality. Equal Run/Skip speculative tokens alone do not
  satisfy C1 or prove the checks after that early return.
- `canonical_target.rs:102-133`: absent/off is false, only on enables it;
  selection is process-fixed via OnceLock. Applies only to actual verify role
  with 2..5 rows, not prefill or singleton ordinary forward.
- `cuda/stream_forward.rs:595-599` sets `Enqueue.canonical` from that role.
  `cuda/stream_forward/canonical_target.rs:31-107` validates ordinary policies
  and resolves token-row FP8 projection/static residual-add, ordinary A16
  NVFP4 SwiGLU/down, and canonical GDN convolution handles. These are a package
  of changes, not a one-kernel causal attribution.
- `cuda/stream_forward/ops.rs:465-480`: canonical projection precedes default
  verify FP8, sliced-prefill, and ordinary A16 projection choices.
  `cuda/stream_forward/layers.rs:181-182` selects canonical convolution.
  `cuda/stream_forward/split_attention/canonical.rs:7-20` resolves per-query
  ordinary-v2 BF16 attention when canonical is enabled and BF16 KV selected.
  These explain why serial M1 and multirow verify can have different reduction,
  quantization, persisted-history, or attention partition arithmetic by default.
  Source alone does not locate the first failing intermediate in d712.
- `cuda/stream_forward/attention_projections.rs:12-28,40-45`: the attention
  sliced-prefill candidate defaults OFF and admits only 9..11 rows with
  noncanonical dispatch. It does not directly select the 2..5-row verify path.
  Turning that selector on is not an evidence-backed repair for this 2047 case.

`qualification-runner-contract.md:216` records six/eight old BF16 eager fresh
cases passed, with both 2047 depth variants failing at output 14. The retained
`canonical-target-boundary-identity.json` names old xtask SHA
`5ffff1947e766450d5d5c9d5972366aefff00ada7e9cedeb905aaea7e3cf0104`,
default mismatch at outputs 14/15 under both head policies, and canonical-on
seven-length success. These are historical summaries, not fresh d712 receipts.
`canonical-target-checkpoint.md` describes broader historical canonical passes
and significant cost; neither is a default promotion or current identity proof.

The historical `.omo/notes/quality-rows-build.py:311` accepts exactly this error
via IDENTITY_ONLY; `.omo/notes/quality-rows.md` explicitly admits skipped
per-round validation. Do not use that exporter to satisfy active C1.

## Existing diagnostic and one minimal next command

`cuda/stream_forward/prefill_boundary_check/mod.rs:40-60` accepts
`MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on` plus optional inclusive
FROM_ROUND/THROUGH_ROUND. `speculation/decode.rs:565-635,667-680` forks the SAME
pre-verify target, serially forwards the identical pending/proposal inputs,
records serial/batched IDs and top-two logits, compares full target state, then
compares accepted-prefix state after fold/teacher. This separates verify-local
numerics from accumulated state drift without bypassing native verdicts.
Existing `run-verify-diagnostic.sh` demonstrates the supported flags, but is
hardcoded FP8/pg19 and is not the BF16/wiki reproduction command.

Parent executes only after its normal read-only host precheck and serial GPU
approval. This command creates a new diagnostic directory and keeps the actual
exit, including failure. It does not invoke any row exporter:

```bash
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
B=$RT/attention-bundle-d712954489
D=$RT/evidence/current-default-identity-2047-d712
mkdir "$D" || exit
jq -n '[{prompt_tokens:2047,chunk_rows:2048,capacity:40960,output_tokens:16,
  path:"fresh",depth:4,graph:"off",kv:"bf16",stop_tokens:[],failure:"none"}]' > "$D/case.json"
sha256sum "$B/xtask" "$B/probes.ptx" \
  /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer "$RT/inputs/wiki-32k.txt" \
  "$D/case.json" > "$D/inputs.sha256"
(
  exec 9>/tmp/mesh-specialize-gpu0.lock
  flock -w "${GPU_LOCK_WAIT:-0}" 9 || exit
  env -i PATH=/usr/bin:/bin:/opt/cuda/bin HOME="$HOME" TMPDIR="$D" \
    CUDA_CACHE_PATH="$D/cuda" CUDA_VISIBLE_DEVICES=0 \
    MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 \
    MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_DECODE_GRAPH=off \
    MESH_SPECIALIZE_VERIFY_GRAPH=off MESH_SPECIALIZE_CANONICAL_TARGET=off \
    MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on \
    timeout --kill-after=15s 1800 "$B/xtask" specialize qwen-prefill-boundary-check \
      --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
      --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$B/probes.ptx" --device 0 \
      --cases "$D/case.json" --output "$D/native"
) > "$D/run.log" 2>&1
rc=$?; printf '%s\n' "$rc" > "$D/exit-code.txt"
```

Inspect the actual native error, both token vectors, and verify_comparisons at
the first mismatch. If it passes, only this case is established; the remaining
literal C1 matrix is still needed. If it fails with differing same-state
serial/batched IDs, diagnose the default verify arithmetic first. If those IDs
agree but accepted-prefix states diverge, investigate state/fold precision using
the recorded mismatch. Do not infer a particular kernel fix from the historical
combined canonical result. No command above was executed during this task.
