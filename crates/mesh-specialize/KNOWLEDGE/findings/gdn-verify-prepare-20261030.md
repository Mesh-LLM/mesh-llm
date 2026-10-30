# GDN verify preparation fusion, 2026-10-30

`MESH_SPECIALIZE_GDN_VERIFY_PREPARE=on` is a default-off EXACT candidate.
It folds the existing Q/K normalization into `gdn_recurrent_ninfer_record_v2`,
removing 48 normalization launches per verify round. No speedup or GPU
correctness result is claimed by this CPU-only helper. The parent must run
`.omo/notes/gdn-run.sh` against the isolated bundle before using the candidate.

## Attribution correction

The reported 0.8545 versus 0.6425 ms/round is not recurrence alone. The existing
classifier includes our norm/gating projection in the recurrence bucket, but
puts NInfer's equivalent in the control bucket. Both buckets also include fold,
which belongs to accepted-prefix recovery rather than target verify compute.
Using all six corresponding GDN operations gives 0.9003 versus 0.8872 ms/round
for BF16. The useful local target is record plus Q/K preparation, 0.4467 versus
0.3441 ms/round, a 0.1026 ms opportunity. Our convolution is already faster.

Saved graph-node trace windows, nanoseconds, and measured rounds:

| Engine/KV | Start | End | Rounds |
| --- | ---: | ---: | ---: |
| NInfer BF16 | 8217388036 | 9728574903 | 90 |
| Ours BF16 | 74959677754 | 76773584655 | 98 |
| NInfer FP8 | 7324610769 | 8683036836 | 82 |
| Ours FP8 | 62857456415 | 64417107500 | 89 |

The NInfer source is pinned at `2c94555b8a74c3feff25df8a50b767c22961e559`.
Traces are under `/data/parity4-evidence-20261025/`, in
`ninfer-nsys-node-mtp4-8192-20261029/{bf16,fp8}.sqlite` and
`ours-nsys-verify-mtp4-8192-20261029-DxJYXx/{bf16,fp8}.sqlite`.
Use the node traces, not the earlier opaque graph-envelope captures.
The windows are inherited from the audited verify-attribution report; no
GPU commands were run to obtain this attribution.

| Operation | Ours calls/round | Ours BF16 ms/round | NInfer calls/round | NInfer BF16 ms/round |
| --- | ---: | ---: | ---: | ---: |
| Record recurrence | 48 | 0.394560 | 48 | 0.344140 |
| Q/K normalization | 48 | 0.052129 | fused | 0 |
| Norm/gating projection | 48 | 0.171220 | 48 | 0.183298 |
| Projected convolution | 48 | 0.064071 | 48 | 0.131953 |
| Gated output norm | 48 | 0.045768 | 48 | 0.061445 |
| Accepted-prefix fold | 81/98 | 0.172557 | 1 | 0.166410 |

FP8 record plus normalization is 0.437709 versus 0.345577 ms/round.
Exact launch/resource data and full NInfer names are in `.omo/notes/gdn.md`.
These are sums of GPU kernel durations divided by actual round counts, not
uninstrumented wall latency or equal-acceptance comparisons.

## NInfer technique and numerical contract

`replay/rtx5090/record.cu:11-40` launches `[48,1,8]` CTAs of `[32,4,1]`.
`replay/record_io.cuh:135-143` loads a 4x4 FP32 state tile per lane, calls the
ordered recurrent sequence, and does not write persistent state or a pre-state
copy. `kernels/transition.cuh:222-245` loops over valid rows, preloading the next
key before the current query readout. Five verify rows are serial time steps,
not tensor-core chunks. This path has no shared-memory pipeline. The subgroup
prefetch implementation exists separately and is not the kernel in these traces.

NInfer state is `[value_head, value_column, key]`; consecutive lanes load
consecutive four-key vectors. Ours is `[value_head, key, value_column]` and
preserves its existing transposed strided loads. NInfer reads BF16 Q/K/V,
normalizes Q/K in FP32 with a lane-local sum followed by warp reduction and
`rsqrtf`, evaluates `expf(g)`, keeps beta FP32, and scales query readout after
the dot. It records raw BF16 keys/values and FP32 gate/beta for replay. Ours
records normalized FP32 keys, FP32 decay and deltas, writes a pre-state copy,
and publishes the speculative final state. Changing those state/record
semantics is a separate recovery-contract change, not a safe local deletion.

The candidate adopts fusion, but retains our arithmetic: square with `mul.rn`,
the original halving reduction tree, `sqrt.rn`, `div.rn`, query scaling before
readout, BF16 beta, existing decay, ordered FMA transition and readout. Four
consecutive keys per lane reproduce strides 64/32/16/8/4 with butterfly
shuffles, then strides 2/1 within lane zero; its sum is broadcast. The original
stride-128 add of zero is retained. No reassociation or approximate reciprocal
is introduced. State, pre-state, delta, key and decay record layouts stay fixed.

## Admission and checks

The selector is process-fixed, rejects unknown values, and requires the existing
v2 path. Runtime admission is recorded Fused mode, width 128, rows 2..5, and no
recovery capture. Other paths retain the old normalization and recurrence.
`gdn_verify_prepare` in execution reports records requested status, actual host
enqueue selections, and the resolved candidate name. Counts include graph
capture but are not replay launch counts.

`gdn-verify-v2-check` now includes five `record_prepare` cases at rows 1..5.
It checks every state/output/record byte against the old recurrence fed by
`gdn_qk_norm`, retains poisoned guards, and checks the candidate against the
existing independent `gdn_recurrent_reference::run(WideF64)` with the established
state absolute tolerance `1e-5` and unrounded-output tolerance `1e-4`. GPU checks
remain unrun here because GPU0 is explicitly reserved for the parent.

## Rejected alternative

The previous seven-stage GDN port is `fp8_a16_gdn_t16_w4s7`, an input projection,
not a recurrence. The October 29 kernel-gap trial measured 1.15-1.86x slower
over T5/K5120 shapes despite passing operator checks. Its 86,016-byte shared
pipeline and W4 tiling did not beat the existing W16 schedule. The related
W4/S1/T16 projection measured 0.98-1.63x and was also not a general win. Neither
is changed or repeated here. The current candidate has no staged weight
pipeline or matrix projection changes.

## Limits

Fusion repeats normalization across state CTAs and can lose despite saving a
launch and intermediate traffic. Timing is therefore an open hypothesis.
The parent runner requires exact IDs and round counts for every alternating
off/on pair, seven pairs at each KV dtype, and records verify and wall ms/round.
No default promotion, sanitizer result, NLL result, or recurrence-gap closure
is established by compilation alone.

## CPU gate receipt

Fresh HEAD `40bf99b2637bb995298ed74c6b89afc9c837f71f` plus this patch passed
host fmt, changed-device fmt, 1,829 lib tests with one pre-existing ignored
test, check, mesh-specialize/xtask Clippy with `-D warnings`, release xtask,
SM120a PTX, and ptxas. The candidate uses 64 registers, zero stack/spill and
zero barriers; the original uses 56 registers. Seven existing device warnings
remain outside the edited sources. Full-device formatting has existing drift;
only changed device files were required clean. Logs and final bundle live at
`RT/helper-gdn-gates/`, copied locally to `.omo/notes/gdn-gate-logs/`.
The final bundle preserves `inputs/headbundle2.sh`'s three register caps.

The patch applies cleanly to HEAD and to HEAD plus `vattn`, `mtpfc`, and
`mtpdec` patches. GPU operator, exact state bytes, sanitizers, paired timing,
and NLL are not claimed; GPU0 was off limits to this helper.

## Result: rejected, 2026-10-30

GPU A/B (Carrack GPU0, MTP4 pg19-8k, 256 outputs, 7 alternating pairs per KV, bundle 40bf99b263 +
candidate; `/data/parity4-evidence-20261025/gdn-20261030/summary.json`): generated IDs and rounds
identical, but verify ms/round on/off 1.0025 BF16 (6/7 pairs 1.0021-1.0041, one 1.0877 outlier) and
1.0027 FP8 (all 7 in 1.0023-1.0033); wall 1.0023 both. Removing the 48 normalization launches did not
pay for the longer fused recurrence. Rejected; the candidate source was never committed and is archived
outside the tree. This finding and the attribution correction above are kept as negative evidence.
