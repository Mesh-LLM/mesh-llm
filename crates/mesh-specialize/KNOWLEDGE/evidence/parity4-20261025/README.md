# Full NInfer parity continuation, 2026-10-25

Status: INCOMPLETE. This directory is the current qualification ledger, not a
claim that historical performance or source similarity establishes parity.
Reference NInfer is pinned to `2c94555b8a74c3feff25df8a50b767c22961e559` on Carrack
GPU0, RTX 5090, using the same Qwen3.8-27B NVFP4 artifact.

Inherited local base is `621842d01c` plus the preserved follow-up working diff.
MTP chunk-head skipping is user-approved and now defaults to `skip`; explicit
`MESH_SPECIALIZE_MTP_PREFILL_CHUNK_HEAD=run` remains the control. FC K64 and
reciprocal quantization remain opt-in because the focused request results were
negative. Their operator checks do not qualify their long-context model quality.

## Completion contract

- Complete exact/operator, hidden/state/cursor, boundary, reuse/fused, rejection,
  EOS/tail and graph/eager proofs for the deployed stack.
- Complete established same-KV NLL, determinism and generation quality gates for
  arithmetic changes, without relaxing tolerances after observing results.
- Corrected 35-cell matched matrix: plain/MTP1/MTP4 for BF16 and FP8, plus fastest;
  input lengths 106/512/2048/8192/32767; seven alternating pairs, capacity 40960,
  2048-row chunks, 256 outputs and concurrency one. Optimized proposal heads must
  be matched in the fastest comparison.
- Source/runtime technique matrix with measured evidence for equal or superior
  alternatives. Dense state or different graph organization is not a defect by
  declaration, but neither establishes scheduler, prefix or sampling parity.
- Affected local checks, complete required sanitizer evidence, atomic verified
  local commits, evidence binding and owned-resource cleanup. No pushes.

The entry points are `run-qualification.sh`, `run-parity.sh` and
`verify-techniques.sh`. Qualification has an implemented, fail-closed 406-row
inventory. The technique evidence checker and matched serial receipt runner are
implemented and have deterministic contract tests. Eight actual producer cells
also reached the collector and correctly remained INCOMPLETE with missing
reference/peak evidence. No qualified raw-token NInfer adapter, complete
qualification bundle, or complete technique bundle exists, so parity remains
incomplete.
See [qualification admission](qualification-runner-contract.md).

## Latest bounded results, 2026-10-26

All 224 canonical boundary cases passed across both KV formats, eager/graph,
fresh/retained/fused placements, and depths one/four. All twenty canonical
failure-cleanup cases also passed. Two BF16 midround-EOS scenarios remain
unmet; subprocess success did not override the missing scenario. Complete
canonical quality, affected-stack safety, and request performance remain open.

The independently committed standalone operators now include canonical GDN
convolution, FP8 projection/residual-add rows, NVFP4 row operators, and BF16/FP8
per-query attention. The new isolated default-off integration passed 1,717
native library tests, check, warning-denying Clippy, and the supported tools
build. Its exact-output real-model application is queued; the integration is
not yet committed or promoted. See `canonical-runtime-integration-checkpoint.md`.

Full-chunk vector draft FC retained 256 target IDs in all eight exploratory
model pairs and passed all three focused strict sanitizers at five shapes.
At 8K its draft prefill fell by about 11 ms, but acceptance changed. BF16
whole-request time improved about 0.34%; FP8 increased from 93 to 94 rounds and
regressed about 0.60%. The candidate stays off. The combined exact shared MLP
trial completed seven pairs per KV with identical IDs and acceptance: median
request-cost ratios were 0.75779 for BF16 and 0.74410 for FP8 against the
canonical control. Independent bootstrap/log-t diagnostics passed with all
pairs retained. The older tool lacks reader/owner-release timestamps, so these
are not final owner-release timing receipts. Combined boundary, quality and
full-stack safety validation remain in progress or queued. Neither result
compares against NInfer or qualifies promotion.

Actual dense/paged target identity, sparse fork/restore after eviction, live
two-owner rotation/cancellation, ordinary prefix hits, optimized sampling oracle,
and seeded stochastic committed-prefix reuse each passed their bounded hardware
scopes. `technique-matrix.md` names their receipts and remaining pressure,
safety, quality, latency, and reference-comparison obligations.

Parallel subagent tracks delivered the source-backed reference-interface blocker,
three scheduler pressure regressions, one inactive exact-current-C8 two-slot
copy-overlap kernel and its checker, and a shared Carrack safety batch. All eleven
scheduler tests passed with clean package check/Clippy; they are committed.
The pipeline passed host/compiler/PTX gates with the ordinary C8 PTX unchanged;
its native integrated gates are running, and actual device qualification remains
unrun. Cargo and GPU work remain serial. The missing four-partition combined
stack racecheck is now queued as one run sharing setup and one GPU lock.
The NInfer user service remains stopped until project cleanup;
its build/configuration and the stopped ComfyUI container are preserved.

## Current bounded integration evidence

The following entries preserve the earlier investigation chronology. Current
bounded status and outstanding gates are summarized above and in the technique
matrix; historical queued or running statements below are not current status.

Local commit `1b0b34a751` adds the independently certified Rust evidence gate and
collector. Its staged tree was separately exported and passed all 20 gate tests
and warning-denying xtask Clippy without unfinished CUDA changes. Numeric fixtures
also passed natively on Carrack. See [statistics certification](statistics-certification.md).
This certifies the reducer only; it does not supply a complete benchmark matrix.

`build-native.sh` builds the owned Carrack source with serial tests and Clippy.
`run-smoke.sh` exercises actual head boundaries and raw timing. First hardware
head receipts passed for FP8/graph-auto fresh 2049 rows and retained/fused 2048
rows, including exact active state/hidden/logits, output IDs, observed cursor
phases and actual head/body launches. Run launched the nonfinal head while Skip
did not; the body entries matched. These two cases do not cover the final matrix.

Plain and MTP4 raw timing operations matched their legacy 16 output IDs at 8192
input tokens. Actual warmup and measured timestamps now share one process origin;
their order was checked from the receipts. Plain warmup emits two IDs and MTP4
warmup emits six. JSON/memory reporting occurs after the measured typed return.
The initial held smoke session hit its monitor deadline after three timing
reports; the process was verified stopped and its lock free before running only
the missing raw MTP4 case, which completed successfully. No sample was invented.

Source review caught and corrected separate failure-evidence defects: executable
reader retirement was incorrectly inferred from stream completion, and impossible
retained warmups could bypass checked capacity admission. `run-failures.sh` and
`head-failure-cases.json` exercise those corrections; their hardware result is
now PASS for all five cases under both policies, including physically impossible
retained capacity, one-below-reservation capacity, forward/export injection and
final-drain injection with the draft graph enabled. Receipts report actual poison,
no retained failed owner, zero remaining executable readers, completed streams
and successful independent recovery.

The real 32767-row FP8/graph-auto fresh case also passed with 256 output tokens.
Both policies produced 17 boundary receipts, 66 speculative rounds, identical
body-entry sequences and output IDs, and matching active state/hidden/logits.
Skip recorded zero head launches at all 15 nonfinal chunks. The separate
`run-head-edges.sh` passed 1 and 4096 rows but failed ordinary/speculative
continuation identity at 2047 and 8192 rows. Run and Skip remain identical in
both failures. Fresh and eager diagnostics reproduce the 2047 failure, and
same-state M=1 versus batched selections match, localizing the investigation to
state after previous accepted-prefix recovery. See
[the retained failure ledger](continuation-divergence.md).
BF16/eager, additional interleaving, EOS and sanitizers remain open.
No broad head, generation-quality or performance-parity claim is made.

The current source investigation identified a missed October 12 default
promotion: the verify fused-GDN parser defaulted on, but its process reader
returned false for an absent environment variable. Native tests now exercise
that actual result path. Explicit on repairs the 2047-row failure, while the
8192-row 256-output failure remains. The off/on/repeat same-KV quality batch
and independent local replay passed all eight gates. The repair is committed
locally as `a90acb853c`, with actual unset/on/off process proof. Affected-stack
memcheck/synccheck/racecheck is now running through `run-head-safety.sh`; no
sanitizer completion is claimed yet.

Current pinned NInfer also fuses T2/T3 GDN projection into a convolution that
retains FP32 projected values within the token window. Our rounded verify
convolution does not implement that technique. A separate default-off candidate
passed ten operator cases and actual MTP1 application, but its two paired trials
showed no gain, so it stays off. A current-pinned T5 GDN projection candidate is
the next isolated source implementation. See
[technique coverage](technique-matrix.md); no inferred or source-only parity is
accepted for that row.

Actual Qwen EOS checks also passed for first-output stop and a mid-round stop
with four consumed-but-unpublished outputs; see [EOS evidence](eos-checkpoint.md).
Affected-stack memcheck and synccheck completed with zero errors. The initial
racecheck was interrupted by an SSH disconnect and has no completion summary.
The smaller real-stack retry also ended on SSH exit 255 without a completion
summary. Both racecheck attempts remain incomplete. Future long held SSH runs
now use keepalives; this is an operational change, not evidence of the cause.

An independent pinned NInfer ordinary/MTP4 HTTP self-consistency run completed:
both returned 256 IDs at prompt count 8192, but their first difference was output
44. This does not waive our own ordinary/MTP identity requirement. A material
contract decision was asked; until answered, the current exact criterion remains.
See [reference observations](reference-self-consistency.md).

## Pinned NInfer receipt and timing facts

Read directly from the pinned Carrack checkout on October 25:

| Source | Verified contract |
| --- | --- |
| `src/serve/request_log.cpp:641-670` | `request_done.result.generated_token_ids` exists; serve adds service-prepare time to prepare, TTFT and total |
| `src/serve/request_log.cpp:227-253` | Request identity and sampling fields exist, but no prompt-token-ID vector or hash |
| `include/ninfer/engine.h:73-78` | Public raw-token `prepare_tokens` and raw artifact `tokenize_text` APIs exist |
| `src/runtime/engine/engine_requests.inl:379-398` | Prefill/decode are accumulated execution-kind duration; TTFT and total include preparation and elapsed submission wall time |
| `src/runtime/engine/engine_requests.inl:399-405` | Session/lane release occurs after total-time assignment |
| `include/ninfer/types.h:702-720` | First accepted-token observation is available in either consumer mode; live timing publication requires streaming |

Generated token IDs are therefore available without retokenizing output text.
Prompt-ID proof still needs an actual receipt or a raw-token baseline adapter.
The old rendered-text/count check is insufficient. No HTTP option named
`return_token_ids` has been established.

Pinned `bench/README.md:122-159` is stale: it describes raw corpus IDs and
`prepare_tokens`, but actual `bench/inference/options.cpp`, `options.h` and
`ninfer_bench.cpp:47-78` accept text prompt/messages and prepare before the
submit/wait timer. Decode prefix reuse defaults on unless overridden, and
`report.cpp:280-292` omits prompt/output ID vectors. That existing binary is
not a raw-ID comparison receipt merely because the documentation says so.

## Baseline checks and environment

Inherited host library tests passed, 993/993. Cross-Linux check and warning-denying
Clippy and workspace formatting passed before new implementation. These are
unit/build evidence, not real-surface parity proof.

Initial Carrack observation: no GPU0 compute application, 31,740 MiB free and
GPU lock available. `ninfer-qwen38.service` and `battlecity-comfy.service` were
inactive; `comfyui-mcp` was off and must remain off per the user's instruction.
The separate service NInfer build is not a benchmark deployment target.

Excluded `stream-control-comparison-20261018` changes are unrelated and must not
be edited, reverted or staged as part of this effort.
