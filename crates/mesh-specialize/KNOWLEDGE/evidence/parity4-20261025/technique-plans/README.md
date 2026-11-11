# Technique oracle plans

One predeclared plan per technique row, in the `ninfer-technique-oracle-plan-v1`
schema read by `xtask specialize technique-oracle-gen`
(`tools/xtask/src/specialize/parity_contract/technique_oracle.rs`). The plans
fix each check's comparison domain, procedure, `error_bound` and direction
before any GPU run. `technique-oracle-gen` copies `checks` verbatim into the
oracle, hashes the `implementation` sources and the C2 parity inputs, and
checks that every `runs` pointer resolves in the raw reports.

Source plan: the C3 harness design (`c3-harness.md`, wave c1c4-cpu-w1). Every
`implementation` entry was checked against the source at authoring time: the
file exists and defines the named symbol (`fn`, `struct`, `enum`, `const`, or
`extern "ptx-kernel" fn`). Where the harness gave an unverified kernel entry
name, the plan binds the real `#[no_mangle]` entry instead, for example
`native_mtp_q8_fc_mma` rather than `native_mtp_q8_fc_r64t128_mma`.

## Conventions

- `runs.ours` and `runs.ninfer` point at the top-level envelope keys
  `/process_id`, `/completed`, `/exit_code`, `/dispatch_count`, and
  `/observed_cases`. These keys come from the probe envelope
  (`probe.rs` `add_run_envelope`), `request_sequence.rs`, the
  `ninfer-op-probe-v1` report, and the adapter report.
- A raw report is assembled on the CPU before `technique-oracle-gen` runs. It
  is the primary producer's JSON, unchanged at the top level. Secondary
  producer outputs are copied under `/sidecars/<name>`, and numeric twins of
  boolean or string facts go under `/derived/<name>`, because the reducer only
  compares numbers. `/semantic_unit_cost` is `1`, the cost the contract allows
  for semantic checks.
- Bounds: exact (`0`) for identity and semantic checks. Quality checks use
  `0.001` on a one-sided NLL excess twin, from the +0.1% ceiling in
  `run-qualification.sh:602-604`. Acceptance checks use 2 tokens over 256
  outputs, as c3-harness rows 8 and 14 predeclare. Numeric operator tolerances
  are applied inside the producer and reported as a mismatch count with bound
  0. The sources are `mma_check.rs:75` (exact BF16),
  `prefill_residual_norm_trial.rs:281` (bitwise), and
  `bench/sampling.rs:95` (1e-12).

## blocked_on

Each plan file has only the five fields `technique_oracle.rs` accepts
(`schema`, `row`, `implementation`, `runs`, `checks`). `Plan` is
`deny_unknown_fields`, so a top-level `blocked_on` key would make
`technique-oracle-gen` reject the plan. Blocked checks are instead:

1. kept in the plan with their domain, procedure, bound and planned case
   described in `procedure`;
2. given `incomplete_reason` beginning `blocked_on N2:` or `blocked_on N5:`,
   with `cases: []`, which is the shape `technique_runtime.rs` `compare()`
   accepts for an incomplete check. The row's runtime result is then
   `incomplete`, never a pass;
3. listed per row in `blocked-on.json` and in the table below.

When N2 (the adapter extension) or N5 (the op-identity driver) exists, the
planned case goes into `cases` and the `incomplete_reason` comes out, in a
commit made before that GPU run.

## Rows

| Row id | Mechanism | Required checks | Ours raw producer | NInfer raw producer | blocked_on |
| --- | --- | --- | --- | --- | --- |
| `draft-fc` | Draft FC | operator, resources, throughput | native-mtp-q8-fc-mma-check probe (N1 envelope; FC timer to add) | ninfer-op-probe over ninfer_linear_bench Q8 5120x10240; cuobjdump sidecar; C2 adapter IDs | none |
| `prompt-attention` | Prompt attention | numerics, long-quality, safety, throughput | kv-fp8-prompt-mma-v3-check / attention-prompt-tiled-check probes; quality comparison JSON; sanitizer rows | ninfer-op-probe over ninfer_causal_softmax_attention_bench; pinned ninfer-perplexity reports | none |
| `quantization` | Quantization | operator, long-quality, throughput | prefill-fused-quant-check probe; nsys prefill-attribution.py sidecar; quality comparison JSON | ninfer-op-probe over ninfer_fp8/nvfp4_linear_add_bench (A8/A4); C2 adapter IDs; pinned perplexity | none |
| `prefill-normalization` | Prefill normalization | operator, resources, throughput | prefill-residual-norm-check probe (timer to add) | ninfer-op-probe over ninfer_rmsnorm_bench; cuobjdump sidecar; C2 adapter IDs | none |
| `gdn-normalization-gating` | GDN normalization/gating | default-selection, long-quality, continuation, safety | qwen-model-bench execution report; boundary receipts; stack-sanitizer rows; quality JSON | adapter report (MTP4 + MTP0 sidecar); ninfer-op-probe over ninfer_gdn_control_bench under compute-sanitizer; pinned perplexity | none |
| `gdn-convolution-precision` | GDN convolution precision | operator, t2-t3-application, long-quality, safety, throughput | canonical-gdn-conv-check / gdn-verify-v2-check probes; verify-attribution.py sidecar; sanitizer rows | ninfer-op-probe over ninfer_causal_conv1d_silu_bench; adapter nsys attribution; pinned perplexity | none |
| `gdn-recurrence-recovery` | GDN recurrence/recovery | ordinary-speculative-identity, verify-fold-teacher, failure-cleanup | boundary and failure case JSONs (qwen-prefill-boundary-check) | adapter report (MTP4 + MTP0 sidecar); N2 `--fail-at capacity` sidecar | none |
| `verify-projections` | Verify projections | pinned-shapes, resources, numerics, throughput | qwen-model-bench MTP4 raw with verify_schedule report; verify timers; resources sidecar | ninfer-op-probe over ninfer_nvfp4_linear_add/swiglu_bench --policy a16; cuobjdump sidecar; C2 adapter acceptance | none |
| `graph-device-control` | Graph/device control | graph-eager, rejection, eos, interleaving, safety | boundary/eos/interleaving rows; rejection witnesses; stack-sanitizer rows | adapter report (--stop eos, --sequence); N2 `--cuda-graph false` sidecar; adapter under compute-sanitizer | none |
| `session-initialization-reuse` | Session initialization/reuse | fresh-poison, retained-fused, capacity, failure-cleanup, interleaving, safety | boundary fresh/retained rows; session-zero-check; C2 raw | adapter report (cold/warm processes, --allow-prefix-reuse); N2 `--fail-at capacity` sidecar | none |
| `scheduler-executor` | Scheduler/executor | lifecycle, cancellation, fairness, admission, drain | qwen-request-sequence report | adapter --sequence report; N2 `--max-concurrency 1 --snapshots true` for admission; N3 `--observe-prefill-schedule`, `--drain-probe wait` sidecars | none |
| `context-cache-ownership` | Context/cache ownership | memory, lifetime, replay-ownership, throughput | C2 raw + peak-memory.json sidecar; paged graph observation | C2 adapter report + peak-memory.json sidecar; N2 `--cuda-graph true/false` pair for replay-ownership; N3 `--lifetime-probe` sidecar | none |
| `prefix-reuse` | Prefix reuse | identity-bound-restore, suffix-continuation, eviction, in-flight-retirement | qwen-request-sequence report | adapter --sequence --allow-prefix-reuse true report; N2 `--host-cache-bytes 0` [P,Q,P] for eviction; N3 `--retire-prefix-probe retire/control` sidecars | none |
| `sampling` | Sampling | seeded-filtering-penalties, determinism, target-distribution, speculative-acceptance | qwen-model-bench with MESH_SPECIALIZE_SAMPLING(_CHECK) | adapter report (two processes); N2 sampling overrides; N5 driver for target-distribution | N5: target-distribution |
| `benchmark-semantics` | Benchmark semantics | raw-input-ids, call-return, capacity, matched-head, kernel-attribution | C2 ours raw.json; nsys prefill-attribution.py sidecar | C2 adapter-report.json; adapter nsys attribution | none |

## N2 adapter flags (2026-11-07)

The development-only N2 adapter flags (`ninfer-adapter/ninfer_parity_adapter.cpp`;
`KNOWLEDGE/findings/ninfer-adapter-n2-20261107.md`) unblocked seven checks:
gdn-recurrence-recovery/failure-cleanup, session-initialization-reuse/failure-cleanup,
graph-device-control/graph-eager, scheduler-executor/admission,
context-cache-ownership/replay-ownership, prefix-reuse/eviction, and
sampling/seeded-filtering-penalties. Each now has `cases` and its `procedure` names the
NInfer invocation, the derives, and the fail-closed assembly preconditions. Bounds and
expected values are unchanged. GPU smoke roots on Carrack:
`ninfer-adapter-n2-smoke-galaxy-20261107-v1` (baseline, graph-off, fail-capacity) and
`ninfer-adapter-n2-smoke-galaxy-20261107-v2` (concurrent sequence with sampling overrides).
`--host-cache-bytes` has no smoke yet.

Five checks stayed incomplete after N2. Their `incomplete_reason` began `blocked_on
ninfer-public-api:` when N2 existed but the pinned public API had no hook for the
predeclared observation (fairness, drain, lifetime, in-flight-retirement), or `blocked_on
N5:` (target-distribution). Partial witnesses (the `final` snapshot for lifetime, the
cancellation snapshots for drain) were not substituted, because they would change the
predeclared domain.

## N3 adapter probes (2026-11-08)

The development-only N3 adapter probes (`ninfer-adapter/ninfer_parity_adapter_n3.inc`)
use NInfer internals and must be removed before ship. They unblocked
scheduler-executor/fairness, scheduler-executor/drain, context-cache-ownership/lifetime and
prefix-reuse/in-flight-retirement. GPU smoke: `ninfer-adapter-n3-smoke-galaxy-20261108-v1`
on Carrack. Each check now has `cases` and no `incomplete_reason`. Bounds, directions and
expected values are unchanged. Where the closed derive grammar could not build a planned
twin, the `procedure` names the substitute: lifetime is split into two cases, drain moves
`exit_code == 0` into a precondition, and fairness reads the numeric rotation array
directly. `ninfer-n3-raw-assembly.md` gives the exact assembly commands and preconditions.
Drain keeps the user's "accept equivalence" scope: NInfer's drain is deferred until the
last handle is released. Only sampling/target-distribution is still
blocked (`blocked-on.json`).

## Raw assembly (2026-11-07)

`xtask specialize technique-raw-assemble --primary JSON [--sidecar NAME=JSON]...
[--derive NAME=EXPR]... --output NEW_JSON` builds one side's raw report on the
CPU (`tools/xtask/src/specialize/parity_contract/technique_raw.rs`). It copies
the primary JSON unchanged at the top level, inserts each sidecar file's parsed
JSON at `/sidecars/NAME`, sets `/semantic_unit_cost` to `1` when the primary
lacks it, and writes each derived twin to `/derived/NAME`; a NAME may contain
`/`, as in `selected_rows/0`. EXPR is a closed grammar over RFC 6901 pointers
into the document assembled so far, so a pointer may name `/sidecars/...`:
`count_ne(A,B)` counts the differing positions of two equal-length arrays,
`bool(P)` maps true to 1 and false to 0, `eq(A,B)` is 1 when the two values are
equal JSON and 0 otherwise, `len(P)` is the length of an array, object, or string, and
`num(P)` copies a number. The command fails on an unknown function, a missing
pointer, a type mismatch, a duplicate NAME, a primary that already has
`/sidecars`, `/derived` or `/assembly`, or an existing output path. It records
`/assembly` as `{"primary_sha256", "sidecars": {NAME: sha256}, "derive": {NAME:
EXPR}}`, so the raw hash `technique-oracle-gen` takes binds every input.
