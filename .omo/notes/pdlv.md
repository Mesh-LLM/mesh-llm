# PDL on the target verify forward (`MESH_SPECIALIZE_PDL=verify`), 2026-10-30

Base: HEAD `e8d8d08e57`, then `.omo/notes/pdl2.patch` (draft PDL fixed plus wide-norm
instrumentation), then `.omo/notes/pdlv.patch` (this work, 26 files). The combined diff
from HEAD is `.omo/notes/pdlv-combined-from-head.patch`. Under `off` and `draft`,
semantics are byte-identical to pdl2: same `permits`, same draft entry list, and the
same `validate_ptx` coverage for `draft`. The verify list is checked only when `verify`
or `all` can select it. A fix to pdl2 therefore merges underneath unchanged.
Applying: `git apply --check pdlv-combined-from-head.patch` passes on a clean HEAD archive.
pdl2.patch's `asm-inventory.md` hunk conflicts with HEAD, because every patch prepends a
top section. Hand-merge it at the top, and `pdlv.patch` then applies on top as-is. In
any other stacking, hand-merge pdlv's verify section above pdl2's draft section.
Class: EXACT candidate. No GPU work was run by this helper.

Earlier attempt: no `RT/helper-pdlv*` or `.omo/notes/pdlv*` existed. A first build on
`6aec9da837` passed every gate (results below, archived at
`RT/tmp/helper-pdlv-gates-6aec9da837`). It was then rebased onto `e8d8d08e57` + pdl2. The
only conflict was `kv_fp8_verify_v2.rs`, where `dispatch` became generic. I re-applied it
there and added the new default `fp8_kv_verify_vector_kernel[_position]` entries
(040104b47b).

## What it does

- Selector `MESH_SPECIALIZE_PDL=off|draft|verify|all`, process-fixed, default `off`.
  - `verify`: `StreamForward::execute` holds a `PdlVerifyScope` guard for every
    `Head::EveryRow` forward (2..5-row target verify, eager or recorded). While it is
    held, `ActiveStream::launch_shared_pdl` launches any entry in
    `kernels::pdl::VERIFY_ENTRIES` with `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION=1`.
    That covers both eager verify launches and the verify-graph capture, where each
    captured node gets a programmatic edge. Replay reuses whatever the capture recorded.
    Decode graph, prefill, draft and teacher forwards are untouched under `verify`.
  - `all` = `draft` + `verify`, plus pdl2's existing behavior for audited draft entries in
    other captures.
- The scope is a `Cell<bool>` on the forward's owned `Stream`, with RAII restore. The
  default-stream `Function::launch` and `launch_on_stream` paths never see it.
- Module load under `verify|all` rejects stale PTX in which any verify entry lacks either
  instruction. The cc >= 9.0 and driver >= 12.3 checks are pdl2's.
- Device side: each verify entry's first statement is `griddepcontrol.wait` and its last
  is `griddepcontrol.launch_dependents`. Nothing touches global memory before the wait
  (checked on PTX), and no global store follows a trigger on any path. Because the wait
  returns only after every predecessor grid has completed and flushed, the memory each
  kernel sees is identical. Arithmetic is EXACT by construction. Weight prefetch before
  the wait was deliberately not attempted for the verify GEMVs (a possible follow-up).

## NInfer citation (`/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, head 2c94555b8a)

- `src/core/pdl.cuh:20-43`: `pdl::launch_dependent` sets
  `cudaLaunchAttributeProgrammaticStreamSerialization` on `cudaLaunchKernelEx`.
  `trigger_dependents()` maps to `cudaTriggerProgrammaticLaunchCompletion`
  (`griddepcontrol.launch_dependents`) and `wait_for_dependencies()` to
  `cudaGridDependencySynchronize` (`griddepcontrol.wait`).
- Users (`grep -rn 'launch_dependent(\|wait_for_dependencies()\|trigger_dependents()' src`,
  30 sites): only the Q4/Q5/Q8 SIMT and GEMV kernels (`ops/linear/kernels/q{4,5,8}/*`)
  and MoE routing and grouped SwiGLU (`ops/moe/kernels/cuda/{routing/route.cu,groupwise_int/token_swiglu.cu}`).
  The programmatic launches are Q5-then-Q4 producer/consumer pairs in the Q4/Q5 GDN
  input convolution (`ops/linear_attention/gated_delta_net/input_conv/q4_q5/convolution.cu:160-191`,
  `projection_independent.cu:146-160`) and `ops/linear/split/q4_q5/shapes/n4096_n12288_k5120/small.cu:203-216`.
  There, the dependent (Q4) computes before waiting and joins at exit, because the pair
  writes disjoint rows.
- Not used in NInfer's verify path for this model: the NVFP4 checkpoint's FP8 and NVFP4
  verify projections, norms, GDN recurrence/conv/gating, attention partial/merge, LM
  head and greedy kernels launch with `<<<>>>`. `gdn_control/kernels/mma_launch.cuh:59`
  uses `cudaLaunchKernelEx` only for `cudaLaunchAttributeCooperative`. The
  attribution's NInfer inventory shows no Q4/Q5 GDN-input kernels on this model. Its MTP
  head is a Q4 GEMV, `q4_a16_gemv_kernel<...>`, instantiated with `TriggerPdl=JoinPdl=false`
  outside the GDN split. NInfer's 0.165-0.168 us mean intra-graph node gap is therefore
  achieved without PDL.

## Eligible kernels (40, `kernels::pdl::VERIFY_ENTRIES`)

These are the 24 entries that appear in the profiled verify graphs (graph ids 2/5/8 in
`reattr-head-e7f863fe14-20261030`, about 710 nodes per launch; listed in
`RT/helper-pdlv-gates/verify-graph-nodes.md`), plus their eager or alternate-schedule twins:

| Group | Entries |
| --- | --- |
| Entry/norms | `embedding_norm_bf16_v2`, `fp8_embedding_gather`, `residual_norm_bf16_v2`, `residual_add_bf16` |
| FP8 sliced-K GEMV | `fp8_a16_small_t_w16s1`, `fp8_a16_small_t_w8s2`, `fp8_a16_small_t_w16s1_pair` |
| FP8 SIMT (T2..T4 schedules) | `fp8_a16_simt_{r2v16s_t2,r2v16s_t3,r2v16s_t4,r2v16p_t2,r2v8p_t4,r1v16p_t2,r1v16p_t3,r1v16p_t4}` |
| MLP | `nvfp4_verify_down_add_v2`, `nvfp4_swiglu_small_t_w8s2_ninfer_silu`, `fp8_verify_swiglu_w4s1` |
| GDN | `gdn_qk_norm`, `gdn_verify_conv_v2`, `gdn_recurrent_ninfer_record_v2`, `gdn_norm_gating_ninfer`, `gdn_gated_rms_norm_ninfer` |
| Attention | `attention_qk_prepare[_position]`, `attention_kv_append[_position]`, `attention_kv_append_fp8_hadamard[_position]`, `attention_split_fine_bf16_mma[_position]`, `fp8_kv_verify_v2_kernel[_position]`, `fp8_kv_verify_vector_kernel[_position]`, `fp8_kv_verify_v2_merge`, `attention_gate_bf16` |
| Head | `fp8_a16_head_mma_rows`, `greedy_bf16_tiles`, `greedy_bf16_finish` |

Not eligible, and left as ordinary launches:

- `mtp_round_control`: device round control, one thread.
- The unrecorded GDN recurrence variants, which are not in the default verify graph.
- Anything not in the list. The recorded per-prefix export is `cuMemcpyDtoDAsync`; a
  copy node keeps a full dependency.
- `fp8_embedding_gather`, `residual_add_bf16` and `greedy_bf16_*` are shared with the
  draft list. Their bodies come from pdl2 and are unchanged.

## Eager-launch inventory (the 8,816 per request)

Source: `reattr-head-e7f863fe14-20261030/ours/{bf16,fp8}.sqlite`, same window and role
mapper as the attribution (`RT/helper-pdlv-gates/eager-inventory.{py,md}`). The window
contains 9,213 BF16 and 9,654 FP8 eager kernels, about 108.4 per round. The 8,816 and
9,184 figures in the attribution count eager-to-eager gaps, not kernels. That run had
`MESH_SPECIALIZE_MTP_DRAFT_GRAPH` unset (environment.txt), so the whole MTP draft chain
ran eagerly.

| Role | BF16 calls/round | Kernel ms/round | Entries |
| --- | --- | --- | --- |
| MTP norms / residual / SwiGLU | 28.92 | 0.262 | `embedding_norm_bf16` (13.0/round), `residual_norm_bf16`, `native_mtp_silu_mul_paired`, `residual_add_bf16` |
| MTP embedding / concat / split | 19.94 | 0.049 | `native_mtp_gather_columns`, `fp8_embedding_gather`, `native_mtp_concat_rows` |
| MTP attention preparation/gate | 15.95 | 0.022 | `attention_qk_prepare` x2, `attention_kv_append[_fp8_hadamard]`, `native_mtp_attention_gate` |
| MTP sampling / remap | 7.98 | 0.020 | `greedy_bf16_tiles`, `greedy_bf16_finish` |
| MTP proposal head | 3.99 | 0.866 | `native_mtp_q4_head_gemv` |
| MTP projections FC / QKV / output / gate-up / down | 3.99 each | 0.162 / 0.223 / 0.095 / 0.478 / 0.254 | `native_mtp_q8_*_c4` (c8 for teacher rows) |
| MTP attention partial / merge | 3.99 each | 0.220 / 0.076 | `attention_split_decode_bf16` / `fp8_kv_grouped_mma_decode`, `attention_split_reduce_bf16` |
| Verify input / proposal control | 2.99 | 0.0035 | `native_mtp_proposal_token` |
| GDN accepted-state fold | 0.71 | 0.148 | `gdn_fold_batched_fma` |

Gap attribution for the eager kernels (BF16): 0.0419 ms/round in 8,816 gaps, mean
0.40 us. The FP8 run shows the same pattern.

Could the eager launches move into a graph? Yes, almost all of them already can.
Everything except the fold and the proposal-token handoff is the recursive MTP draft
chain, which `MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on` already captures. pdl2 then adds
programmatic edges inside it. Expected effect:

- The direct saving is at most the 0.042/0.043 ms/round eager gap ledger, against a
  graph-node gap of about 0.19 us instead of 0.40 us, so roughly -0.02 ms/round.
- The CPU side also drops: about 108 `cuLaunchKernel` calls per round become one
  `cuGraphLaunch`.
- The larger item is the boundary gap. 'Verify input / proposal control -> Target
  embedding / entry norm' is 85 gaps at 0.135 ms/round, about 1.6 us each. This is the
  host turnaround between the eager draft tail (`native_mtp_proposal_token`, then the
  proposal readback) and the verify graph launch; the verify graph also uploads 24
  ingress bytes HtoD first. Closing it needs the proposal IDs to stay on device. The
  HostSeedDeviceSuffix chain plus a device-fed verify ingress would remove the DtoH and
  HtoD round trip. Capturing draft and verify in one graph, or using a device-side graph
  launch, would remove most of the 0.135 ms. That is a bigger lever than verify PDL.
- The GDN fold (0.71/round) runs eagerly after acceptance. Fable item #5 (overlap the
  fold with the draft chain on a forked stream) is the matching fix. The FP8 'Target
  sampling / accept -> GDN accepted-state fold' boundary alone is 0.082 ms/round.

Recommendation: qualify `MTP_DRAFT_GRAPH=on` + `PDL=draft` (pdl2) as the stack default
first, then remove the proposal readback before the verify launch. Verify PDL is a
second-order gain on top.

## Expected gain from `verify`

- Measured budget: intra-graph node gaps are 0.137 ms/round BF16 and 0.131 FP8, over
  about 710 nodes and 0.193/0.184 us mean. NInfer's are 0.112/0.110 without PDL.
- PDL lets the next grid's CTAs become resident and run up to the wait while the previous
  grid drains. With the wait as the first statement, the gain is launch and residency
  latency only, not prologue overlap. Realistic: -0.02 to -0.05 ms/round on verify (about
  0.1-0.3% of 17 ms), and bounded above by the 0.13 ms gap budget. Tail-wave overlap on
  the large GEMVs (`fp8_a16_head_mma_rows` 757 us, `nvfp4_swiglu` 66 us) is negligible
  relative to their runtime.
- Risk: early residency of a dependent grid takes SM slots during the producer's tail.
  For bandwidth-bound producers this can be neutral-to-negative. The 7 pairs decide.
- Not claimed: no GPU result exists. EXACTness is by construction and must be confirmed
  by ID identity in `pdlv-run.sh`.

## Gate results (Carrack, nightly-2026-09-25, CUDA 13.4, build lock held)

Script `.omo/notes/pdlv-gates.sh` (copy in `pdlv-gate-logs/`), which uses `pdlv-gate-logs/pdl-order.py` and
`resource-compare.py`. Tree `RT/helper-pdlv` = fresh HEAD archive + combined patch. Target
dir `RT/tmp/target-pdlv`. Bundle `RT/helper-pdlv-gates/{xtask,probes.ptx,probes.cubin,SOURCE_REVISION,SHA256SUMS}`.
Local copies of the logs: `.omo/notes/pdlv-gate-logs/`.

First build on 6aec9da837 (pdl.patch base), archived `RT/tmp/helper-pdlv-gates-6aec9da837`:
fmt PASS; test PASS (1841 passed, 0 failed, 1 ignored, including 5 `kernels::pdl` tests);
clippy `-D warnings` PASS; xtask release PASS; PTX PASS; ptxas PASS; HEAD-vs-candidate
resources PASS (310 entries each, no new stack or spill; register changes only
`attention_kv_append_fp8_hadamard` 22->21, `attention_qk_prepare` 30->34,
`attention_qk_prepare_position` 34->38, `fp8_a16_simt_r2v16s_t2` 45->46,
`fp8_embedding_gather` 18->17). The order audit failed on its first run. That was a
checker artifact: LLVM places a shared `trigger; ret` exit block early and branches to
it, so the linear "trigger after last store" test was wrong. The checker now requires
that every trigger falls through, with no branch or global store, to `ret`. Rerun:
PDL_ORDER_PASS, 61 entries.

Final build on e8d8d08e57 + pdl2 + pdlv (`RT/helper-pdlv-gates`, summary line `PDLV_GATES_PASS`):

| Gate | Result |
| --- | --- |
| `just with-lld cargo fmt --all --check` | PASS |
| `just with-lld cargo test -p mesh-specialize --lib` | PASS: 1848 passed, 0 failed, 1 ignored (5 `kernels::pdl` tests) |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS |
| `just with-lld cargo build --release -p xtask` | PASS; xtask sha256 17b4ed4e...bebec |
| PTX (headbundle2.sh rules: sm_120a, build-std core, maxnreg 168/80 rewrites) | PASS; probes.ptx sha256 a2ad3fc3...bf41 |
| `ptxas -arch=sm_120a -v --warn-on-spills` | PASS; probes.cubin sha256 c9d88ec0...95ae |
| ptxas vs HEAD (`resource-compare.py`, same compiler on the unpatched archive) | PASS: 313/313 entries, no new or larger stack/spill (the 10 spilling functions are identical at HEAD); registers: `attention_kv_append_fp8_hadamard` 22->21, `attention_qk_prepare` 30->34, `attention_qk_prepare_position` 34->38, `fp8_a16_simt_r2v16s_t2` 45->46, `fp8_embedding_gather` 18->17 |
| PTX order audit (`pdl-order.py`) | PASS: 65 entries (25 draft + 40 verify) each have a wait and a trigger, every trigger falls through to `ret` with no store or branch, and verify entries do no global access before the wait. The draft exceptions are pdl2's (Q8 weight `cp.async`, Q4 row map/codes) |
| KNOWLEDGE | `findings/pdl-verify-20261030.md` (new); `asm-inventory.md`, a new top section with one row per verify site, above pdl2's draft section |
| `just no-console-print` | not run; blocked by pre-existing archived evidence (see pdl.md) |

`SOURCE_REVISION`: `e8d8d08e57`, plus the combined patch sha256 `0598fe0c...c9f`
(= `.omo/notes/pdlv-combined-from-head.patch`). The patch reproduces the Carrack tree:
`sha256sum -c` passes on all 1,804 crate `.rs`/`.md` files.

## Parent run (`.omo/notes/pdlv-run.sh`)

`EVIDENCE_ROOT=/data/parity4-evidence-20261025/pdlv-<stamp> bash .omo/notes/pdlv-run.sh`.
The script takes a blocking `flock /tmp/mesh-specialize-gpu0.lock` and its default
bundle is `RT/helper-pdlv-gates`.

1. Sanitizer matrix with `PDL=verify`, BF16 and FP8 KV, graph auto and off:
   synccheck (unfiltered) and racecheck, filtered with `--kernel-name kns=` to the verify
   entries. `DECODE_GRAPH` and `VERIFY_GRAPH` follow the case graph. The case is
   `qwen-prefill-boundary-check` 2049 tokens, depth 4, 16 outputs. Verdicts are on
   `ERROR SUMMARY: 0` and `RACECHECK SUMMARY: 0 hazard`, plus the case passing.
2. Seven alternating off/verify pairs per KV mode on the default stack (graphs auto):
   MTP4, pg19-8k, 256 outputs, capacity 40960. Each pair needs identical IDs, rounds and
   per-round acceptance. `summary.json` reports `verify_ms_per_round` and
   `wall_ms_per_round` per run, plus medians.

`bash -n` and shellcheck are clean. Sanitizers serialize kernels, so cross-grid ordering
is evidenced by the pair ID identity, not by racecheck.
