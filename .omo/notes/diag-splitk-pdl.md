# Diagnosis: split-K non-finite logit and PDL exact-fp8 failure (2026-10-31)

Base for both fixes: HEAD `6aec9da837`. No GPU work was run by the helper. All file:line
references are to HEAD unless marked "(patched)".

## 1. Split-K (`MESH_SPECIALIZE_FP8_PREFILL_SPLITK=on`): non-finite logit at 0

### Evidence read

- `/data/parity4-evidence-20261025/splitk2-20261030/`:
  - The bundle `helper-splitk2-gates` verified (`bundle-verify.txt`). Its SOURCE_REVISION is
    `e7f863fe14 + splitk.patch acde561a...`.
  - The operator check passed (`operator.json`: 8 cases, exact and dense, rows
    1/2047/2048/2049, nonfinite 0, guards intact, repeat-identical). `tail-operator.json`
    passed.
  - `bf16-8192-pair0-0-off.json` completed with IDs `[8160,369]`, 0.599 s prefill. Its report
    shows `fp8_prefill_splitk.enabled=false`.
  - `bf16-8192-pair0-1-on.json` failed: `completed:false`, `"error": "nonfinite logit at 0"`.
  - The two `.env` files differ only in `MESH_SPECIALIZE_FP8_PREFILL_SPLITK` (off vs on).

### Cause: arena aliasing of the live Q quantized input

The operator check gives every operand its own `Buffer` (`fp8_gemm_tail_trial/triple.rs`
`Device::new`, `outputs`). The model writes Q, K and V values into one liveness-planned arena.
That is the difference between the two runs.

- The arena template (`stream_forward/program.rs:371-387`, `projection()` at `:212-252`) gives
  Q its own step: quantize `attn.q.codes`/`attn.q.scales`, then the Q projection writes
  `attn.q.values`/`.raw`. K and V follow at later steps. With the default baseline quantize
  schedule (`fp8_quantize_schedule.rs:42-46`), each re-quantizes into its own codes. With
  reuse, they read `attn.q.codes`.
- The planner gives each buffer the interval [first write, last read] (`plan.rs:66-101`) and
  may overlap buffers whose intervals do not intersect (`plan.rs:137-185`).
  - Baseline schedule: `attn.q.codes` is last read at the Q step.
  - `attn.k.values`, `attn.v.values` (and their `.raw`) are born at later steps, so the
    planner may place them over the Q codes and scales.
- The split-K triple runs differently (`fp8_prefill_splitk.rs`, (patched) `:143-165`):
  - It quantizes once into the Q codes, then launches one grid. That grid reads `attn.q.codes`
    through the TMA map while its full-K CTAs write Q, K and V values.
  - The reduce grid then reads Q's row scales (`input.scales`) again while writing tail outputs
    (`kernels/nvptx/fp8_gemm_tail.rs` `reduce`).
  - A K/V output that aliases the Q codes or scales is overwritten mid-launch, and the reduce
    reads corrupted FP32 row scales. That yields garbage, including Inf/NaN when scale bytes
    are overwritten with BF16 data. The first non-finite value shows up as `nonfinite logit at 0`.
- The existing `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE` path already solves this exact hazard:
  - `stream_forward/fp8_prefill_triple.rs:56-79` `extend_lifetimes` widens the input lifetimes
    to the V step and births all six outputs at the Q step.
  - It runs only when `fp8_prefill_triple::current()` is on (`:45-47`, called from
    `stream_forward.rs:284`).
  - Its own test `original_placement_allows_a_fused_output_to_alias_live_quantized_input`
    (`fp8_prefill_triple/tests.rs`) documents that the unextended placement aliases.
  - splitk.patch added a second fused Q|K|V launch (`attention_projections.rs`, (patched)
    `:12`) without requesting that extension. In the splitk2 run, `TRIPLE` is unset, so the
    plan was unextended.

### Ruled out

- **Workspace size/aliasing across layers and chunks.**
  - `Triple::workspace` holds a separate `Buffer`, sized `partials*TILE*4` (`fp8_prefill_splitk.rs`,
    (patched) `:66-74`).
  - It grows only when too small. The plan is the same for every 2048-row chunk (850/46/170).
  - It is not part of the arena, so reuse across layers is stream-ordered (same stream).
- **Reduce reading uninitialized partials.** The reduce reads exactly `[first(tail), first+parts)`.
  The partial grid writes every element of those slices, including padded rows (`run` store
  macro). The operator check poisons the workspace with 0xa5 and passes repeat-identical.
- **Scales applied twice.** Split CTAs store raw accumulators. Only `reduce` applies scales.
  The full-tile epilogue applies them once. Same as the passing check.
- **Output stride Q|gate vs K vs V.** Each `Matrix` carries its own `out`/`n`. `Select for [Matrix; 3]`
  splits tiles at `m.div_ceil(128) * n0/256`, then the pair. The check exercises exactly
  12288|1024|1024.
- **Qualifying-chunk predicate.** The 8192 run uses four 2048-row chunks, all on the 850/46/170
  plan that the check covers at rows 2048. The final chunk is also 2048. A short tail chunk
  would use a different `Plan::new` result, or fall back.
- **Graph capture of a host-side plan.** Prefill does not run in a captured graph. The plan is
  passed as kernel arguments per launch.
- **Producer mainloop default (`4695d9d591`).** `MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP` only
  changes `fp8_gemm_tail::Tail` (pair/single launches, `stream_forward/fp8_gemm_tail.rs`).
  - The triple launches its own 256-thread `fp8_gemm_tail_triple_partial`, which uses the
    single-role `run` body.
  - On 6aec9da837 the producer path also uses `gemm_tail::matrix` (`fp8_gemm_tail_producer.rs:191`).
    The rebase therefore keeps `matrix()` and implements `Select for [Matrix;2]` through it.
    The producer source is unchanged.
  - splitk2 was built before 4695d9d591, so this interaction did not cause the failure.

The hazard is also proven on the host. Test
`unprepared_full_forward_template_aliases_a_fused_output_with_live_q_codes` ((patched)
`fp8_prefill_triple/tests.rs`) builds the production 2048-row template (NInfer GDN schedules,
baseline quantization). It asserts that the unextended placement violates the fused launch's
required lifetimes. It passed in the gate run (see below).

### Fix (`.omo/notes/splitk3.patch`, on 6aec9da837)

- **Lifetime extension.** `fp8_prefill_triple::prepare_selected` now calls `prepare(..., current()? || splitk)`
  ((patched) `fp8_prefill_triple.rs:48-52`). split-K `on` therefore gets the same lifetime
  extension, including the row threshold of 9 that matches split-K's `MIN_ROWS`.
- **Rebase onto 6aec9da837.**
  - `Select` is added beside `matrix()` instead of replacing it.
  - `mainloop.rs` (new on HEAD) calls `map(ctx, buffer.pointer(), ..)`, because splitk changed
    `map` to take an address.
  - `fp8-prefill-splitk-check` is registered after `fp8-prefill-mainloop-check`.
  - The report line moved below the new `fp8_prefill_mainloop` report.
  - KNOWLEDGE rows were re-anchored.
- **Finding updated.** `KNOWLEDGE/findings/fp8-prefill-splitk-qkv-20261030.md` has a "First
  model run failure and fix" section.

The arithmetic class is unchanged (CHANGED, fixed-order partials). The fix changes only arena
offsets when split-K is on.

### Run (`.omo/notes/splitk3-run.sh`, parent only)

`EVIDENCE_ROOT=/data/parity4-evidence-20261025/splitk3-<stamp> bash .omo/notes/splitk3-run.sh`

- It blocks on `flock 9` on `/tmp/mesh-specialize-gpu0.lock` (never `-w 0`). `EVIDENCE_ROOT`
  is required and absolute. The default bundle is `RT/helper-splitk3-gates`.
- After the bundle verify, it runs the failing case first, once: BF16, 8192 tokens, split-K on.
  - If the report error matches `nonfinite`, it prints `SPLITK_REPRO_NONFINITE` and exits 1.
  - Any other failure prints `SPLITK_REPRO_FAIL` and exits 1.
  - On success it requires `selections >= 64` and the 850/46/170 plan.
- Then it runs the unchanged splitk2 sequence: operator check, tail check, seven pairs x 4
  cells, NLL gate.

## 2. PDL draft (`MESH_SPECIALIZE_PDL=draft`): exact-fp8 "MTP draft graph check failed"

### Evidence read

- `/data/parity4-evidence-20261025/pdl-20261030/exact-bf16.json` passed:
  - `all_passed`, `comparison`, `single_launch` and `pdl` are all true.
  - `pdl.control=off`, `pdl.candidate=draft`, and all 16 round/step reports are byte-equal.
- `exact-fp8.json` contains only the outer error envelope: `"all_passed": false, "error":
  "MESH_SPECIALIZE_KV_DTYPE=fp8 is implemented only by the eager stream forward; the legacy
  resident model forward requires bf16"`.
  - There are no `comparison`, `single_launch` or `pdl` sections, and no off-arm output.
  - The check aborted before building any draft graph.

### Verdict: (b), a pre-existing harness failure. It is not a PDL defect, and the result says nothing about PDL on FP8.

- `native_draft_graph/check.rs:31-49` seeds the draft by running the target prompt through the
  legacy `resident_model::Model::forward_detailed`.
- `resident_model.rs:454`, in `execute`, unconditionally calls
  `kv_dtype::ensure_bf16("the legacy resident model forward")`. That bails with this exact
  message (`kv_dtype.rs:202-208`) whenever `MESH_SPECIALIZE_KV_DTYPE=fp8`.
- The run script must set `KV_DTYPE=fp8` for the FP8 draft cache, because
  `mtp_draft_fp8_kv::active` requires it (`mtp_draft_fp8_kv.rs:81-90`, `ensure_prerequisites`).
- Neither file changed between `f001625a15` and HEAD, and the PDL patch does not touch either.
  So `mtp-draft-graph-check` has never been able to run with an FP8 draft cache, with or without
  PDL. The F4b qualification in `fix-wave-qualification-20261023.md` was BF16 only.
- The PDL code is reached only after the seed (`check.rs:74-78` (patched)). PDL `draft` affects
  only captured launches, which do not exist yet at that point.
- The fp8 PDL entries (`attention_kv_append_fp8_hadamard_position`,
  `fp8_kv_grouped_mma_decode_position`) were never exercised.
  - Their source order looks correct: the wait is the first statement and the trigger the last
    (pdl.patch, `kv_fp8_append_hadamard.rs`, `kv_fp8_grouped_mma.rs`).
  - Even so, this run gives no evidence for or against them.

### Second, real issue found during the rebase (fixed)

- HEAD `6aec9da837` made the wide draft norms the default (`mtp_ops.rs:9-11`, `norm_entry`
  `:35-48`).
- The draft graph now binds `mtp_embedding_norm_wide` (`native_draft_graph/stem.rs:22`) and
  `mtp_residual_norm_wide` (`output.rs:35`), not the audited `embedding_norm_bf16` /
  `residual_norm_bf16`.
- On the rebased tree those two graph nodes would get no wait or trigger, because they are not
  in `kernels::pdl::ENTRIES`. That is safe but loses overlap, and it would invalidate the
  per-entry audit.
- pdl2 instruments both:
  - `griddepcontrol.wait` is the first statement, before the width guard and every global read.
  - `launch_dependents` comes after the last store.
  - Both are listed in `ENTRIES` and in the asm inventory.
  - Both are added to the run script's sanitizer `AUDITED` regex.

### Fix (`.omo/notes/pdl2.patch`, on 6aec9da837)

- `check.rs` `target_prefill`:
  - With `KV_DTYPE=fp8`, it seeds through `StreamForward::new(.., PROMPT.len())`, then
    `forward(&PROMPT, ..)`, then `export_hidden(0, 4)`. This mirrors `stream_forward/zero_check.rs:53,135-136`.
  - BF16 keeps the legacy seed, so earlier BF16 evidence stays comparable.
  - `export_hidden` was widened to `pub(in crate::kernels::cuda)`.
- Wide-norm instrumentation and audit as described above.
- `asm-inventory.md` section merged by hand at the top. It was the only rejected hunk.
- The finding gained a "First GPU run and rebase" section.

### Run (`.omo/notes/pdl2-run.sh`, parent only)

`EVIDENCE_ROOT=/data/parity4-evidence-20261025/pdl2-<stamp> bash .omo/notes/pdl2-run.sh`

- This is `RT/inputs/pdl-run.sh` with four changes:
  - The blocking `flock 9` replaces `flock -w "${GPU_LOCK_WAIT:-0}"`.
  - `EVIDENCE_ROOT` is checked before taking the lock.
  - The default bundle is `RT/helper-pdl2-gates`, with `sha256sum -c SHA256SUMS` and
    `SOURCE_REVISION` hashed.
  - The `AUDITED` regex gains `mtp_(embedding|residual)_norm_wide`.
- The order is unchanged: exact bf16 and fp8, synccheck/racecheck, then seven off/draft pairs
  per KV mode.

## 3. Gates (Carrack, CPU only, build lock held, fresh `git archive 6aec9da837` + patch)

Script: `.omo/notes/diag-gates.sh <name>` (copy at `RT/tmp/diag-gates.sh`). Source trees are
`RT/helper-splitk3` and `RT/helper-pdl2`. Target dirs are `RT/tmp/target-{splitk3,pdl2}`.
Bundles and logs are in `RT/helper-{splitk3,pdl2}-gates/`. Local copies of the status files,
SHA256SUMS, resources and test summaries are in `.omo/notes/diag-gate-logs/`.

| Gate | splitk3 | pdl2 |
| --- | --- | --- |
| `cargo fmt --all --check` | pass (empty log) | pass (empty log) |
| `just with-lld cargo test -p mesh-specialize --lib` | pass, 1841 passed / 0 failed / 1 ignored | pass, 1839 passed / 0 failed / 1 ignored |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | pass (only pre-existing manifest warnings) | pass (same) |
| `just with-lld cargo build --release -p xtask` | pass | pass |
| NVPTX build per headbundle2.sh, plus maxnreg rewrites | pass | pass |
| `xtask specialize parity-ptx` + `ptxas -arch=sm_120a -v` | pass | pass |
| Candidate resources | `fp8_gemm_tail_triple_partial` 210 regs, `_triple_reduce` 40, `fp8_gemm_tail_partial` 206, `_reduce` 40; all 0 B stack and spill | `mtp_embedding_norm_wide` 105 regs, `mtp_residual_norm_wide` 80; 0 B stack and spill |
| PDL audit | n/a | all 25 `ENTRIES` present in PTX with wait and trigger (`pdl-entries.txt`, failed=0); 33 `griddepcontrol.wait;` in probes.ptx |

The first splitk3 attempt failed to compile its tests. HEAD's new
`fp8_gemm_tail_trial/mainloop.rs:139,140,145` called `map(ctx, &Buffer, ..)`, but the splitk
patch changes `map` to take an address. The calls now pass `.pointer()`, and the rerun above
passed. The new test `unprepared_full_forward_template_aliases_a_fused_output_with_live_q_codes`
ran and passed. So did `full_forward_template_protects_fused_outputs_with_both_quantization_modes`.

Bundles:
- `helper-splitk3-gates`: `SOURCE_REVISION` = `6aec9da837 + splitk3.patch sha256 857741497f55...d309`;
  xtask `f0aa3df1...`, probes.ptx `f3b7cfa8...`, transformed.ptx `82c9cd34...`, cubin `b3b5ab97...`.
- `helper-pdl2-gates`: `SOURCE_REVISION` = `6aec9da837 + pdl2.patch sha256 e15ba659...27eb`;
  xtask `958916aa...`, probes.ptx `df25355e...`, transformed.ptx `a96b310c...`, cubin `36b91386...`.

Run scripts are copied to `RT/inputs/splitk3-run.sh` (sha256 `59323f1c...`) and
`RT/inputs/pdl2-run.sh` (`135421e7...`). Both pass `bash -n`, and `pdl2-run.sh` passes
shellcheck. Neither has been run: GPU0 is parent-only.

Not proven yet (needs the parent GPU run):
- That the aliasing fix removes the non-finite logit in the real model. The host proof shows
  the hazard exists and is now excluded from the plan; the repro step in `splitk3-run.sh`
  decides it on the GPU.
- Any PDL result on the FP8 draft cache.

## 4. HEAD moved during the task

The local HEAD is now `60197e8029`, three commits past `6aec9da837`:
- `ddf91df6d5`: prefill fused norm+quant default
- `040104b47b`: FP8 verify V vectors
- `60197e8029`: xtask adapter pin

Both `splitk3.patch` and `pdl2.patch` pass `git apply --check` on a fresh `60197e8029`
archive. The gates and bundles above are for `6aec9da837`, as assigned.

`ddf91df6d5` adds `prefill_fused_quant::prepare_selected` immediately before
`fp8_prefill_triple::prepare_selected`. The attention Q/K/V input then arrives as `first`
(already quantized), which split-K consumes unchanged, and the lifetime extension still
applies. A rebuild on the new HEAD is needed before trusting a bundle from it; not done here.
