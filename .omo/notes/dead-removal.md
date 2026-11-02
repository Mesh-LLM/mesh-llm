# Dead-code removal patches (A1-A12 + simt1), 2026-10-30

User-approved items from `.omo/notes/deadcode-audit.md`, applied in the audit's order.
Nothing was committed and the main worktree was not touched. The work was done in the
detached worktree `/tmp/zdead`.

- Starting HEAD: `60197e8029c10f9d71aeac62218aca5d8eceef08`. All gates and both bundles
  were built from this HEAD plus the patches.
- HEAD later moved to `e8d8d08e57` (docs only: asm-inventory.md plus two new findings).
  The patches in this directory were regenerated on `e8d8d08e57`. Steps 1-6 apply in
  order with `git apply` (checked in a fresh `e8d8d08e57` export). The cumulative
  result is identical to the gated 60197e8029 stack for every file except
  `asm-inventory.md`, which differs only by e8d8d08e57's own added rows. Code and PTX
  are therefore unchanged from what was gated.
- Patches: `dead-step1.patch` .. `dead-step6.patch`. Each patch is relative to the
  previous step. Apply them with `git apply --index` and commit each one with the
  message below, using path-limited staging in the main worktree so the uncommitted
  user hunks stay out.
- The gated patches (built on 60197e8029, whose hashes are listed in the final bundle's SOURCE_REVISION)
  are kept in `dead-gated-60197e8029/`. Gate logs, entry lists, status files and bundle
  checksums were copied to `dead-gate-logs/`, and the entry diffs are in
  `dead-gate-logs/ptx-entry-diffs.txt`. The gate script is `dead-gates.sh`.
- No item was skipped. Every proof grep was re-run on the worktree just before its
  deletion and was empty, apart from the matches the audit expected
  (`excluded-originals.json` and a finding's code sample).

## Gates (Carrack, flock `/tmp/mesh-specialize-build.lock`, fresh extract per step)

Script: `RT/helper-dead/dead-gates.sh <step> [bundle]`. Each run extracts
`git archive 60197e8029` fresh into `RT/helper-dead/tree`, applies
`patches/dead-step1..N.patch`, and then runs:
`cargo fmt --all --check`; `just with-lld cargo test -p mesh-specialize --lib`;
`just with-lld cargo test -p xtask`;
`just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`;
and the PTX build recipe from `RT/inputs/headbundle2.sh`.
`CARGO_TARGET_DIR=RT/tmp/target-dead`. There was no CUDA context and the GPU lock was
never taken. Logs are in `RT/helper-dead/gates/step<N>/`, with the step 0 HEAD
reference in `step0/`.

| Step | fmt | lib tests (mesh-specialize) | xtask tests | clippy -D warnings | PTX build | Entries |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (HEAD) | - | - | - | - | PASS | 313 |
| 1 | PASS | 1843 pass, 1 ignored | 229 pass, 1 ignored | PASS | PASS | 313 |
| 2 | PASS | 1843 / 1 | 229 / 1 | PASS | PASS | 313 |
| 3 | PASS | 1843 / 1 | 229 / 1 | PASS | PASS | 311 |
| 4 | PASS | 1843 / 1 | 229 / 1 | PASS | PASS | 310 |
| 5 | PASS | 1841 / 1 (the 2 `attention_w4` unit tests were removed with the selector) | 229 / 1 | PASS | PASS | 309 |
| 6 | PASS | 1841 / 1 | 229 / 1 | PASS | PASS | 305 |

All seven nvptx compiler warnings (unused `add`, `load_scale`, `partial`,
`store_odd_partial_barrier` and `store_partial`, plus 2 unnecessary `unsafe` blocks)
were already present at HEAD and are identical in every step. No step adds a warning.

### PTX `.visible .entry` diffs

- Step 1 vs HEAD: entry list identical, and `probes.ptx` is byte-identical
  (sha256 prefix `82aae7c6ec36`).
- Step 2 vs step 1: entry list identical, and `probes.ptx` is byte-identical.
- Step 3 vs step 2:
  ```
  < nvfp4_a4_linear_add_prefill_t96
  < nvfp4_a4_swiglu_prefill_t96
  ```
- Step 4 vs step 3:
  ```
  < nvfp4_decode
  ```
- Step 5 vs step 4:
  ```
  < fp8_gap_attn_t5_w4s1
  ```
- Step 6 vs step 5:
  ```
  < nvfp4_down_simt1_t2
  < nvfp4_down_simt1_t3
  < nvfp4_down_simt1_t4
  < nvfp4_down_simt1_t5
  ```

### Bundles for the GPU identity check

- `RT/helper-dead-head`: xtask, probes.ptx, SOURCE_REVISION and SHA256SUMS built from
  unmodified 60197e8029.
- `RT/helper-dead-gates`: the same files built from 60197e8029 plus steps 1-6, the
  final state. SOURCE_REVISION lists the patch hashes. The brief asked for "after step 5";
  the bundle uses the final step 6 state because it supersedes step 5 and also covers the
  simt1 removal.
- Both bundles use the headbundle2 `.maxnreg` packaging edits.
- `.omo/notes/dead-run.sh` (copied to `RT/inputs/dead-run.sh`) needs the parent to queue
  it, with `EVIDENCE_ROOT` set to a new `/data/parity4-evidence-20261025/...` dir. It waits
  on a blocking flock of `/tmp/mesh-specialize-gpu0.lock`, unsets all selectors, and runs
  qwen-model-bench (MTP4, pg19-8k, 256 outputs) for BF16 and FP8, once per bundle. It
  passes only when `generated_token_ids` and `speculation.rounds` are identical per KV
  dtype (`DEAD_IDENTITY_PASS bf16|fp8`) and exits non-zero otherwise. The GPU was not run
  by this helper.

## Proposed commits

Line counts are from `git show --shortstat` of each patch.

### 1. `refactor(mesh-specialize): drop unregistered host trial sources`

37 files, +8 / -3245. A1-A7: removes `candidate_attention_trial`,
`candidate_q8_prefill_trial`, `resident_native_mtp_bench`,
`resident_native_mtp_norm_trial`, `resident_native_speculation_trial` (each `.rs` plus its
children), `mtp_norm_schedule` (plus `admission`, `tests`) and
`resident_norm/{queued_rows,row_input}.rs`. `resident_norm/queued_rows/completion*` is kept,
because `lib.rs:177` compiles it.

```
refactor(mesh-specialize): drop unregistered host trial sources

Remove host trial and selector sources that no module declares: the private
attention and Q8 prefill candidate trials, the resident native MTP bench, norm
and speculation trials, the unregistered MTP norm selector, and the borrowed
norm-row children queued_rows.rs and row_input.rs. The compiler never saw these
files; the queued_rows/completion test module stays because lib.rs compiles it.

The PTX is byte-identical to HEAD, and lib tests, xtask tests and clippy are
unchanged.

kb: removal note appended to the candidate-attention, candidate-q8-prefill,
mtp-norm-selector and borrowed-norm-rows first-batch findings.
```

### 2. `refactor(mesh-specialize): drop unregistered device candidate sources`

24 files, +8 / -1981. A8-A9: removes the nvptx and reference sources of
`nvfp4_a4_{linear_add,swiglu}_pair_columns` and `fp8_mlp_verify_fused`.

```
refactor(mesh-specialize): drop unregistered device candidate sources

Remove the A4 linear-add and SwiGLU pair-column candidates and the deferred fused
FP8 verify MLP (nvptx kernels and their reference oracles). probes.rs and lib.rs
never declared them, so the PTX is byte-identical to HEAD.

kb: removal note appended to the two pair-column first-batch findings,
fp8-mlp-verify-fused-first-batch and mtp-graph-and-fused-mlp-deferral-20261015.
```

### 3. `refactor(mesh-specialize): remove unrouted M96 NVFP4 A4 prefill entries`

2 files, +7 / -46. A10: removes `nvfp4_a4_{linear_add,swiglu}_prefill_t96`,
`SHARED_BYTES_T96` and its const-assert terms. The header comment now says 32 and
64 tokens.

```
refactor(mesh-specialize): remove unrouted M96 NVFP4 A4 prefill entries

The M96 tile measured 5.7% slower than t128 on 2026-10-10 and was never routed.
Drop its two entries and the T96 shared-size constant. The PTX loses exactly
nvfp4_a4_linear_add_prefill_t96 and nvfp4_a4_swiglu_prefill_t96.

kb: removal note appended to stream-prefill-a4-small-tiles-20261010.
```

### 4. `refactor(mesh-specialize): remove the dedicated NVFP4 decode entry`

4 files, +4 / -122. A11: deletes `kernels/nvptx/nvfp4_decode.rs` and its `mod` line in
`probes.rs`, the only hunk in that file. The `nvfp4_linear` helpers it imported are still
used by `nvfp4_linear` itself.

```
refactor(mesh-specialize): remove the dedicated NVFP4 decode entry

The transposed-MMA decode gained under 1% and the grouped-dot exact decode was
selected instead; no host code resolves nvfp4_decode. The PTX loses exactly
that entry.

kb: asm-inventory "Dedicated NVFP4 decode" marked removed (paragraph kept);
removal note appended to optimizations/dedicated-decode.md.
```

### 5. `refactor(mesh-specialize): remove rejected FP8 W4 attention-input selector`

7 files, +11 / -414. A12: deletes
`stream_forward/verify_schedule/attention_w4.rs` (the selector, report and 2 unit tests)
and `kernels/nvptx/a16_verify/gap_attention.rs`. It also removes `mod attention_w4`, the
`Verify.attention_w4` field, its constructor, the `verify_schedule.attention_w4` report key
and `mod gap_attention`. The attention-input call goes back to the plain
`projection_with_input`. With the selector unset this is the same path HEAD took, because
`verify_attention_w4` returned `false` whenever the selector was off.

```
refactor(mesh-specialize): remove rejected FP8 W4 attention-input selector

The request A/B (7 alternating pairs per KV dtype, pg19-8k, MTP4) measured
BF16 0.9997 and FP8 1.0019 (slower), with IDs differing in every pair, so the
opt-in MESH_SPECIALIZE_FP8_ATTN_W4 selector and its fp8_gap_attn_t5_w4s1
kernel go. Execution reports lose verify_schedule.attention_w4; no collector
reads it. The PTX loses exactly fp8_gap_attn_t5_w4s1.

kb: asm-inventory W4 row marked removed (paragraph kept); fp8-attention-w4
finding records the REJECTED result with the A/B evidence path and a removal
note.
```

Before committing, run the GPU check `dead-run.sh` (BF16 and FP8 IDs and rounds
identical to HEAD).

### 6. `refactor(mesh-specialize): remove the rejected simt1 down check`

5 files, +15 / -92. The technique-matrix.md paragraph near line 160 changes from
"queued" to "rejected", with the per-token ratios and
`/data/parity4-evidence-20261025/nvfp4-down-simt1-operator` (verified: 75/75 cases within
the oracle limits in all 3 runs; ratios T2 1.128, T3 0.995, T4 0.762, T5 1.066). The patch
also removes the `nvfp4-down-simt1-check` xtask subcommand, `check_down_simt1`,
`SIMT1_DOWN` and `run_down_simt1`, along with the now-constant `changed` flag in the
shared-check `case`. The `passed` expression is equivalent with `changed=false`. In the
kernel it removes the 4 `nvfp4_down_simt1_t*` entries, `accumulate_row_one` and
`accumulate_one`, the `ONE_CHAIN` const parameter, and the 4-arg `entry!` arm. There were
no asm-inventory simt1 rows.

```
refactor(mesh-specialize): remove the rejected simt1 down check

The NInfer-order one-chain down candidate passed its oracle limits but was not
faster at T5, the MTP4 shape (1.066x; T2 1.128x), so it was rejected. Mark it
rejected in the technique matrix, then remove the nvfp4-down-simt1-check
subcommand, its host check and the four nvfp4_down_simt1_t2..t5 entries with
their one-chain accumulator. The shared-token entries' arithmetic is unchanged;
the PTX loses exactly the four simt1 entries.

kb: technique-matrix updated from queued to rejected with the evidence path.
```

## Totals

84 file changes in total (78 distinct paths): +53 / -5900 lines.
8 compiled PTX entries removed (313 -> 305), one env selector removed, and one
xtask subcommand removed.
