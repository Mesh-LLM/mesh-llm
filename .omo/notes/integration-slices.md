# Integration slices: inherited mesh-specialize work (2026-10-29)

Base: HEAD `b61408894e57b81304e1180ae5af7549d067eec8`. Scope: `crates/mesh-specialize/**` and `tools/xtask/**`, including KNOWLEDGE. Out of scope (not touched, not sliced): nothing else is modified in the working tree; `git status` also lists an untracked top-level `KNOWLEDGE/` directory (`KNOWLEDGE/evidence/parity4-20261025/boundary-batch-loader-20261026.md`, a stray copy at the repo root) that the parent should decide on separately.

All 8 slices passed all gates on their own, cumulatively from HEAD. No merges were needed.

## How the gates ran

For each k, Carrack `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/slice-k/` = `git archive HEAD` (shipped as `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/head-b61408894e.tar.zst`) plus the overlay `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/overlays/slice-k/overlay/` (cumulative contents of slices 1..k), with `overlays/slice-k/deletions.txt` applied. Gates run serially under `flock /tmp/mesh-specialize-build.lock`, with `CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-slices`, nightly-2026-09-25 and all `MESH_SPECIALIZE_*` unset:

```
cargo fmt --all --check
just with-lld cargo test -p mesh-specialize --lib
just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
```
Script: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/run-slices.sh`. Per-slice logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-k/{fmt,test,clippy}.log`, `result.json`, `tree.sha256`.

Clippy logs contain 166 `warning:` lines in every slice. All of them are Cargo manifest warnings from across the workspace (`X is redundant with X`, `missing X to inherit X`, `unused workspace dependency`), and the set is identical from S1 to S8. None are rustc or clippy code diagnostics, and clippy exited 0 every time.

## Summary

| # | Commit subject | Files changed | fmt | test (--lib) | clippy | Logs |
|---|---|---|---|---|---|---|
| 1 | `feat(mesh-specialize): integrate canonical exact target into explicit verify forwards` | 63 | 0 | 0 (1720 passed, 1 ignored) | 0 | `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-1/` |
| 2 | `feat(mesh-specialize): add shared-token FP8 projection for canonical verify` | 8 | 0 | 0 (1728 passed, 1 ignored) | 0 | `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-2/` |
| 3 | `feat(mesh-specialize): add opt-in prefill rsqrt norm and reciprocal FP8 quantize` | 27 | 0 | 0 (1739 passed, 1 ignored) | 0 | `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-3/` |
| 4 | `feat(mesh-specialize): add FP32-window GDN verify convolution and T16 GDN projection` | 31 | 0 | 0 (1752 passed, 1 ignored) | 0 | `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-4/` |
| 5 | `feat(mesh-specialize): add draft FC K64, vector and C8 pipeline candidates with NVFP4 down checks` | 103 | 0 | 0 (1756 passed, 1 ignored) | 0 | `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-5/` |
| 6 | `feat(mesh-specialize): back resident target state with demand-paged VMM storage` | 17 | 0 | 0 (1772 passed, 1 ignored) | 0 | `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-6/` |
| 7 | `feat(mesh-specialize): add prefill boundary check, prefix checkpoint and stochastic MTP sampling` | 127 | 0 | 0 (1823 passed, 1 ignored) | 0 | `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-7/` |
| 8 | `docs(mesh-specialize): refresh knowledge index, plan and evidence archives` | 18 | 0 | 0 (1823 passed, 1 ignored) | 0 | `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-8/` |

## Dependency graph (summary)

- S1 canonical target: `stream_forward::canonical_target` resolves into `Functions.canonical` and sets `Enqueue.canonical` through `enqueue_body(.., verify)`. `epilogues.rs`, `fp8_pair.rs` (hunk 0), `layers.rs`, `kv_fp8/direct.rs` and `split_attention` all read `e.canonical`. Base for S2.
- S2 depends on S1 (`Kernels.projection_shared`, `canonical_fp8_rows::SHARED_KERNEL{,_R80}` already exist at HEAD).
- S3 is independent (`prefill_small` path-includes `prefill_fp8_quantize.rs`; nvptx `norm_prefill` uses `prefill_norm_rsqrt`).
- S4 depends on S1 (WC `gdn_record/canonical.rs` calls `conv_selected` from `gdn_record/fp32_window.rs`; `fp8_pair` hunk 1 reads `verify.gdn_projection`).
- S5 is independent of S1-S4 (FC operator submodules, `mtp_q8_prefill_schedule::FC_VECTOR`, `candidate_checks` draft/verify-down fns).
- S6 is independent (`driver::vmm`, `resident_state::backing`, `ensure_frontier`). S7's `prefill_boundary_check/context.rs` uses `driver::vmm` and `storage_report`.
- S7 depends on S1, S5 and S6. `prefill_boundary_check/mod.rs` uses `stochastic`, `executor`, `prefix_checkpoint`, `head_schedule::chunk_head_equivalence` and `sampling_request`. `speculation/decode.rs` path-includes `prefill_boundary_check/{execution,interleaving,prefill,decode_tests}.rs`. `prefix_checkpoint` uses `kernels::prefill_boundary_check::{Kv,compare}`. `executor.rs` and `bench/prefix.rs` call `retire_boundary_readers` (in `boundary_check/live.rs`). `stochastic.rs` uses `proposal_tokens()`, and `speculation/bench.rs` uses `vector_fc_enqueues()` and `mtp_chunk_head()`. These cycles keep boundary check, executor, prefix checkpoint, stochastic sampling and request clock in one slice; splitting them would need code edits, not just reslicing.
- S8 is docs only.

## Split files (exact hunks)

Hunk indices below come from `git diff HEAD -U0 -- <file>`. 'HEAD line' is the start line in the HEAD version. A per-line hunk is an insertion-only hunk whose added lines go to different slices. Every slice gets the HEAD text plus the listed hunks/lines for slices <= k. Generator: the slice-k overlay files on Carrack are the authoritative materialization; diff `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/slice-k/<file>` against `slice-(k-1)/<file>` to get each commit's exact patch.

`kernels/nvptx/probes.rs`
  - hunk 0 (HEAD line 57, -0/+1) -> S3: `mod fp8_quantize_rows_reciprocal;`
  - hunk 1 (HEAD line 74, -0/+1) -> S4: `mod gdn_verify_fp32_window;`
  - hunk 2 (HEAD line 92, -0/+1) -> S3: `mod prefill_norm_rsqrt;`
  - hunk 3 (HEAD line 174, -0/+1) -> S5: `mod native_mtp_q8_fc_vector;`
  - hunk 4 (HEAD line 181, -0/+1) -> S5: `mod nvfp4_down_shared_tokens;`
  - hunk 5 (HEAD line 184, -1/+0) -> S5: `(deletion)`
`src/kernels.rs`
  - hunk 0 (HEAD line 13, +1): per-line: S2: pub mod canonical_fp8_shared;
  - hunk 1 (HEAD line 17, +1): per-line: S1: pub mod canonical_target;
  - hunk 2 (HEAD line 24, +2): per-line: S4: pub mod gdn_t5_projection_check; / pub mod gdn_verify_fp32_window_check;
  - hunk 3 (HEAD line 26, +2): per-line: S4: pub mod verify_gdn_conv_arithmetic; / pub mod verify_gdn_projection;
  - hunk 4 (HEAD line 87, +1): per-line: S7: pub mod sampling_request;
  - hunk 5 (HEAD line 963, +5): per-line: S3: pub mod prefill_norm_rsqrt_check; / #[cfg(any(test, target_os = "linux"))] / #[path = "../reference/prefill_norm_rsqrt.rs"] ...; S7: pub mod prefill_boundary_check;
`src/kernels/candidate_checks.rs`
  - hunk 0 (HEAD line 1, +64): per-line: S3: pub fn prefill_fp8_quantize(ptx: &str, device: i32) -> anyhow::Result< / #[cfg(target_os = "linux")] / return super::cuda::prefill_fp8_quantize_trial::run(ptx, device); ...; S5: pub fn draft_fc_k64(ptx: &str, device: i32) -> anyhow::Result<serde_js / #[cfg(target_os = "linux")] / return super::cuda::native_mtp_q8_fc_operator::run_k64(ptx, device); ...
`src/kernels/cuda/driver.rs`
  - hunk 0 (HEAD line 3, -0/+2) -> S7: `#[path = "driver_boundary_trace.rs"]`
  - hunk 1 (HEAD line 15, -0/+2) -> S6: `#[path = "driver_vmm.rs"]`
`src/kernels/cuda/mod.rs`
  - hunk 0 (HEAD line 12, +1): per-line: S2: pub(super) mod canonical_fp8_shared_trial;
  - hunk 1 (HEAD line 42, +2): per-line: S4: pub(super) mod gdn_t5_projection_trial; / pub(super) mod gdn_verify_fp32_window_trial;
  - hunk 2 (HEAD line 54, +2): per-line: S3: pub(super) mod prefill_fp8_quantize_trial; / pub(super) mod prefill_norm_rsqrt_trial;
  - hunk 3 (HEAD line 301, +1): per-line: S5: pub(super) mod verify_down_projection_trial;
`src/kernels/cuda/resident_native_mtp_forward.rs`
  - hunk 0 (HEAD line 98, -0/+1) -> S5: `vector_fc_enqueues: Cell<usize>,`
  - hunk 1 (HEAD line 227, -0/+1) -> S5: `vector_fc_enqueues: Cell::new(0),`
  - hunk 2 (HEAD line 230, -0/+4) -> S7: `pub(in crate::kernels::cuda) fn vector_fc_enqueues(&self) -> usize {`
  - hunk 3 (HEAD line 236, -0/+6) -> S7: `pub(in crate::kernels::cuda) fn proposal_tokens(`
`src/kernels/cuda/stream_forward.rs`
  - hunk 0 (HEAD line 22, -0/+1) -> S1: `mod canonical_target;`
  - hunk 1 (HEAD line 29, -0/+1) -> S7: `mod executor;`
  - hunk 2 (HEAD line 67, -0/+1) -> S7: `pub(in crate::kernels) mod prefill_boundary_check;`
  - hunk 3 (HEAD line 70, -0/+1) -> S7: `pub(in crate::kernels::cuda) mod prefix_checkpoint;`
  - hunk 4 (HEAD line 77, -0/+1) -> S7: `pub(in crate::kernels::cuda) mod stochastic;`
  - hunk 5 (HEAD line 291, -0/+1) -> S1: `canonical_target::prepare(&mut specs)?;`
  - hunk 6 (HEAD line 429, +12): per-line: S1: report["canonical_target"] = json!({ / "env":crate::kernels::canonical_target::ENV, / "enabled":self.kernels.canonical.is_some(), ...; S2: "shared_fp8_enqueues":self.kernels.canonical.as_ref().map_or(0,|k|k.pr
  - hunk 7 (HEAD line 430, -0/+5) -> S4: `report["verify_gdn_conv_arithmetic"] =`
  - hunk 8 (HEAD line 534, -0/+11) -> S7: `) -> Result<(T, usize)> {`
  - hunk 9 (HEAD line 562, -0/+3) -> S6: `session`
  - hunk 10 (HEAD line 568, -0/+3) -> S7: `if let Some((check, index)) = check {`
  - hunk 11 (HEAD line 661, -0/+1) -> S1: `matches!(head, Head::EveryRow | Head::EveryRowLogits),`
  - hunk 12 (HEAD line 662, -0/+1) -> S7: `prefill_boundary_check::live::body_completed();`
  - hunk 13 (HEAD line 673, -1/+1) -> S1: `self.enqueue_body(active, state, step, position, false, false)?;`
  - hunk 14 (HEAD line 685, -0/+1) -> S1: `verify: bool,`
  - hunk 15 (HEAD line 692, -0/+5) -> S1: `e.canonical = crate::kernels::canonical_target::applies(`
`src/kernels/cuda/stream_forward/graph_decode.rs`
  - hunk 0 (HEAD line 76, -0/+3) -> S6: `session`
  - hunk 1 (HEAD line 142, -0/+5) -> S6: `self.session.state.ensure_frontier(`
  - hunk 2 (HEAD line 186, -0/+4) -> S7: `pub(in crate::kernels::cuda) fn successful_replays(&self) -> usize {`
`src/kernels/cuda/stream_forward/prefill_small.rs`
  - hunk 0 (HEAD line 9, -0/+3) -> S3: `#[path = "prefill_fp8_quantize.rs"]`
  - hunk 1 (HEAD line 10, -0/+15) -> S3: `// Resolution rejects either parser error before a stream can be reported.`
  - hunk 2 (HEAD line 12, -1/+2) -> S3: `"enabled": enabled && small,`
  - hunk 3 (HEAD line 16, -1/+5) -> S3: `"row_kernel": match op {`
  - hunk 4 (HEAD line 24, -0/+32) -> S7: `/// Target MTP chunk forward. A skipped head has no selected token, but the`
  - hunk 5 (HEAD line 57, -0/+1) -> S3: `small_enabled: bool,`
  - hunk 6 (HEAD line 61, -2/+5) -> S3: `use crate::kernels::prefill_small::SubOp;`
  - hunk 7 (HEAD line 68, -2/+7) -> S3: `quantize: module.function(fp8_selection::entry(mode, small, true, 5120))?,`
  - hunk 8 (HEAD line 79, -0/+1) -> S3: `.filter(|k| k.small_enabled)`
  - hunk 9 (HEAD line 82, -1/+4) -> S3: `.kernels`
`src/kernels/cuda/stream_forward/verify_schedule/fp8_pair.rs`
  - hunk 0 (HEAD line 65, -0/+3) -> S1: `if self.canonical {`
  - hunk 1 (HEAD line 66, -0/+5) -> S4: `if verify.gdn_projection.selected(verify.schedule, rows, w0)`

`tools/xtask/src/specialize.rs` (split by route block; each new `[command, rest @ ..] if command == "..." => {...}` arm goes with its feature, and the reordering of existing canonical arms is dropped, so pre-existing arms keep their HEAD order):
  - S2: `canonical-fp8-shared-check`
  - S3: `prefill-fp8-quantize-check`
  - S3: `prefill-norm-rsqrt-check`
  - S4: `gdn-t5-projection-check`
  - S4: `gdn-verify-fp32-window-check`
  - S5: `native-mtp-q8-fc-k64-check`
  - S5: `native-mtp-q8-fc-pipeline-check`
  - S5: `native-mtp-q8-fc-pipeline-real-check`
  - S5: `native-mtp-q8-fc-vector-check`
  - S5: `nvfp4-down-simt1-check`
  - S5: `verify-fp8-down-family-check`
  - S7: `qwen-prefill-boundary-check`
  - S7: `mod prefill_boundary_check;`
  - Note: the working copy also moves and rewraps some existing arms (canonical-*, nvfp4-*-shared*). Those edits are line-level `-/+` pairs carried along with the new arms they sit next to. Cumulative S8 `specialize.rs` is byte-identical to the working copy, and each intermediate slice compiled and passed clippy with its subset of arms.

Staged files that change again later (the index version goes in S1; the working-copy version goes in the slice listed):
- `src/kernels/canonical_target.rs`, `src/kernels/cuda/stream_forward/canonical_target.rs` -> S2 (shared FP8)
- `src/kernels/cuda/stream_forward/gdn_record/canonical.rs` -> S4 (`conv_selected`)
- `src/kernels/cuda/stream_forward/verify_graph_exec.rs` -> S7 (`reader_count`)
- `KNOWLEDGE/evidence/parity4-20261025/canonical-runtime-integration-checkpoint.md` -> S8
- `src/kernels.rs`, `src/kernels/cuda/stream_forward.rs`: the index version is exactly the S1 projection of the HEAD-relative hunks (verified byte-equal); later slices add the remaining lines as listed above.

## Per-slice file lists

### S1: `feat(mesh-specialize): integrate canonical exact target into explicit verify forwards`

The 18 staged files exactly as staged in the index (canonical target selectors, canonical MLP, conv record, split attention, KV-FP8 direct, verify graph reader count), plus `verify_schedule/epilogues.rs` and `ptx_launch_bounds/grouped.rs` (canonical guards) and canonical-* evidence.

Gates: fmt 0, test 0 (1720 passed), clippy 0. Logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-1/`.

- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-attention-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-bf16-attention-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-bf16-attention.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-bounded-safety-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-fp8-add-rows.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-fp8-attention.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-fp8-eager-midround-eos.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-fp8-midround-eos-observation.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-fp8-operator-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-fp8-rows.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-fp8-timing-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-gdn-conv.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-midround-eos-negative.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-runtime-integration-checkpoint.md` (index version)
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-runtime-isolated-gates.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-safety-scope.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-shared-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-shared-unrolled-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-target-both-kv-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-target-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-target-original-budget-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-target-request-cost.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-attention.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-both-kv.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-boundaries.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-bounded-safety.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-fp8-safety.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-fp8.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-operators.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-pairs.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-remaining-safety.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-safety.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-shared.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-target-graphs.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-canonical-target.sh`
- `crates/mesh-specialize/kernels/nvptx/probes.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/candidate_checks.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/canonical_target.rs` (index version)
- `crates/mesh-specialize/src/kernels/cuda/driver.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/mod.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/canonical_target.rs` (index version)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/canonical_target/mlp.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/fp8_a16.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/functions.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/gdn_record.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/gdn_record/canonical.rs` (index version)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/graph_decode.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/kv_fp8/direct.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/layers.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/nvfp4_linear_add_decode.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/nvfp4_swiglu_a16.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/ops.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_small.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/split_attention.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/split_attention/canonical.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_graph_exec.rs` (index version)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_schedule/epilogues.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_schedule/fp8_pair.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/ptx_launch_bounds/grouped.rs`
- `tools/xtask/src/specialize.rs` (split, see hunks)

### S2: `feat(mesh-specialize): add shared-token FP8 projection for canonical verify`

Working-copy versions of staged `canonical_target.rs` (both copies) add `SHARED_FP8_ENV` and the shared/R80 selector; new `canonical_fp8_shared` check and trial plus the xtask route.

Gates: fmt 0, test 0 (1728 passed), clippy 0. Logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-2/`.

- `crates/mesh-specialize/src/kernels.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/canonical_fp8_shared.rs`
- `crates/mesh-specialize/src/kernels/canonical_target.rs` (working copy over staged)
- `crates/mesh-specialize/src/kernels/cuda/canonical_fp8_shared_trial.rs`
- `crates/mesh-specialize/src/kernels/cuda/mod.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/canonical_target.rs` (working copy over staged)
- `tools/xtask/src/specialize.rs` (split, see hunks)

### S3: `feat(mesh-specialize): add opt-in prefill rsqrt norm and reciprocal FP8 quantize`

`MESH_SPECIALIZE_PREFILL_NORM_ARITHMETIC=rsqrt` and the reciprocal FP8 quantize selection (`prefill_fp8_quantize.rs`), NVPTX kernels, reference and trials.

Gates: fmt 0, test 0 (1739 passed), clippy 0. Logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-3/`.

- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/operators/prefill-fp8-quantize-check.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/operators/prefill-fp8-quantize-check.log`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/memcheck-prefill-fp8-quantize-check.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/memcheck-prefill-fp8-quantize-check.log`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/synccheck-prefill-fp8-quantize-check.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/synccheck-prefill-fp8-quantize-check.log`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/norm-rsqrt-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-norm-operators.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-norm-timing.sh`
- `crates/mesh-specialize/KNOWLEDGE/findings/prefill-fp8-reciprocal-20261025.md`
- `crates/mesh-specialize/kernels/nvptx/fp8_quantize_rows_reciprocal.rs`
- `crates/mesh-specialize/kernels/nvptx/norm_prefill.rs`
- `crates/mesh-specialize/kernels/nvptx/prefill_norm_rsqrt.rs`
- `crates/mesh-specialize/kernels/nvptx/probes.rs` (split, see hunks)
- `crates/mesh-specialize/reference/prefill_norm_rsqrt.rs`
- `crates/mesh-specialize/src/kernels.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/candidate_checks.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/mod.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/prefill_fp8_quantize_oracle.rs`
- `crates/mesh-specialize/src/kernels/cuda/prefill_fp8_quantize_trial.rs`
- `crates/mesh-specialize/src/kernels/cuda/prefill_norm_rsqrt_trial.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_fp8_quantize.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_residual_norm.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_small.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/prefill_norm_rsqrt_check.rs`
- `crates/mesh-specialize/src/kernels/prefill_residual_norm.rs`
- `tools/xtask/src/specialize.rs` (split, see hunks)

### S4: `feat(mesh-specialize): add FP32-window GDN verify convolution and T16 GDN projection`

`verify_gdn_conv_arithmetic` (FP32 window) and `verify_gdn_projection` (ninfer-t16), wired into the planner (`program.rs`), `gdn_record/verify_v2.rs`, `verify_schedule.rs` and the WC version of staged `gdn_record/canonical.rs`.

Gates: fmt 0, test 0 (1752 passed), clippy 0. Logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-4/`.

- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/build-gdn-t5.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/build-gdn-window.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/gdn-fp32-window-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/gdn-t5-projection-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-gdn-fusion-diagnostic.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-gdn-t5-model.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-gdn-t5-operators.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-gdn-window-model.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-gdn-window-operators.sh`
- `crates/mesh-specialize/kernels/nvptx/a16_verify.rs`
- `crates/mesh-specialize/kernels/nvptx/a16_verify/fp8_t16.rs`
- `crates/mesh-specialize/kernels/nvptx/gdn_verify_fp32_window.rs`
- `crates/mesh-specialize/kernels/nvptx/probes.rs` (split, see hunks)
- `crates/mesh-specialize/reference/gdn_verify_fp32_window.rs`
- `crates/mesh-specialize/src/kernels.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/gdn_t5_projection_trial.rs`
- `crates/mesh-specialize/src/kernels/cuda/gdn_verify_fp32_window_trial.rs`
- `crates/mesh-specialize/src/kernels/cuda/mod.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/gdn_record/canonical.rs` (working copy over staged)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/gdn_record/fp32_window.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/gdn_record/verify_v2.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/program.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_schedule.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_schedule/fp8_pair.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_schedule/gdn_projection.rs`
- `crates/mesh-specialize/src/kernels/gdn_t5_projection_check.rs`
- `crates/mesh-specialize/src/kernels/gdn_verify_fp32_window_check.rs`
- `crates/mesh-specialize/src/kernels/verify_gdn_conv_arithmetic.rs`
- `crates/mesh-specialize/src/kernels/verify_gdn_projection.rs`
- `tools/xtask/src/specialize.rs` (split, see hunks)

### S5: `feat(mesh-specialize): add draft FC K64, vector and C8 pipeline candidates with NVFP4 down checks`

FC K64/vector/C8 pipeline operator checks, the stem diagnostic hook, the `mtp_q8_prefill_schedule` choices, verify-down family trial, the NVFP4 simt1 down check and shared-token NVPTX, plus `xtask entry.rs`.

Gates: fmt 0, test 0 (1756 passed), clippy 0. Logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-5/`.

- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/README.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/arms.txt`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/build-focused.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/bundle-hashes.txt`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/closeout.txt`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/base-r1.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/base-r2.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/combined-r1.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/combined-r2.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/containers-after.txt`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/containers-before.txt`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/fc-r1.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/fc-r2.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/head-r1.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/head-r2.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/input-hashes.txt`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/quant-r1.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/quant-r2.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/samples.jsonl`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/services-after.txt`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/model/services-before.txt`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/operators/native-mtp-q8-fc-k64-check.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/operators/native-mtp-q8-fc-k64-check.log`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/run-focused.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/run-operators.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/run-sanitizers.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/memcheck-native-mtp-q8-fc-k64-check.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/memcheck-native-mtp-q8-fc-k64-check.log`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/racecheck-native-mtp-q8-fc-k64-check.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/racecheck-native-mtp-q8-fc-k64-check.log`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/synccheck-native-mtp-q8-fc-k64-check.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/sanitizers/synccheck-native-mtp-q8-fc-k64-check.log`
- `crates/mesh-specialize/KNOWLEDGE/evidence/followup-20261025/source.sha256`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-nvfp4-rows.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/captured-stem-native-gates.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/chunk-head-equivalence-native-gates.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-assembly-observations.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-c8-captured-stem-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-c8-pipeline-checker-20261026.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-c8-pipeline-device-20261026.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-c8-pipeline-host-checkpoint.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-c8-pipeline-real-weights-20261026.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-c8-pipeline-static-ptx.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-vector-candidate.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-vector-first-bf16-8k-application.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fc-vector-model-experiment.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/nvfp4-down-shared.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/nvfp4-shared-prefetch.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/nvfp4-swiglu-shared.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-captured-stem-pipeline-batch.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-captured-stem-pipeline-safety.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-chunk-head-equivalence.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-fc-vector.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-nvfp4-shared.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-racecheck-row.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-shared-unrolled.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-verify-diagnostic.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-verify-down-family-batch.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-verify-down-family-safety.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-verify-fusion-quality.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-down-bf16-eager-boundary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-down-bf16-request-observation.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-down-bounded-safety.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-down-first-bf16-request-pair.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-down-four-partition-boundaries.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-kernel-offline-resource-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-kernel-offline-resources.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-swiglu-bf16-request-observation.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-swiglu-bounded-safety.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-swiglu-first-bf16-pair.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-swiglu-model-build.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/shared-swiglu-model-experiment.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/validate-captured-stem-native.sh`
- `crates/mesh-specialize/KNOWLEDGE/findings/mtp-fc-k64-staging-20261025.md`
- `crates/mesh-specialize/KNOWLEDGE/findings/mtp-prefill-chunk-head-20261025.md`
- `crates/mesh-specialize/KNOWLEDGE/optimization-followup-20261025.md`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_fc_r64t128.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_fc_r64t128/instructions.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_fc_vector.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_sliced_k_fc.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_sliced_k_fc/pipeline.rs`
- `crates/mesh-specialize/kernels/nvptx/nvfp4_down_shared_tokens.rs`
- `crates/mesh-specialize/kernels/nvptx/probes.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/candidate_checks.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/canonical_nvfp4_rows.rs`
- `crates/mesh-specialize/src/kernels/cuda/canonical_nvfp4_rows_trial.rs`
- `crates/mesh-specialize/src/kernels/cuda/mod.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_fc_operator.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_fc_operator/k64_check.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_fc_operator/launch.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_fc_operator/pipeline_captured.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_fc_operator/pipeline_check.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_fc_operator/pipeline_check/timing.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_fc_operator/pipeline_resident.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward/execution/stem_diagnostic.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward/execution/wide.rs`
- `crates/mesh-specialize/src/kernels/cuda/verify_down_projection_trial.rs`
- `crates/mesh-specialize/src/kernels/cuda/verify_down_projection_trial/timing.rs`
- `crates/mesh-specialize/src/kernels/mtp_q8_prefill_schedule.rs`
- `crates/mesh-specialize/src/kernels/mtp_q8_prefill_schedule/tests.rs`
- `tools/xtask/src/specialize.rs` (split, see hunks)
- `tools/xtask/src/specialize/entry.rs`

### S6: `feat(mesh-specialize): back resident target state with demand-paged VMM storage`

`driver_vmm.rs`, `resident_state` with `backing.rs`, the `ensure_frontier` calls in `stream_forward.rs`/`graph_decode.rs`, and the dense-only guard in `resident_model.rs`.

Gates: fmt 0, test 0 (1772 passed), clippy 0. Logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-6/`.

- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/context-vmm-contract.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/context-vmm-state.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/paged-explicit-graph-identity-observation.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/paged-target-bf16-observation.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/paged-target-four-partition-model-proof.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-paged-explicit-graph.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-paged-fork.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-paged-target.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-storage-proof.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/snapshot-storage.md`
- `crates/mesh-specialize/src/kernels/cuda/driver.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/driver_vmm.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_model.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_state.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_state/backing.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/graph_decode.rs` (split, see hunks)

### S7: `feat(mesh-specialize): add prefill boundary check, prefix checkpoint and stochastic MTP sampling`

Everything else under src: boundary check runtime, executor, prefix checkpoint, stochastic, request clock and bench summary, raw-request timing, sampling bench paths, the speculation decode refactor and the xtask `qwen-prefill-boundary-check` command. These pieces reference each other (for example `prefill_boundary_check/mod.rs` uses stochastic, executor and prefix checkpoint, and `speculation/decode.rs` path-includes the boundary execution modules), so they stay together.

Gates: fmt 0, test 0 (1823 passed), clippy 0. Logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-7/`.

- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/bf16-eager-short.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/boundary-batch-loader-20261026.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/boundary-batch-loader-host-gates.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/build-device.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/build-native.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/continuation-divergence.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/eos-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/exact-control-smoke.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/explicit-graph-replay-receipt.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fold-state-observations.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/generation-quality-checkpoint.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-default-proof-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-divergence-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-divergence-eager-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-divergence-long-eager-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-divergence-long-focused-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-edge-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-eos-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-failure-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-long-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-racecheck-small-case.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-safety-case.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-smoke-cases.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/integration-progress.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/interleaving-checkpoint.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/interleaving-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/live-prefix-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/live-prefix-scheduler-bf16-eager-observation.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/matched-runner-contract.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/ordinary-mtp-tie.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/phase-b-smoke-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/pinned-reference-quality-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/post-reboot-device-environment.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/prefix-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/quality-bf16-context8192-control-partial.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/quality-fp8-decode-short-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/reference-contract.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/reference-self-consistency.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/reference-self-consistency.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/request-clock-contract.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-boundary-loader-smoke.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-default-proof.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-eos-check.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-exact-control-smoke.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-failures.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-head-edges.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-head-long.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-head-racecheck-small.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-head-safety.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-live-runtime-proof.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-quality-short-repeat.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-reference-identity.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-reference-quality.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-runtime-proof.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-sampled-bench-proof.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-sampling-oracle.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-smoke.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-stochastic-proof.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-stochastic-reuse.sh`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/runtime-hardware-checkpoint.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/sampled-mtp-live-request-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/sampling-oracle.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/sampling-real-logit-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/sampling-topk-selection.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/scheduler-contract.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/scoring-cpu-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/service-hold-20261026.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/smoke-corpus-contract.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/snapshot-persistence-checkpoint.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/speculative-lifetime-clock-20261026.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/stochastic-mtp-contract.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/stochastic-native-mtp-summary.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/stochastic-reuse-bf16-depth1-observation.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/stochastic-reuse-bf16-observation.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/stochastic-teacher-reuse.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/technique-report.json`
- `crates/mesh-specialize/src/kernels.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/driver.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/driver_boundary_trace.rs`
- `crates/mesh-specialize/src/kernels/cuda/driver_graph.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_model_bench.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_model_bench/raw_request.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_model_bench/speculation.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_model_bench/speculation/sampling.rs`
- `crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/bench.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/bench/prefix.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/bench/sampling.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/decode_graph_exec.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/executor.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/graph_decode.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/head_schedule.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/capture.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/compare.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/context.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/context_state.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/decode_tests.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/execution.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/executor.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/interleaving.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/live.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/mod.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/prefill.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/prefix.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/scenarios.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/scheduler.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/snapshot.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/tests.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_small.rs` (split, see hunks)
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefix_checkpoint.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/accounting.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/bench.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/bench_summary.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/decode.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/decode/fused_prefill.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/request_clock.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/reuse.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/stochastic.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_graph_exec.rs` (working copy over staged)
- `crates/mesh-specialize/src/kernels/prefill_boundary_check.rs`
- `crates/mesh-specialize/src/kernels/sampling_request.rs`
- `crates/mesh-specialize/src/packages/qwen3_8_27b.rs`
- `crates/mesh-specialize/src/packages/qwen3_8_27b/prefill_boundary_check.rs`
- `tools/xtask/src/specialize.rs` (split, see hunks)
- `tools/xtask/src/specialize/prefill_boundary_check.rs`

### S8: `docs(mesh-specialize): refresh knowledge index, plan and evidence archives`

Shared knowledge docs (README, asm-inventory, PLAN, parity4 README, stage3 notes, stream-control-comparison archive including one deleted blob) and the WC update of the staged runtime-integration checkpoint.

Gates: fmt 0, test 0 (1823 passed), clippy 0. Logs: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-8/`.

- `crates/mesh-specialize/KNOWLEDGE/README.md`
- `crates/mesh-specialize/KNOWLEDGE/asm-inventory.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/README.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/canonical-runtime-integration-checkpoint.md` (working copy over staged)
- `crates/mesh-specialize/KNOWLEDGE/evidence/stage3-20261024/prefill-attribution-allflags.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stage3-20261024/round-attribution-allflags.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stage3-defaults-bench-20261025/README.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/README.md`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/archive_io.py`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/blobs/df8036a78a20ef816303b21f690c47ef3bba92bfc31506896541e6a69b1844c3.gz` (deleted)
- `crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/facts.py`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/omissions.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/seal.json`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/test_tamper.py`
- `crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/verify.py`
- `crates/mesh-specialize/KNOWLEDGE/findings/ninfer-structural-comparison-20261024.md`
- `crates/mesh-specialize/KNOWLEDGE/findings/stage3-default-promotion-20261025.md`
- `crates/mesh-specialize/PLAN.md`

## Verification

- Locally, with the slice generator: cumulative S8 reproduces the working copy byte-for-byte for every in-scope file (including `tools/xtask/src/specialize.rs`), including the deleted `stream-control-comparison-20261018/blobs/df80...gz`.
- `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/logs/slice-8/tree.sha256` (crates/mesh-specialize + tools/xtask on Carrack) matches local working-copy sha256 for every in-scope path.
- No git index or commit operations were run. Only read-only `git diff/show/ls-files/status/archive` were used.

## Commit recipe for the parent

For k in 1..8: rsync `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-slices/overlays/slice-k/overlay/` into the repo, apply `overlays/slice-k/deletions.txt` (only S8 has one), `git add` exactly the files listed under Sk, and commit with the Sk subject. For every staged path, the S1 overlay content equals the current index content. The working copy is identical to S8, so restore it (or re-rsync slice-8) after committing. Once S8 is committed, `git diff HEAD` should be empty for `crates/mesh-specialize` and `tools/xtask`.
