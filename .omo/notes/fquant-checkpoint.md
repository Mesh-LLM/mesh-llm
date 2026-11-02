# Fused prefill quant checkpoint

Stopped at user request, 2026-10-30. Incomplete candidate, not gate-passing.
Base HEAD: `f001625a15851426fe10176d58c9947f4cede576`.

## Saved work

Candidate-only diff: `.omo/notes/fquant-partial.patch`, generated with
`git diff --no-index` between the pristine HEAD archive `.omo/notes/fquant-base/`
and `.omo/notes/fquant-tree/`. No shared source or git index was changed.
The candidate archive is copied to Carrack at
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-fquant/`.
All paths below are relative to those candidate trees:

- `crates/mesh-specialize/kernels/nvptx/{norm_prefill.rs,nvfp4_quantize_ninfer.rs,probes.rs,prefill_fused_quant.rs}`
- `crates/mesh-specialize/src/kernels/candidate_checks.rs`
- `crates/mesh-specialize/src/kernels/cuda/{mod.rs,prefill_fused_quant_trial.rs,stream_forward.rs}`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/{prefill_fused_quant.rs,functions.rs,ops.rs,fp8_swiglu_prefill.rs,nvfp4_swiglu_prefill.rs,fused_norm_fp8.rs,layers.rs,attention_projections.rs}`
- `tools/xtask/src/specialize.rs`

New standalone scripts: `.omo/notes/fquant-run.sh` and `.omo/notes/fquant-gates.sh`.
The latter is also at `RT/helper-fquant-gates.sh`, where RT is the Carrack
worktree path above. Runner is written but not executed or validated.
Saved input templates: `.omo/notes/fquant-inputs/{headbundle2.sh,prefill-cand-ab.sh}`.

## Inventory and design

- GDN hidden -> input norm -> FP8 QKV/Z, plus BF16 A/B gating. The normalized
  BF16 plane is live and must be kept, including NInfer MMA gating.
- Attention hidden -> input norm -> FP8 Q/K/V. At admitted prefill sizes these
  consume quantized inputs only. Candidate shares Q codes/scales across all three
  and omits the normalized BF16 plane.
- GDN/attention output -> residual norm -> MLP gate/up. With admitted fused
  SwiGLU, the input is quantized once, FP8 or NVFP4. Candidate fuses residual add,
  norm, and quantize, omits `post.x`, and skips the later quantizer. Other schedules
  retain the original BF16 path. MLP activation -> down quantization is not a norm
  edge and remains unchanged.
- Kernel retains the exact v2 virtual-lane reduction, BF16 rounding before amax,
  FP8 division and conversion, and shared existing NVFP4 group arithmetic. It
  stages the rounded row in CTA shared memory, never a dead global BF16 plane.
- Opt-in `MESH_SPECIALIZE_PREFILL_FUSED_QUANT=off|on`, default off. Host admission
  is explicit prefill, rows 9..=2048, width 5120, exact v2 norm, noncanonical.
  Lifetimes extend quantized slots to cover early production and final consumers.
- Operator checker implements 64 cases at rows 1, 2047, 2048, 2049, with/without
  residual add, BF16 kept/omitted, FP8 and three NVFP4 scales. Compares residual,
  codes, scales, effective scales, BF16 where kept, and guard bytes. GPU unrun.

## Gate evidence

Carrack `RT/helper-fquant-gates/{fmt.log,tests.log,status.txt}` is copied to
`.omo/notes/fquant-gate-logs/`. `fmt=0`; `tests=101` at compile time. No tests ran.
The serial build-lock script exited before clippy, release build, PTX, or ptxas.
No GPU access or GPU lock acquisition occurred.

Compile errors to fix first:
1. `stream_forward/prefill_fused_quant.rs:116` refers to nonexistent
   `super::prefill_fp8_quantize`; that file is loaded as the private
   `prefill_small::fp8_selection` module. Expose a narrow exact-arithmetic query
   through `prefill_small` instead of duplicating module state.
2. `stream_forward/verify_check/layer00_diagnostic/selected_path.rs:41` needs the
   added `keep_bf16=true` argument to `norm_projection_input`.

## Remaining work

1. Fix those compile errors, inspect all call sites, add arena nonalias tests and
   admission/fallback tests. Audit attention projection fallback consumers and
   post-linear-add norm routes before claiming all paths are safe.
2. Format via apply_patch and resync only the owned archive. Rerun lib tests and
   clippy under `/tmp/mesh-specialize-build.lock`, owned target `RT/tmp/target-fquant`.
3. Build xtask and PTX using the saved headbundle2 recipe, install expected PTX
   register caps, and run CPU ptxas with zero stack/spills required. Gate script
   currently copies raw PTX and still needs the headbundle register-cap handling.
4. Validate runner syntax and JSON selection predicates. Parent alone executes
   operator checks and 7 alternating off/on pairs at both lengths and KV dtypes.
5. Write KNOWLEDGE finding and assembly inventory; generate final `fquant.patch`
   and `fquant.md`. Check application on fresh HEAD and HEAD plus
   `.omo/notes/{mtpops,mtpfc,gdn}.patch`; only asm-inventory conflicts may be excluded.
6. No exactness, runtime safety, performance, or patch-composition claim is verified
   yet. Preserve the failed compile log. Do not promote the flag.
