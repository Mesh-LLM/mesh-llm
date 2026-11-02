# Fused prefill residual-add + RMSNorm + activation quantize

Base HEAD: `f001625a15851426fe10176d58c9947f4cede576`.
Candidate: `MESH_SPECIALIZE_PREFILL_FUSED_QUANT=off|on`, default off.
Class: EXACT by construction. CPU gates pass. GPU operator check, identity and timing
have not been run.
No git index operation, commit, CUDA context, GPU lock, or GPU0 command was run.

Patch: `.omo/notes/fquant.patch` (22 files: 19 code files, plus a KNOWLEDGE finding, a
README row and an asm-inventory entry). Finding:
`crates/mesh-specialize/KNOWLEDGE/findings/prefill-fused-quant-20261030.md`.

## What it does

One `prefill_fused_quant` launch (one 256-thread CTA per row, width 5120) replaces a
v2 prefill norm and the quantize launch that reads its output, on three edges:

- GDN input norm -> FP8 QKV/Z. The BF16 plane is kept because A/B and gating read it.
- Attention input norm -> FP8 Q/K/V. All three projections share one set of codes. The
  BF16 plane is omitted only when Q, K and V are all FP8.
- Post-block residual add + norm -> admitted FP8 or NVFP4 fused SwiGLU prefill. The
  `post.x` plane is omitted and the SwiGLU skips its own quantize.

The norm half reuses the `norm_prefill.rs` body. The FP8 half runs from registers,
because each thread owns the same pairs as in `fp8_quantize_bf16_rows`. The NVFP4 half
stages the rounded row in shared memory and calls
`nvfp4_quantize_ninfer::quantize_group`, which was moved unchanged out of the
standalone entry. The quantizer and norm arithmetic did not change: the reciprocal
quantizer and rsqrt norm are refused at admission.

Runtime admission requires all of the following, otherwise the old path runs:

- explicit prefill, not canonical
- rows 9..=2048, width 5120
- v2 norm schedule, with exact prefill norm and exact FP8 quantizer
- `FUSED_NORM_FP8` off
- aligned pointers

The MLP edge also mirrors the fused SwiGLU admission. A fused MLP edge without a
SwiGLU consumer is a hard error.

## Changes since the checkpoint

- Both compile errors are fixed. The exact-quantizer query is exposed as
  `prefill_small::fp8_quantize_exact()`, and the diagnostic passes `keep_bf16=true`.
- Bug fixed: input norms gather through `row_ids`/token IDs, but the partial kernel read
  `input` by grid row, which would have been wrong for the token-table entry path. The
  kernel now takes an `ids` argument, and the operator check uses reversed IDs.
- Bug fixed: the attention edge omitted BF16 whenever it fused, even if K or V could
  fall back to a BF16-reading projection. BF16 is now omitted only when Q/K/V are all FP8.
- The FP8 epilogue now runs from registers. The shared-memory row is used for NVFP4 only.
- Alignment fallback, w.nvfp4 consistency, and a `fquant_ready` guard were added.
- New host tests: selector parse, row/width admission, alignment fallback, arena
  nonalias at rows 9/16/512/2048 for baseline and reuse-input plans, and lifetime extents.

## CPU gate evidence

Carrack, gate script `.omo/notes/fquant-gates.sh` (= `RT/helper-fquant-gates.sh`). Source
is `RT/helper-fquant`, a fresh `git archive HEAD` with `fquant.patch` (code part) applied.
The code files of `fquant.patch` are byte-identical to the gated patch. Logs are copied
to `.omo/notes/fquant-gate-logs/`. The failed checkpoint logs are kept in
`fquant-gate-logs-checkpoint-failed/`.

| Gate | Result |
| --- | --- |
| `cargo fmt --all --check` | 0 |
| `just with-lld cargo test -p mesh-specialize --lib` | 0: 1834 passed, 0 failed, 1 ignored |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | 0 |
| `just with-lld cargo build --release -p xtask` | 0 |
| PTX (headbundle2 recipe, owned target) + register caps + `parity-ptx` | 0 |
| `ptxas -arch=sm_120a -v` `prefill_fused_quant` | 56 registers, 0 B stack, 0 spill stores/loads, 11264 B smem |

Bundle: `RT/helper-fquant-gates/{xtask,probes.ptx,SOURCE_REVISION,SHA256SUMS}`;
xtask `70c32eea...`, probes.ptx `ffe1c9c1...`.

## Patch composition

`git apply --check fquant.patch` passes on fresh HEAD, on HEAD+mtpops, HEAD+mtpfc,
HEAD+gdn, and HEAD+mtpops+mtpfc+gdn. Nothing was excluded, including
`asm-inventory.md` (`fquant-gate-logs/compose-check.log`).

## Parent command (GPU0)

```bash
EVIDENCE_ROOT=/data/parity4-evidence-20261025/fquant-ab-<date> \
  bash /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/inputs/fquant-run.sh
```

What the script does:

- Takes the GPU0 lock and verifies the bundle checksums.
- Runs the 64-case operator check at rows 1, 2047, 2048 and 2049, against the separate
  launches, byte-compared with guards.
- Runs 7 alternating off/on pairs for each of BF16/FP8 KV at pg19-8k 8192 and its first
  2048 raw IDs, with 2 output tokens.
- Requires identical generated IDs per pair and actual FP8, NVFP4 and kept-BF16
  selections when on (zero selections when off).
- Writes `samples.tsv` and a per-cell median and paired-delta `summary.tsv`.

The script's syntax and jq predicates were checked against synthetic good and bad JSON.
It has not been run.

## Not verified

GPU bit equality, launch safety (memcheck/racecheck), model identity and prefill
speed are all unverified. Do not promote the flag before the parent run.
