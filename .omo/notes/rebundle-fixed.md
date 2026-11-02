# Rebundle on e7f863fe14 (FP8 startup fix), 2026-10-30

Both candidate bundles were rebuilt on a fresh `git archive` of local HEAD
`e7f863fe144c9a8e1fdb0fb124755c45efa0beda`, and every CPU gate passes. Nothing touched the GPU.
No git index operations were run.

## Conflict resolution

There were none. On the HEAD archive:
- `splitk.patch` (sha256 `acde561a...`) applied cleanly with `git apply`. That includes
  `KNOWLEDGE/asm-inventory.md`, so it needed no hand-merge.
- `mtpops-rebased.patch` (sha256 `c97b1849...`) applied with two line offsets (+6 and +1)
  and no fuzz. There were no `.rej` or `.orig` files.

## Split-K: `RT/helper-splitk2` -> `RT/helper-splitk2-gates`

Gate script: `RT/helper-splitk2-gates/splitk2-gates.sh`. It is `splitk-gates.sh` with only
SRC, OUT and the target dir (`tmp/target-splitk2`) changed. Console: `EXIT=0`,
`SPLITK_GATES_PASS`. Every entry in `status.txt` is 0.

| Gate | Result |
| --- | --- |
| `cargo fmt --all --check` | pass (empty log) |
| `just with-lld cargo test -p mesh-specialize --lib` | 1837 passed, 0 failed, 1 ignored |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | pass. The only warnings are pre-existing Cargo manifest warnings. |
| release xtask build | pass |
| NVPTX build + headbundle2 maxnreg caps | pass |
| `parity-ptx` export + `ptxas -arch=sm_120a -v` | pass |
| changed entries | 0 stack and 0 spill on all four. `triple_partial` uses 210 regs, `triple_reduce` 40, `tail_partial` 206, `tail_reduce` 40, the same as the 2094d80696 build. |

`SOURCE_REVISION`: `e7f863fe144c9a8e1fdb0fb124755c45efa0beda + splitk.patch sha256 acde561a1d83229426da0e2f53e98096160e6591e7709774a628e31822d3d982`.

`SHA256SUMS` verifies with `sha256sum -c`:
- xtask `f1c10442...`
- probes.ptx `e60cbfda...`
- transformed.ptx `ef4af630...`
- cubin `300b202f...`

The PTX, transformed PTX and cubin are byte-identical to the 2094d80696 split-K bundle, so
the two new HEAD commits change only host code. Only the xtask hash moved.

Run script: `RT/inputs/splitk2-run.sh`. It is `splitk-run.sh` plus one comment line, with the
BUNDLE default set to `RT/helper-splitk2-gates`. It passes `bash -n` and uses a blocking
`flock 9` on `/tmp/mesh-specialize-gpu0.lock`.

## MTP small-ops: `RT/helper-mtpops3` -> `RT/helper-mtpops3-gates`

Gate script: `RT/helper-mtpops3-gates/build.sh`. It is `mtpops2-build.sh` with these changes:
- the paths and target dir point at mtpops3 (`tmp/target-mtpops3`);
- it also copies `SOURCE_REVISION` and the patch into OUT before hashing.

Console: every gate prints `GATE_PASS`, then `MTPOPS3_GATES_PASS` and `EXIT=0`.

| Gate | Result |
| --- | --- |
| fmt | pass (empty log) |
| test | 1834 passed, 0 failed, 1 ignored |
| clippy `-D warnings` | pass |
| release xtask build, NVPTX + caps, `ptxas --warn-on-spills` | pass |
| resources | all 5 MTP entries have 0 stack and 0 spill |
| SASS barrier check (re-run on the new cubin) | 5 entries, each with `barriers=5 predicated=0`. All 25 are unpredicated `BAR.SYNC`. |

The SASS barrier check covered `attention_split_fine_bf16_mma`, `_position`,
`fp8_kv_verify_v2_merge`, `mtp_embedding_norm_wide` and `mtp_residual_norm_wide`.

ptxas reports spill warnings for five other entries: `fp8_kv_grouped_mma_kernel(_position)`,
`fp8_a16_shared_tokens_r80`, `attention_prompt_fp8_mma_k_rotated` and
`attention_prompt_bf16_tiled`. They are identical to the mtpops2 log, so they predate this work.

`SOURCE_REVISION`: `e7f863fe144c9a8e1fdb0fb124755c45efa0beda + mtpops-rebased.patch sha256 c97b1849594644bf070e92e008d1731b76987835bffe0b3385d1482d8e7776be`.

`SHA256SUMS` verifies:
- xtask `485cb6dc...`
- probes.ptx `11c5eb20...`
- cubin `26388627...`

Run script: `RT/inputs/mtpops3-run.sh` (local copy `.omo/notes/mtpops3-run.sh`). It passes
`bash -n`, uses a blocking `flock 9` on the GPU0 lock and requires an absolute `EVIDENCE_ROOT`.
- It verifies `SHA256SUMS` first.
- It drops the operator checks, all 6 sanitizer rows and the BF16 pairs.
- It runs only `ops-fp8-{0..6}-{off,on}`, with alternating order and
  `MESH_SPECIALIZE_MTP_DRAFT_FP8_KV=on`.
- It keeps the mtpops2 per-run admission, summary and identity checks: IDs, rounds and
  acceptance must be equal for each pair.
- The summary gate is now `length==2` (ops/fp8 x off/on) with 7 deterministic runs each.
- The pass line is `MTPOPS3_FP8_PAIRS_PASS`.

Local evidence copies are in `.omo/notes/rebundle-fixed-evidence/`.
