# MTP operators: delivery and execution report

All retained candidates have **zero stack and zero spills**, and the final
offline gate sequence passed. The measured MTP gaps are not yet closed by
runtime evidence. GPU0 was not accessed and its lock was not acquired.
The parent runner contains the required GPU checks and alternating trials.

## Artifacts

- `.omo/notes/mtpops.patch`: combined patch against HEAD
  `f001625a15851426fe10176d58c9947f4cede576`. Includes **vattn.patch** as a
  dependency; apply once to that HEAD, not after separately applying vattn.
  `git apply --check` passes in the pristine HEAD archive. No index operations
  or commits were performed. Shared product source remains untouched.
- `.omo/notes/mtpops-run.sh`: parent-only runner; requires a fresh absolute
  `EVIDENCE_ROOT`, acquires `/tmp/mesh-specialize-gpu0.lock` before GPU work,
  runs independent operators, then seven alternating pairs for norms in
  BF16 and FP8 and attention in BF16 only: 42 model runs, pg19-8k, 256 outputs,
  capacity 40960. Records IDs, rounds, draft/verify/teacher/wall ms per round
  in `*-summary.json`. EXACT norms require cross-arm ID/acceptance equality;
  attention records cross-arm identity and requires within-arm determinism.
- `.omo/notes/mtpops-gates/`: full host, PTX and ptxas logs and SHA256SUMS.
- `.omo/notes/mtpops-gates.sh` and `mtpops-ptxas.sh`: CPU-only gate recipes.
- Knowledge finding included in the patch:
  `crates/mesh-specialize/KNOWLEDGE/findings/mtp-operators-20261030.md`.
  It contains geometry, bytes, counts, teacher-work analysis and source refs.

Own Carrack archive: `RT/helper-mtpops`; bundle: `RT/helper-mtpops-gates/`.
RT is `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`.
Cargo used only that archive, `RT/tmp/target-mtpops`, and the build lock.

## Selectors and decision

`MESH_SPECIALIZE_MTP_OPS=off|on` selects register-held D5120 native MTP
norms for rows 1..5, eager and captured graph. Default off. EXACT expected:
same lane-to-column mapping, reduction tree, separate rounded FP32
operations, and BF16 conversion. Existing independent scalar tolerances
are retained, with all BF16/FP32 output bytes additionally compared to
baseline and repeated launches. Residual-add and SwiGLU are left alone:
the trace shows they are already about 0.94 us/call combined, while the
embedding/residual norms average 11.75/14.57 us. The aggregate hid this.
The repaired entries are `mtp_embedding_norm_wide` and
`mtp_residual_norm_wide`, both in `mtp_norm.rs`. Every twenty-element
array is indexed only by compile-time literals from the existing unroll
macro. The old general-width `embedding_norm_bf16_wide` remains untouched
and is no longer the MTP candidate.

`MESH_SPECIALIZE_MTP_ATTENTION=off|on` is independent and default off.
BF16 reuses vattn's 128-thread, shared-Q grouped MMA and natural merge
for draft/teacher rows 1..5. This is **not** the exact NInfer 64-thread
two-KV-warp geometry: BF16 V and high+low probabilities preserve the
existing oracle precision budget. The FP8 experiment was withdrawn after
both the original and smaller-live-state loop-order attempt spilled.
All four FP8 candidate entries, their selector dispatch and standalone
operator wrapper were removed. FP8 eager and graph paths use the original
partial and reducer, even with this selector on. Changing BF16 merge
reduction order makes B CHANGED.
Execution reports expose `mtp_ops` and `mtp_attention` with arithmetic
classes and scope. No default is promoted.

The teacher confounder is resolved at the dataflow level, not removed:
prefix teacher rows need only K/V, but the final row's hidden and proposal
seed the next round. Our batched C8 arithmetic and the existing KV helper's
small-row C4 fallback are not a proved exact interchangeable boundary.
Deleting the full teacher forward would break the seed. A prefix-only
teacher rewrite was rejected for this patch; no teacher speedup is claimed.
The rejected mtpdec live-column staging experiment was not repeated.

## Validation and negative evidence

- `cargo fmt --all --check`: exit 0.
- `just with-lld cargo test -p mesh-specialize --lib`: exit 0; 1831 passed,
  zero failed, one existing ignored test.
- `just with-lld cargo check -p mesh-specialize -p xtask`: exit 0.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`: exit 0.
- Release xtask and SM120a PTX, using `RT/inputs/headbundle2.sh`'s absolute
  nightly toolchain recipe and original two generated register caps: exit 0.
- CPU-only driver PTX export and CUDA 13.4.92 ptxas: exit 0.
- Parent/build/assembly scripts `bash -n`: exit 0. Selector LSP: no errors;
  several broader LSP requests were cancelled. Carrack compiler and Clippy
  provide the completed host diagnostics. Bash LSP is unavailable.

The resource gate explicitly checks all five retained entries for zero
stack and zero spill stores/loads. `candidate-resources.txt` is copied
into the parent benchmark evidence. Resource numbers appear in the final
table below; successful assembly alone no longer satisfies the gate.

Final CUDA 13.4.92 `ptxas -arch=sm_120a -v` results:

| Entry | Registers | Stack bytes | Spill stores / loads | Shared bytes |
| --- | ---: | ---: | ---: | ---: |
| `mtp_embedding_norm_wide` | 105 | 0 | 0 / 0 | 1024 |
| `mtp_residual_norm_wide` | 80 | 0 | 0 / 0 | 1024 |
| `attention_split_fine_bf16_mma` | 207 | 0 | 0 / 0 | 49152 |
| `attention_split_fine_bf16_mma_position` | 207 | 0 | 0 / 0 | 49152 |
| `fp8_kv_verify_v2_merge` | 40 | 0 | 0 / 0 | 2048 |

Despite its historical name, `fp8_kv_verify_v2_merge` is the shared natural
merge retained for this BF16 candidate, not an FP8 partial experiment.

Negative evidence is preserved in `mtpops-gates/initial/ptxas.log` and
`mtpops-gates/compact-attempt/ptxas.log`. Initial FP8 M1 had 104-byte
stack and 104/120-byte spills; multirow had 272-byte stack and 268/288-byte
spills. Finishing QK fragments and PV channel pairs separately did not
fix it: M1 112-byte stack and 112/128-byte spills; multirow by-value
272-byte stack and 272/292-byte spills; positional 288-byte stack and
288/304-byte spills. Those entries are not retained. The norms' original
96/160-byte stacks were eliminated by literal indexing.

Seven pre-existing NVPTX warnings in untouched FP8 tile/Q8 instruction
files and manifest warnings remain in logs. GPU operators, sanitizer
checks, graph replay, model IDs, quality and paired speed are **NOT RUN**.
Miri cannot interpret CUDA/NVPTX inline assembly. The changed paths stay
within existing semantic modules; no dependency or generic abstraction
was added. The patch includes all independent operator checks rather
than treating successful compilation as correctness evidence.

Bundle SHA-256:

```text
xtask      427d05856a3372823a9af7951a4cef69f6119205f6d3a4790eee88d974f48f37
probes.ptx 41008c3a9312b0d93f4fc85070d75d373fd820fc6ba02cf8214a6c0236c6101c
```

Parent invocation (not executed by this helper):

```bash
EVIDENCE_ROOT=/data/parity4-evidence-20261025/mtpops-NEW-RUN \
  bash /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-mtpops-gates/mtpops-run.sh
```

Verify-path quality and sanitizer qualification remain necessary before
any CHANGED attention promotion. Host phase times are not Nsight kernel
attribution; the runner preserves both rather than subtracting them.

## Rebase onto 88e269f4eb (fixed grouped kernel), 2026-10-30

- `.omo/notes/mtpops-rebased.patch` (sha256 `c97b1849...76be`) applies to
  `git archive 88e269f4eb` and holds only the mtpops delta. It was computed as
  (f001625a15 + mtpops.patch) minus (f001625a15 + vattn.patch), then applied to
  HEAD. Everything vattn.patch contributed is dropped. The patch does not touch
  `kernels/nvptx/attention_split_mma.rs`: mtpops's only edit there was a removed
  blank line, which I dropped. The gated tree's kernel matches HEAD byte for byte
  (sha256 `ce455db3...`). The only manual fix was the KNOWLEDGE README row, whose
  context had changed in HEAD. The finding now names the new base.
- Both MTP selectors still default off (`mtp_ops::tests::selectors_default_off_and_reject_unknown_values`).
- Gates ran in a fresh `git archive HEAD` plus the patch at `RT/helper-mtpops2`,
  using `CARGO_TARGET_DIR=RT/tmp/target-mtpops2` under the build lock, through
  `mtpops2-build.sh`. Logs are in `RT/helper-mtpops2-gates/` and mirrored in
  `.omo/notes/mtpops2-gates/`. Results: fmt PASS. lib tests PASS (1831 passed,
  0 failed, 1 ignored). clippy -D warnings PASS. Release xtask PASS. PTX
  (headbundle2 recipe and maxnreg caps) PASS. `ptxas -v --warn-on-spills`
  PASS. The resource gate shows 0 stack and 0 spill bytes for
  `mtp_embedding_norm_wide` (105 regs), `mtp_residual_norm_wide` (80),
  `attention_split_fine_bf16_mma[_position]` (208/208) and
  `fp8_kv_verify_v2_merge` (40). The five pre-existing spilling kernels are
  unchanged.
- SASS (`cuobjdump -sass`, `sass-barriers.txt`): each of the five entries the
  MTP selectors launch has 5 `BAR.SYNC` and 0 predicated barriers. The grouped
  entries' offsets (0x0e40/0x1f20/0x2690/0x2840/0x43a0 and
  0x0e50/0x1f30/0x26a0/0x2850/0x43b0) match the vattnfix bundle. The old
  `@P4`/`@!P4 BAR.SYNC` pair is gone.
- Bundle: `RT/helper-mtpops2-gates/{xtask,probes.ptx,probes.cubin}`, with
  xtask `40bf9970...`, probes.ptx `aee9ebae...` and probes.cubin `d8b55187...`
  (full hashes in SHA256SUMS).
- `mtpops2-run.sh` (parent-only, staged at `RT/helper-mtpops2-gates/mtpops2-run.sh`)
  defaults to that bundle and leaves verify attention MMA at its new default
  (on) in both arms. That makes the off-arm baseline today's default, which is
  correct. After the operator checks, it runs synccheck, racecheck (filtered to
  `kns=mtp_` and `kns=attention_split_fine_bf16_mma`) and memcheck on the
  vattnfix-eager qwen-prefill-boundary-check case for graph auto and off. These
  use MTP_OPS=on, MTP_ATTENTION=on and DECODE/VERIFY_GRAPH set to the case's
  graph, with all other MESH_SPECIALIZE_* unset. A sanitizer verdict needs rc 0
  and case passed true, plus "RACECHECK SUMMARY: 0 hazard" for racecheck or
  "ERROR SUMMARY: 0" for the other tools. Any sanitizer failure stops the run
  before the 42 model pairs.
- NOT RUN (GPU0 off limits for helpers): the operators, sanitizers and pairs.
  Invocation:
  `EVIDENCE_ROOT=/data/parity4-evidence-20261025/mtpops2-NEW bash RT/helper-mtpops2-gates/mtpops2-run.sh`.
