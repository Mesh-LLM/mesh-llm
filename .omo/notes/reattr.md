# reattr: verify-round reattribution of HEAD e7f863fe14 vs NInfer (prepared, not run on GPU)

## Deliverables

| File | Local | Carrack copy |
| --- | --- | --- |
| GPU run script (parent runs it) | `.omo/notes/reattr-run.sh` | `RT/helper-reattr-run.sh` |
| Attribution script | `.omo/notes/reattr.py` | `RT/helper-reattr.py` |
| Bundle build script | `.omo/notes/reattr-build.sh` | `RT/helper-reattr-build.sh` |
| HEAD bundle | n/a | `RT/helper-reattr-gates/` |
| Offline validation output | `.omo/notes/reattr-validate/` | `RT/tmp/reattr-validate/` |

`RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`. The sha256 of each local file matches its
Carrack copy (`reattr-validate/remote-copies.sha256`).

## HEAD bundle

`git archive e7f863fe144c9a8e1fdb0fb124755c45efa0beda` was extracted into `RT/helper-reattr/`. It was
built under `flock /tmp/mesh-specialize-build.lock` with `CARGO_TARGET_DIR=RT/tmp/target-reattr`, which
was seeded from a copy of `target-readchain` for incremental reuse. The build follows the
`RT/inputs/headbundle2.sh` steps exactly: xtask release build, the NVPTX build, and the `.maxnreg` perl
patch.

- `REATTR_HEADBUNDLE build=0 ptx=0` (`reattr-validate/bundle-build.out`). Cargo recompiled
  `mesh-specialize` and `xtask` from the new tree.
- SHA256SUMS: xtask `25e00ba1...be13`, probes.ptx `7334e566...846c`. `SOURCE_REVISION` is
  e7f863fe14, and `sha256sum -c` passes.
- The PTX contains `attention_split_fine_bf16_mma_position`, `native_mtp_q8_fc_mma`,
  `fp8_a8_swiglu_prefill_tma_t128r256`, and `fp8_kv_verify_v2_merge`. It is byte-identical to the
  `helper-readchain-head-bundle` PTX (2094d80696). That is expected, because 2094d80696..HEAD changes
  host code only.
- The xtask differs from the readchain bundle. Only this tree contains the e7f863fe14 token-chain
  zeroing (`device_tokens.rs:124`); `helper-readchain-head` does not. That is why I did not reuse the
  readchain bundle.

## What reattr-run.sh does

1. It requires an absolute `EVIDENCE_ROOT`, which must not already exist, and then blocks on
   `flock /tmp/mesh-specialize-gpu0.lock`. It checks the bundle revision and SHA256SUMS, refuses to
   run if `comfyui-mcp` is up, and records input hashes.
2. It captures our side with the same settings as the committed reattribution
   (`RT/inputs/ours-nsys-verify.sh`). It clears every `MESH_SPECIALIZE_*` variable, then sets
   stream execution, max rows 2048, canonical target off, raw-ids-v2 timing, mtp4, stop none, and
   decode/verify graphs auto. It runs `qwen-model-bench` on `pg19-8k.txt` with 256 outputs,
   1 repetition, and capacity 40960, under
   `nsys --cuda-graph-trace=node --sample=none --cpuctxsw=none`. It does this for BF16 and then
   FP8, followed by sqlite export and kernel stats. HEAD defaults apply: grouped-MMA verify
   attention on BF16 (auto), MMA draft FC, and FP8 SwiGLU bulk TMA.
3. For NInfer it reuses `/data/parity4-evidence-20261025/ninfer-nsys-node-mtp4-8192-20261029`.
   It recaptures into `$EVIDENCE_ROOT/ninfer` with the `RT/inputs/ninsys-node.sh` settings (plus
   the sqlite export) only if any of `{bf16,fp8}.{sqlite,json}` is missing or empty.
4. It releases the GPU lock and then runs
   `python3 RT/helper-reattr.py run --ours $OUT/ours --ninfer <dir> --out $OUT/attribution`.
   It exits 3 if any kernel is UNMAPPED; the outputs are still written.

## What reattr.py measures

The role mapper, NInfer window rule, round-count assertions and accounting are copied verbatim
from f001625a15 `verify-reattribution.py`. The script does not load the locally modified
`verify-attribution.py`, which was read but left untouched. Additions:

- **Automatic window for our engine.** The window starts at the end of the first
  `greedy_bf16_finish` after the last draft-prompt K/V work (`native_mtp_q8_projection_kv_*`, or a
  KV append with grid >= 256). It ends at the last `greedy_bf16_finish`. This reproduces the audited
  committed bounds exactly for both KV types, so new traces need no hand-audited `VERIFY_WINDOWS`.
  `VERIFY_WINDOWS` still overrides it.
- **Operator groups.** The 41 roles roll up into: verify attention; GDN recurrence/prepare/control/fold;
  projections by family (GDN QKV/Z+out, attention QKV+out, MLP NVFP4, MLP FP8); activation
  quantize; target norms/residual; LM head; sampling/greedy/verify control; MTP draft Q8
  projections; MTP Q4 proposal head; MTP draft attention; MTP draft norms/residual/SwiGLU/embedding.
- **Gap ledger.** It partitions `span minus kernel UNION` into four kinds:
  - intra-graph node gaps: the same graph launch, judged by matching graphId and correlationId.
  - graph launch boundary gaps.
  - eager launch gaps.
  - window edge.

  Each kind reports count, ms/round, mean us, and the portion covered by copies or memsets. The 12
  largest non-intra-graph transitions are listed by bounding roles. The partition sums to
  span-UNION exactly; this is checked during validation.
- **Copy and memset breakdown** by HtoD, DtoH and DtoD.
- **Output.** `attribution.json` holds everything, including the exact kernel inventory.
  `attribution.md` holds the group ranking (top gaps first), accounting, gap ledger, the ranked
  role table and the inventory.

## Offline validation (passed)

Command (Homebrew Python 3.13 locally; Carrack python3 3.14 gives the same result):

```sh
python3 .omo/notes/reattr.py validate \
  crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/verify-round-reattribution-20261030.md \
  --ours /tmp/verify-reattribution/ours --ninfer /tmp/verify-reattribution/ninfer \
  --out .omo/notes/reattr-validate
```

The inputs are the committed traces. The local sqlite sha256 values equal the Carrack originals in
`ours-nsys-verify-mtp4-8192-20261029-DxJYXx` and `ninfer-nsys-node-mtp4-8192-20261029`.

```
bf16: windows ours [74998054677, 76773584655] ninfer [8217388036, 9728574903]; rounds 98/90
fp8: windows ours [62892669629, 64417107500] ninfer [7324610769, 8683036836]; rounds 89/82
checked 294 committed values + calls; max |diff| = 0.000000500 ms/round; VALIDATION_PASS (tolerance 0.01)
```

The check covers 294 values: every role's ms/round for both engines plus the delta, every
accounting row, and per-role call counts, all compared for equality. The maximum difference is
the committed table's 6-decimal rounding. The kernel inventory (427 entries) is identical to the
committed report after grid formatting. The automatic windows equal the audited committed
windows. Unmapped kernels: none.

The baseline group ranking on these old traces is a sanity check, not a new finding.
- BF16: verify attention +0.748, MTP draft small ops +0.247, MTP draft attention +0.160,
  MLP NVFP4 +0.100, target norms +0.082, eager gaps +0.040, graph-boundary gaps +0.038.
- FP8: MTP draft small ops +0.246, graph-boundary gaps +0.094, target norms +0.082,
  MLP NVFP4 +0.078, MTP draft attention +0.077.

## Caveats for the parent

- The new HEAD kernels map without changes to the mapper:
  - `attention_split_fine_bf16_mma_position` maps to Attention partial.
  - `fp8_kv_verify_v2_merge` maps to Attention merge.
  - `native_mtp_q8_fc_mma` maps to MTP projections FC.
  - FP8 SwiGLU bulk TMA and the FC MMA run only in prefill, which is outside the window.
- A draft-side `fp8_a8_swiglu_prefill_tma_*` launch inside the window would show as UNMAPPED, and
  the script would exit 3. That would mean the window scope changed; it is not a mapper bug.
- `RT/tmp/target-reattr` (about 1.8 GB) and `RT/helper-reattr/` remain on Carrack. Delete them
  if space matters: /home is at 86%.
- No git index operation or commit was made, and nothing touched GPU0.
