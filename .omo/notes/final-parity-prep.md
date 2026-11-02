# Final matched parity matrix: preparation (2026-10-30)

Local HEAD: `42800f62786b2b915dad2aac1e62afd3f611b398` (42800f6278). No git index operation, commit, or GPU
use. Every build ran on Carrack from a fresh `git archive` of that commit.

**Status: every CPU-side precheck of `run-parity.sh` passes, up to (not including) the GPU lock.** The run
is ready to queue with `.omo/notes/final-parity-run.sh`. It cannot reach `complete:true` yet, because 8
required quality rows still have no producer (risk 1).

## Artifacts

| What | Path (Carrack) | Hash |
|---|---|---|
| Source archive | `RT/final-tree-42800f6278/final-tree-42800f6278.tar.gz` (extracted to `tree/`) | `77e4f45f…726666e` (same as local) |
| Ours bundle | `RT/final-bundle-42800f6278/{xtask,probes.ptx,SOURCE_REVISION,SHA256SUMS}` + build.log, ptx.log | xtask `438cc1bb08b5e787bc5bb922ced69c305ed51628902b90417643c1726fb9f18f`, probes.ptx `8ee3dd6c94d7361df1ec545202b10eb3d209e7f57fde8a2a0177fa72e1cd34a8`, SHA256SUMS `291059849d0df5ddc7fbec6f086635073bf53713466df411afa07aec59720b76` |
| NInfer adapter | `RT/final-ninfer-adapter/{ninfer_parity_adapter,.cpp,compile.flags,link.libs,SHA256SUMS}` | adapter `b02e7e894f976bc515a61a1e1529e54d7cb38aeaa98abb602d2c5fb2eaf0db77`, receipt SHA256SUMS `bfd6f54502ffe88d97302027b34ee5c154ff505198faa052ff71ebbaac0f7ac6` |
| ROOT | `/data/parity4-evidence-20261025/final-parity-42800f6278/` | manifest `cc223783…74888f`, commands `9a180904…7ab7971`, quality `442f6956…164622`, quality-provenance `931cc849…ba77be` (all in `ROOT/INPUTS.sha256`) |
| Run script | `.omo/notes/final-parity-run.sh` (copy at `RT/inputs/final-parity-run.sh`) | |
| Generator | `.omo/notes/final-parity-gen.sh` (copy at `RT/inputs/`); it calls `RT/inputs/final-parity-plan.sh` = `.omo/notes/parity-plan.sh` (sha `f73fdfa1…`) | |
| Precheck | `.omo/notes/final-parity-precheck.sh` (copy at `RT/inputs/`) | |
| Local copies of outputs | `.omo/notes/final-parity-prep/` | |

`RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`. In the hash table, `…` abbreviates a hash; the full hashes are in `ROOT/INPUTS.sha256` and the local copies.

### Builds

- **Ours bundle:** follows the `RT/inputs/headbundle2.sh` recipe in its own target dir (`RT/tmp/target-final-42800f6278`) under `flock /tmp/mesh-specialize-build.lock`. Build log result: `HEADBUNDLE build=0 ptx=0`. It applied 3 `.maxnreg` caps and `sha256sum -c` passes. It was launched as the systemd user unit `parity-finalbuild2`, which is now inactive.
- **NInfer adapter:** built with the committed `build-adapter.sh` from the archive (the 60197e8029 capacity-pinning adapter source, sha `af2cf14c…`), using `NINFER_ADAPTER_OUTPUT_DIR=RT/final-ninfer-adapter`. It is an out-of-tree compile and link against the existing pinned build `ninfer-dev-2c94555b/build/rtx5090-dev`.
  - The pinned checkout was not modified: HEAD is `2c94555b`, `git status --porcelain` is empty, and the script checks this before and after.
  - The adapter binary is byte-identical to `RT/helper-adapter-cap` (same 4 hashes).
  - `ninfer-qwen38` was not touched.

## How ROOT was generated (`final-parity-gen.sh`)

1. It verifies both `SHA256SUMS`, `SOURCE_REVISION == REV`, and that the NInfer pin is clean.
2. **manifest.json** is the committed `KNOWLEDGE/evidence/parity4-20261025/parity-manifest-default-quality.json` from the archive, with only the build identities replaced.
   - Inherited unchanged: claim, `speculative_identity: "quality"`, statistical contract and `stats_source_sha256 7ac864af…`, 7 pairs, the 35 cells (prompts, capacity 40960, chunk 2048, graph auto, no prefix identity, 256 outputs), and 68 `required_quality` keys.
   - `ours`:
     - `source_revision`: the full HEAD SHA.
     - `source_tree_sha256 d204ca0c…89e7`: same convention as `run-current-integrated-regression.sh`, i.e. the sha256 of the sorted, null-delimited `sha256sum` listing of `*.rs` under `crates/mesh-specialize/{src,reference}` + `tools/xtask/src` of the archive.
     - `build_receipt_sha256`: sha of the bundle's `SHA256SUMS`.
     - `executable_sha256`, `ptx_sha256`: the bundle's xtask and PTX.
   - `ninfer`:
     - `source_tree_sha256 e7c0f3ac…`: `git archive HEAD | sha256sum` of the pin.
     - `build_receipt_sha256 bfd6f545…`: the adapter `SHA256SUMS`, which `ninfer_bench.rs::verify_adapter` requires.
     - `executable_sha256`: the same xtask, because it launches `parity-bench-ninfer`.
     - `ptx_sha256 0d63608e…`: `libninfer_engine.a`, the existing convention.
   - Model, tokenizer, GPU UUID, and driver `13040` are unchanged. I re-checked them against fresh raw reports (`fiverow-20261030b/*.json`) and `nvidia-smi -L`.
3. **commands.json** comes from `parity-plan.sh gen`: 490 jobs, pair-major, with even pairs running ours first. It contains literal absolute paths to the final bundle, PTX, adapter, `ninfer-dev-2c94555b/build/rtx5090-dev/lib:/opt/cuda/targets/x86_64-linux/lib`, and job tmp `RT/tmp/final-parity-42800f6278-jobs`. The env vector is the same one used by earlier manifests (`MESH_SPECIALIZE_CANONICAL_TARGET=off`, graphs auto, stream rows 2048, `raw-ids-v2`).
4. **quality.json** has 60 NLL rows (all `kind=nll` keys) and is built by the embedded Python. **quality-provenance.json** maps each row to its comparison and manifests.

### How quality.json is derived

Row format is the same as the 2026-10-29 `quality-json.md`:

- `control`, `candidate`, `tail_loss_fraction`, and `targets` come from the comparison's `overall` or `domains[d]` values.
- `reference` is the NInfer mean NLL (overall, or the matching stream's value).
- `logits_sha256` and `repeated_logits_sha256`:
  - Domain rows use the per-stream `full_logits_sha256` of the `on` and `repeat` manifests.
  - Overall rows use the sha256 of the 4 stream hashes, each followed by `\n`, in stream-id order.
- `raw_output_sha256` is the sha of the comparison file.
- `dispatch_count` is `stream_forward.head_schedule.selected_mma`.
- `source_sha256` is the join to the ours `source_tree_sha256`.

The generator asserts, for every row: verdict PASS, `score_record_repeatable`, a mode match, context and stride, and the artifact sha.

Source per KV and window, chosen so the rows measure the **current default stack**:

| Rows | Evidence | Why it represents HEAD |
|---|---|---|
| BF16 512/4096/8192, verify + decode (30) | `/data/…/vattn-nll-20261030` (`ENVSPEC=MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=on`, PTX `3e7bc0cd`) | Covers the **CHANGED** default 88e269f4eb (BF16 verify attention grouped MMA). Candidate vs exact control: -0.45..-0.50%; repeats are byte-identical. The promotion note is `verify-attention-mma-promotion-20261030.md`. |
| FP8 512/4096 (20) | `/data/…/quality-fp8-default-20261029` (PTX `403f1c82`) | Verify attention MMA never runs with FP8 KV: 17d4fcc102 auto selects it only for BF16. |
| FP8 8192 (10) | `/data/…/quality-fp8-8192-candidate-20261029` (PTX `420137bf`) | Same. Its comparison files are byte-identical to the committed `quality-fp8-context8192-{verify,decode}-comparison.json` (b74cca4642). |

The other **CHANGED** default, **2094d80696 (MTP draft FC tiled Q8 MMA)**, cannot move NLL rows, because NLL scoring runs the target model only. Its evidence, `mtpfc-nll-20261030` BF16 512 (verify -0.4596%, decode -0.4554%, i.e. delta vs default 0.000 pp; sha in provenance), is recorded in `quality-provenance.json.mtp_fc_mma_2094d80696`. Its quality evidence is acceptance-neutrality (first IDs identical 30/30, rounds 98/97).

All other defaults promoted since these runs are **EXACT**, per the evidence in their commit messages, so they cannot change logits:

- 40bf99b263: FP8 SwiGLU Bulk (bit-exact operator).
- a96acf789a: selective zeroing.
- 4695d9d591: FP8 prefill producer-warp mainloop (bitwise, IDs 28/28).
- 6aec9da837: MTP wide norms (exact norm arithmetic).
- ddf91df6d5: fused prefill quant (bitwise codes and scales).
- 040104b47b: FP8 verify V vector (exact, IDs identical).
- e7f863fe14 and 17d4fcc102: host-side fixes.
- 5a042c3e62..42800f6278: dead-code removal, with PTX identity gated.

## Precheck output (Carrack, CPU only)

Invocation: `PRECHECK_ONLY=1 bash RT/inputs/final-parity-run.sh`, with the same exported env as the real run. Full log: `RT/tmp/final-parity-precheck.out`, local copy `.omo/notes/final-parity-prep/tmp_final-parity-precheck.out`.

```
xtask/probes.ptx/SOURCE_REVISION: OK; adapter 4 files: OK; ROOT INPUTS.sha256 4 files: OK
== 1. run-parity.sh preflight (up to, not including, the GPU lock)
RUN_PARITY_PREFLIGHT_PASS
PARITY_PLAN_STRUCTURE_OK jobs=490
ADAPTER_RECEIPT_OK .../final-ninfer-adapter/ninfer_parity_adapter
(every executable/artifact/ptx/adapter path in commands.json exists: 4 unique)
GATE verdict=INCOMPLETE failures=0 incomplete=393
   245 missing pair N / 35 insufficient qualification pairs / 3x35 missing required metric pairs  (GPU fills these)
   8 missing quality row (see risk 1)
ADMISSION_DRY_RUN_OK jobs=490   (real parity-run admit() over all 490 jobs, stub executable, stopped at job 0 receipts)
FINAL_PRECHECK_PASS
```

Step 1 runs the `run-parity.sh` text verbatim, from the archived copy (sha `51491466…`, identical to local), up to the `exec 9>/tmp/mesh-specialize-gpu0.lock` line. The only change is that its EXIT trap is replaced so that no `ROOT/parity.json` gets written. That covers:

- env presence, absolute paths, and executable/readable checks;
- the NInfer pin and `EXPECTED_NINFER_HEAD`;
- that the three frozen files exist;
- the full `jq` manifest predicate: claim, 7 pairs, ours xtask and PTX hashes, ninfer executable and revision, 35 cells, 256 outputs, capacity 40960, chunk 2048, graph auto, no prefix identity.

I also ran negative controls on scratch copies (`final-parity-prep/adversarial-preflight.out`):

| Case | Result |
|---|---|
| Wrong ptx hash in the manifest | rejected |
| `PTX` env pointing at another file | rejected |
| Wrong `EXPECTED_NINFER_HEAD` | rejected |
| `parity.json` already present | rejected |
| Clean copy | rc=0 |

The GPU lock file mtime is unchanged at 17:17:32.

## Running it

`systemd-run --user --unit=parity-final --working-directory=$RT -p MemoryMax=48G /usr/bin/bash -c "bash inputs/final-parity-run.sh > tmp/final-parity.out 2>&1"`

The script exports `OURS_XTASK`, `PTX`, `NINFER_XTASK`, `EXPECTED_NINFER_HEAD`, `NINFER_SOURCE_ROOT`, and `GPU_LOCK_WAIT=86400`, re-verifies all checksums, then calls the archived `run-parity.sh ROOT`. It blocks on the GPU lock behind the units currently queued: dead, pdl2, pdlv, san5, splitk3, splitkstop. comfyui-mcp is currently off, as `run-parity.sh` requires.

**Expected runtime: about 5-6 h (range 4-8 h).** This is an estimate; a full 490-job matrix has never run.

- The matrix is 490 serial processes, and each one loads the 23.7 GB artifact.
- From recent jobs:
  - An NInfer adapter request takes about 10-16 s end to end (adapter-cap A/B).
  - An ours 8K MTP4 qwen-model-bench takes about 60 s (fiverow pairs).
  - The 106/512 cells are shorter; the 32767 cells are longer (prefill about 3 s, larger KV).
- Roughly: 245 ours jobs × 45-75 s ≈ 3-5 h, plus 245 NInfer jobs × 15-30 s ≈ 1-2 h.
- Disk: receipts are small, and `/data` has 101 GB free.

## Open risks

1. **8 required quality rows have no producer, so the run will finish `complete:false`, `verdict:INCOMPLETE`, and `run-parity.sh` will exit nonzero, even if every timing cell passes.** The missing rows are:
   - generation bf16/fp8 mtp4 `256-token-continuation`;
   - `unbound-task`, `unbound-operator`, `unbound-state`, `unbound-memcheck`, `unbound-synccheck`, `unbound-racecheck`.

   They are inherited placeholder keys from the committed manifest. The `run-parity.sh` preflight does not check them, which is why the prechecks pass. Before the run, either produce these rows and regenerate quality.json with a new ROOT, or change the keys in the committed manifest. Some of these can be bound to existing evidence: sanitizer rows from vattnfix3/san2..san5, the operator row from operator.json, the state row from the paged fork proof. The generation rows can be derived after the run from the ours off/mtp4 receipts. This is a contract decision for the parent.
2. **NLL rows join the final source tree but were scored with earlier bundles**: PTX `3e7bc0cd`, `403f1c82`, `420137bf`, not `8ee3dd6c`. Two specific gaps:
   - The BF16 rows used the *pre-barrier-fix* verify-attention MMA bundle. The fix was shown ID-identical in 3/3 pairs at the same speed, but NLL was not re-scored.
   - The FP8 rows predate the EXACT promotions listed above.

   The argument that these rows still represent HEAD rests on the EXACT classifications. A fresh scoring with the final bundle would remove this caveat; it is about 1.5 GPU-h per KV.
3. The fastest profile is still the inherited placeholder (fp8 / MTP4 / optimized head). No measured fastest selection exists.
4. The `commands.json` env vector and MTP1 selection are inherited and have not been smoke-tested with this bundle. A one-slot `parity-run` smoke would catch a startup failure before the 5 h run burns through.
5. `ninfer.ptx_sha256` (static library hash) and the tokenizer hash follow conventions rather than fresh derivations, as before.

The QA matrix is in `.omo/notes/final-parity-prep/st_01a18eb6-manual-qa.md`.
