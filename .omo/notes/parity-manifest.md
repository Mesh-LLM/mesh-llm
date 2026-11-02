# Frozen 35-cell parity manifest: validation and gaps (2026-10-29)

Files (all under `.omo/notes/`):

| File | sha256 | What |
|---|---|---|
| `parity-manifest.json` | `d9e85c10dd332df1fa3d98f68105a3f6b443993c4ff1d0f939121b4819ee4835` | `Claim::FinalEngineParity` manifest, 35 cells, 7 pairs, 68 required quality keys |
| `parity-plan.sh` | `f73fdfa17940cab0c6b6732de31617ccd1f5524f3788be549bfc67312c62bd5d` | `gen` / `check` / `dry-run` for the 490-slot `commands.json` |

Status: **the manifest is admitted by `validate::manifest`, but the run cannot yet reach a PASS.** The gaps below are the full list; items 1-4 are real blockers.

## 1. What the validator requires (validate.rs, model.rs)

`Manifest { schema:"ninfer-parity-v2", claim:"final-engine-parity", statistical_contract:"python-random-1393-bootstrap10000-exact-rational-logt-v3", stats_source_sha256, pairs:7, cells[35], builds{ours,ninfer}, required_quality[] }`, all structs `deny_unknown_fields`.

- `stats_source_sha256` must equal sha256 of `stage3-20261024/runner/stats.py` (`7ac864af...cea5`; local and Carrack copies match).
- Matrix is exactly profiles {bf16-off, bf16-mtp1, bf16-mtp4, fp8-off, fp8-mtp1, fp8-mtp4, fastest} x {106,512,2048,8192,32767}; `prompt_token_ids.len()==input_tokens`; `prompt_sha256` = sha256 of the little-endian u32 stream; `output_tokens==256`.
- `resolved`: capacity 40960, chunk_rows 2048, graph `auto`, `allow_prefix_identity=false`, sampling `greedy-temperature0-penalties0-seed0`, stop `fixed-output-ignore-eos`, `thinking=false`, bos `raw-ids-no-transform`, completion `synchronous-public-call-return`, timing `raw-ids-call-return-v2`, startup_warmup `one-full-prompt-plus-depth+2-outputs` (the raw importer requires this exact string), `head` = `full` iff depth 0 else `optimized`, `head_domain_sha256` valid hash. Fastest requires depth 1 or 4.
- Both builds: all 6 hashes 64-hex, non-empty source_revision/gpu_uuid/driver; model sha, tokenizer sha, gpu uuid, driver identical across sides; ninfer `source_revision` = pin `2c94555b...`; model sha = `74d2c571...`.
- `required_quality` must contain all 8 kinds (nll, generation, task, operator, state, memcheck, synccheck, racecheck) and, for each KV x window {512/256, 4096/2048, 8192/4096}, at least 5 NLL domains including `overall`.
- Run-time rules that the manifest alone does not satisfy: see gaps 2-4.

## 2. Build identity (computed without the GPU)

| Field | Value | Source |
|---|---|---|
| model_sha256 | `74d2c571...7d82` | `sha256sum /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer` (23.7 GB) |
| tokenizer_sha256 | `0997f410...b9f3` | `raw_token_identity.tokenizer_sha256` of `recovered-live-parity-producer-proof/*/raw.json` (not recomputable offline; both sides carry the same value) |
| gpu_uuid / driver | `GPU-80ded6bd-1a89-2628-3d94-902187dbab1d` / `13040` | `nvidia-smi -L`; `13040` is the CUDA `driver_version` integer the raw report emits (nvidia-smi shows 615.78.08; reference-contract.json recorded 615.71.09, so the driver moved after that note) |
| ours.executable_sha256 | `34c23da9...ffab` (`fp8-r80-bundle/xtask`) | sha256sum; same binary the qualification-b run used |
| ours.ptx_sha256 | `403f1c82...0b84` (`nvfp4-depth1-bundle/probes.ptx` == `nvfp4-pipe-bundle`) | sha256sum; the PTX named in `qualification-integration-core-b/inputs.sha256` and `peakmem.sh` |
| ours.build_receipt_sha256 | `4363f135...a3bd` | `fp8-r80-bundle/SHA256SUMS` (xtask + its probes.ptx; note that file lists the r80 PTX `ce94cfb2`, not the PTX chosen above) |
| ours.source_tree_sha256 | `4b255c78...6401` | sha256 of `sha256sum` listing (sorted, null-delimited) of `.rs` under `crates/mesh-specialize/{src,reference}` + `tools/xtask/src` in `head-equiv-integrated-20261026` (937 files). Convention copied from `run-current-integrated-regression.sh`; it is my choice for this field |
| ours.source_revision | `b61408894e...+whole-tree-snapshot-head-equiv-integrated-20261026` | local HEAD + marker; free text |
| ninfer.source_revision | `2c94555b8a74c3feff25df8a50b767c22961e559` | `git rev-parse HEAD` on Carrack, 0 dirty files |
| ninfer.source_tree_sha256 | `e7c0f3ac...b4c7` | `git archive HEAD \| sha256sum` reproduces the value in earlier manifests |
| ninfer.build_receipt_sha256 | `f5344606...e2f8` | sha256 of `ninfer-adapter-20261026/SHA256SUMS`; `ninfer_bench.rs::verify_adapter` requires this exact binding. Lists adapter `69886137...9279` |
| ninfer.executable_sha256 | `34c23da9...ffab` | the xtask that launches `parity-bench-ninfer` (`run-parity.sh` and `admission.rs` hash the job executable against this field) |
| ninfer.ptx_sha256 | `0d63608e...efb` | `libninfer_engine.a`, following the "hash of the archived linked native engine library" convention in `raw-producer-replay-provenance.json` |

Prompts (`token_sha256` over u32 LE), all verified equal to the stored `prompt_sha256`:

| Tokens | sha256 | Source |
|---|---|---|
| 106 | `6e719f4b...8fd5` | `inputs/story-128.txt` (same as every earlier manifest) |
| 512 | `a5fb8280...d2d3` | `inputs/pg19-512.txt` |
| 2048 | `6bdee324...1fa1` | **derived**: first 2039 IDs of `pg19-8k.txt` + its 9-ID chat-template tail (`248046 198 248045 74455 198 248068 271 248069 271`). No frozen 2048 prompt existed anywhere under `inputs/` or `/data/parity4-evidence-20261025`. Needs your sign-off |
| 8192 | `e24406cc...236b` | `inputs/pg19-8k.txt` (same as `ninfer-mtp4-8192-frozen-prompt`) |
| 32767 | `8ce47845...fda6` | `inputs/wiki-32k.txt` |

Head domains: full `04e2cf36...29a2`, optimized `c348bf8d...756c` (from the live-producer manifest; the optimized one is also in the raw.json proof).

## 3. Validation output (CPU only, Carrack, `fp8-r80-bundle/xtask`, no GPU)

```
xtask specialize parity-gate --manifest manifest.json --samples [] --quality [] --output gate.json
=> manifest admitted (validate::manifest ok); statistics_verified=true
=> verdict INCOMPLETE, failures 0, incomplete 453:
     245  missing pair N for <cell>        (7 pairs x 35 cells)
      35  insufficient qualification pairs
     105  missing required {target_prefill_ms, decode_tok_s, full_request_ms} pairs (3 x 35)
      68  missing quality row
```

Also run: the `run-parity.sh` manifest precheck `jq -e` expression passes on this manifest (with the real xtask/PTX hashes); `bash -n` clean on the plan script.

Dry-run of the command plan (`bash parity-plan.sh dry-run`, Carrack, CPU only): generates all 490 jobs, passes the jq structural check (490 unique cell/side/pair slots, pairs adjacent, even pairs ours-first, odd pairs NInfer-first, literal absolute paths, receipt dir in argv), then runs the real `xtask specialize parity-run` admission (`admit()` for every job incl. executable hashes) with `/usr/bin/true` standing in for both executables. Admission passed; the runner launched exactly job 0 (exit 0), then stopped on the missing receipts, as expected. No CUDA, no model load.

## 4. Remaining gaps and causes

1. **Peak memory cannot be filled by the current producers.** `validate.rs::index_samples` marks every measured sample INCOMPLETE unless `peak_memory_method=="actual-device-high-water"` and bytes are set; `bench.rs`/`ninfer.rs` hard-code `None` + `"separate-actual-device-high-water-pass-required"`. No importer reads an external NVML sample (`inputs/peakmem.sh` is queued but its output has no path into the receipts; NVIDIA accounting mode is off). Needs a code change (or a receipt patcher) before PASS is possible. This alone keeps all 490 slots INCOMPLETE.
2. **Ordinary-target identity is a hard abort, not a metric.** `collect::validate_sample` errors if an ours MTP receipt's IDs differ from the same-pair ours off-profile IDs (same kv/length). The default stack (canonical off) is not documented to keep that identity: technique-matrix says only the canonical stack adds it, and `default-vs-canonical-request-ab.json` has `ids_equal:false` for all 14 default-vs-canonical pairs (that compares default vs canonical, not default-MTP vs default-off, so it is a risk, not proof). If any default MTP cell diverges, `parity-run` fails at collection after burning the GPU time. Recommend a cheap check first: run one pair of ours off and ours mtp4 at 8192 with the plan's env and diff IDs.
3. **`quality.json` does not exist.** 68 `required_quality` keys need real rows (`source_sha256` must equal a build's `source_tree_sha256`, i.e. `4b255c78...`, plus `raw_output_sha256`, thresholds).
   - 60 NLL keys (verify and decode x bf16/fp8 x 3 windows x overall + english_reference/english_long_form/chinese_reference/ninfer_code) come from existing quality-* summaries; FP8 8192 is still running; none carry the `source_sha256` join.
   - 2 generation, and 6 single-case rows (task, operator, state, memcheck, synccheck, racecheck): no existing artifact emits these in `ninfer-parity-v2` row format. The case names are my placeholders (`unbound-*`); the key set is frozen by this manifest, so either produce rows to match or change the keys before freezing. Task rows additionally fail the gate if candidate accuracy < reference accuracy.
4. **490 GPU slots are unrun** (no receipts exist). `run-parity.sh` needs `ROOT/{manifest.json,commands.json,quality.json}`; `parity-plan.sh gen ROOT` writes the first two.
5. **Ours binary/PTX/tree pairing is my pick and not provably consistent.** The xtask (00:23 Oct 29) predates three local edits (`canonical_nvfp4_rows.rs`, `cuda/canonical_nvfp4_rows_trial.rs`, `tools/xtask/src/specialize.rs`, mtime 02:39); the Carrack snapshot hashed in `source_tree_sha256` lacks them. The PTX (`nvfp4-depth1`, 01:43) is not the one listed in the xtask's `SHA256SUMS` (`ce94cfb2`, r80), and I could not prove which tree built it. If you want a clean claim, rebuild xtask+PTX from one tree, then recompute `ours.{executable,ptx,build_receipt,source_tree}` (one-liner each; `parity-plan.sh` reads `OURS_XTASK`/`PTX`).
6. **Fastest profile is a placeholder selection**: fp8, depth 4, optimized head (same config as fp8-mtp4, separate cell). No measured fastest selection exists. Validator accepts depth 1/4, either KV; changing it means regenerating the manifest.
7. **Never exercised with the GPU:** the env vector in `commands.json` (copied from `recover-live-parity-producer.sh` + `MESH_SPECIALIZE_CANONICAL_TARGET=off`, plus `PATH`/`HOME`/`TMPDIR`; the runner `env_clear`s) and `MESH_SPECIALIZE_SPECULATION=mtp1` for the MTP1 cells. Recommend a one-job smoke through `parity-run` (first slot) before queueing all 490.
8. Minor: `ninfer.ptx_sha256` and `tokenizer_sha256` follow existing conventions rather than fresh derivations; `statistics_verified` reports true.

## 5. Run recipe (parent, on Carrack)

```
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
mkdir $RT/parity-final-ROOT && bash parity-plan.sh gen $RT/parity-final-ROOT      # manifest.json + commands.json
# write $RT/parity-final-ROOT/quality.json (gap 3), resolve gaps 1-2, then:
OURS_XTASK=$RT/fp8-r80-bundle/xtask PTX=$RT/nvfp4-depth1-bundle/probes.ptx NINFER_XTASK=$RT/fp8-r80-bundle/xtask \
EXPECTED_NINFER_HEAD=2c94555b8a74c3feff25df8a50b767c22961e559 NINFER_SOURCE_ROOT=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b \
bash crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-parity.sh $RT/parity-final-ROOT
```

Scratch on Carrack: `$RT/tmp/helper-manifest/` (copies of the manifest/script and the gate output); no GPU lock taken, no tracked repo file or git index touched.
