# Technique evidence bundle, 2026-10-29

Files: `technique-evidence.json` (generated), `technique-evidence-gen.py` (generator), this note.
No GPU was used, no tracked file was edited, and no git index operation was run.

## Result

`verify-techniques.sh` exits **1**: `complete=false`, 2 global errors, and **15 of 15 rows fail**.
No row has a `ninfer-technique-runtime-v1` report. None exists anywhere in the local KD or in
`/data/parity4-evidence-20261025`, which I searched by schema string. No report in either place has
claim `final-engine-parity` either. The generator therefore emits every row with `runtime: null`
and the audit status (inferior or unmeasured). It never emits matched or superior.

## Schemas (derived from verify-techniques.sh and technique-evidence-contract.md)

File reference: `{"path": abs-or-ROOT-relative, "sha256": 64 lowercase hex}`. The checker hashes
the actual bytes and rejects paths containing newline, tab or CR.

`ROOT/technique-evidence.json`, schema `ninfer-technique-evidence-v1`:

```
{ schema, reference_head: "2c94555b8a74c3feff25df8a50b767c22961e559",
  model_sha256: "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82",
  parity: { report: ref, manifest: ref, samples: ref, quality: ref },
  rows: [ exactly 15, literal mechanism names, once each:
    { mechanism, status: "matched"|"superior" (anything else fails),
      implementation: [ ref + { symbol: nonempty } , ...nonempty ],
      runtime: ref -> ninfer-technique-runtime-v1 } ] }
```

The checker requires the following of `parity.report`: schema `ninfer-parity-v2`, claim
`final-engine-parity`, verdict PASS, `statistics_verified`, empty `incomplete`/`failures`, and 175
unique gating metrics (7 profiles x {106,512,2048,8192,32767} x {request_wall_ns, peak_memory_bytes,
target_prefill_ms, decode_tok_s, full_request_ms}), each PASS with `0 < cost_point <= 1`.
`parity.manifest` must have the same schema and claim, `pairs: 7`,
`builds.ninfer.source_revision = pin`, and the model sha on both builds. Extra keys are ignored.
The generator adds `background_evidence`, `note`, `parity_facts` and `unresolved_files`.

`ninfer-technique-runtime-v1` (one per row):

```
{ schema, mechanism, reference_head, model_sha256,
  parity_report_sha256 (= parity.report.sha256), parity_inputs (= whole parity object),
  completed: true, exit_code: 0, result (= row.status), implementation (= row.implementation),
  oracle: ref (digest must differ from every implementation digest),
  runs: [ {side:"ours"}, {side:"ninfer"} ] each { process_id: distinct nonempty string,
          completed: true, exit_code: 0, dispatch_count: int>0, observed_cases: int>0,
          raw_report: ref (distinct digests) },
  checks: [ exactly the row's check names, each { name, passed: true,
          ours_observations: int>0, ninfer_observations: int>0,
          max_error >= 0, error_bound >= 0, max_error <= error_bound,
          0 < cost_ratio <= 1 } ] }   superior additionally needs some cost_ratio < 1
```

The checker writes `ROOT/technique-report.json` with schema `ninfer-technique-report-v1`. It holds
`reference_head`, `model_sha256`, `reference_contract_sha256`, `complete`, `errors[]`, and
`rows[{mechanism, status, complete, errors[]}]`.

## What the generator binds (all real bytes)

- Parity: the closest real gate run, `recovered-live-parity-producer-proof/{gate,samples,quality}.json`,
  plus `$RT/inputs/live-producer-manifest.json`. The gate's claim is `phase-b-evidence-only` and its
  verdict is INCOMPLETE, with 49 incomplete reasons and 0 gating metrics. The manifest has
  `pairs: 1`. The checker rejects both, as it should.
- Implementation: 18 source files from the snapshot tree `head-equiv-integrated-20261026`. For the
  sampled owner files I checked, the hashes equal the local working tree.
- `background_evidence` (ignored by the checker): KD files named in technique-gaps.md, by name and
  sha. These are ours-only or Markdown evidence. 0 files were unresolved.

## Reproduce (Carrack, CPU only)

```bash
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025; S=$RT/head-equiv-integrated-20261026
KD=crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025; W=$RT/tmp/helper-techev
rsync -a <local repo>/$KD/ carrack.patio51.com:$W/kd-local/   # local KD is newer than the snapshot's (376 vs 286 files)
python3 $W/technique-evidence-gen.py --source-root $S --kd $W/kd-local \
  --evidence-root /data/parity4-evidence-20261025 --rt $RT --runtime-dir $W/runtime \
  --output $W/root/technique-evidence.json
bash $S/$KD/verify-techniques.sh $W/root; echo EXIT=$?
```

The `verify-techniques.sh` and `reference-contract.json` hashes match between local and the snapshot
(696786be..., a52b353f...). Once a real runtime-v1 report is placed under `--runtime-dir`, the
generator binds it and takes the row status from its `result`.

## Checker output (2026-10-29, `$W/checker-report.json`)

stdout and stderr were empty. `EXIT=1`.

```
complete: false
errors: ["Rust parity report is not a complete passing final matrix",
         "parity manifest pin/model/claim mismatch"]
```

| Row | status | checker errors |
| --- | --- | --- |
| Draft FC | inferior | row not matched/superior; missing or altered independent live comparison report |
| Prompt attention | unmeasured | same two |
| Quantization | unmeasured | same two |
| Prefill normalization | unmeasured | same two |
| GDN normalization/gating | unmeasured | same two |
| GDN convolution precision | inferior | same two |
| GDN recurrence/recovery | inferior | same two |
| Verify projections | inferior | same two |
| Graph/device control | unmeasured | same two |
| Session initialization/reuse | unmeasured | same two |
| Scheduler/executor | unmeasured | same two |
| Context/cache ownership | unmeasured | same two |
| Prefix reuse | unmeasured | same two |
| Sampling | unmeasured | same two |
| Benchmark semantics | unmeasured | same two |

Implementation bindings passed for every row: no "missing or altered implementation bytes" error.

## Cheapest closing GPU measurement per failing item

There is one structural gap first. No xtask subcommand emits `ninfer-technique-runtime-v1`. Each
measurement below produces one or both raw sides. A CPU-side assembler must then derive `checks[]`
from those raw reports and an independent oracle. That assembler doesn't exist yet and is not a GPU
task. NInfer op benches are prebuilt at
`/home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev/bench/`, so `$NB` below means that
directory. `$B/xtask` is the qualified bundle xtask. Each row lists the measurement that removes its
currently failing check. Several rows also need further checks after that.

Global (blocks every row):

- G-a, peak memory (8 of the 49 incomplete reasons are "missing actual peak memory"): rerun the
  existing 8-cell live producer through `xtask specialize parity-bench-ours` so the built-in
  `actual-device-high-water` sampler writes `peak-memory.json`. One cell (bf16-off-106, pair 0)
  proves the path.
- G-b, NInfer raw input-ID/call-return (blocks every `ninfer` run): the existing one-cell job
  `$RT/inputs/ninfer-one-cell.sh`, i.e. `xtask specialize parity-bench-ninfer --profile bf16-off
  --input-tokens 106 --pair 0 --pair-position 1 --adapter $A/ninfer_parity_adapter ...`. It needs the
  adapter approved first.
- G-c, final report: `xtask specialize parity-run --manifest M --commands C --quality Q --output DIR`
  over the 35-cell, 7-pair matrix. This is the expensive one, and it only makes sense after G-a and G-b.

Per row:

| Row | Failing check to close first | Cheapest GPU measurement |
| --- | --- | --- |
| Draft FC | throughput (FP8 request 1.006 > 1) | Ours: `xtask specialize native-mtp-q8-fc-check --ptx P --device 0 --output F` (C8 default) paired with `$NB/ninfer_mtp_pack_bench` on the same packed shapes, giving event-time ratio plus operator error |
| Prompt attention | numerics + throughput | `xtask specialize kv-fp8-prompt-mma-v3-check --ptx P --device 0 --output F` vs `$NB/ninfer_context_softmax_attention_bench` at the same context/heads |
| Quantization | operator | `xtask specialize fp8-quantize-check --ptx P --device 0 --output F` vs NInfer `fp8.cuh` bytes/scales (no standalone NInfer quant bench exists, so use the quantize step inside `$NB/ninfer_fp8_linear_add_bench`) |
| Prefill normalization | operator + throughput | `xtask specialize prefill-residual-norm-check --ptx P --device 0 --output F` vs `$NB/ninfer_rmsnorm_bench` on prefill row counts |
| GDN normalization/gating | default-selection | `xtask specialize qwen-stream-verify-check --artifact A --tokens IDS --depth 4 --ptx P --device 0 --output F`, run three times with the fused-gating selector unset/on/off, recording the resolved path |
| GDN convolution precision | operator | `xtask specialize gdn-verify-fp32-window-check --ptx P --device 0 --output F` vs `$NB/ninfer_causal_conv1d_silu_bench`. Throughput can't pass until projection+conv is fused |
| GDN recurrence/recovery | verify-fold-teacher (2 BF16 midround-EOS rows) | the queued short-answer discovery `$RT/inputs/discover-canonical-midround-eos.sh` (wraps `qwen-prefill-boundary-check`). The NInfer side needs `$NB/ninfer_gdn_replay_bench` under a state-recovery oracle |
| Verify projections | throughput (1.086 BF16 / 1.041 FP8) | the queued `xtask specialize verify-fp8-down-family-check --ptx P --device 0 --output F` (device numerics + event time), vs `$NB/ninfer_nvfp4_linear_add_bench` / `ninfer_nvfp4_linear_swiglu_bench` at T1..T8 |
| Graph/device control | graph-eager on NInfer side | `xtask specialize mtp-draft-graph-check --artifact A --ptx P --device 0 --output F` (ours) plus the same prompt through `ninfer_qwen3_5_mtp_round_bench` with graphs on/off |
| Session initialization/reuse | fresh-poison/retained-fused on the default stack | one `xtask specialize qwen-prefill-boundary-check` partition with `MESH_SPECIALIZE_CANONICAL_TARGET=off` (BF16 eager, depth 1) |
| Scheduler/executor | fairness/admission | none exists. NInfer `execution_pool` has no bench, and ours has no multi-owner pressure command. Needs a new harness before any GPU run |
| Context/cache ownership | memory | the G-a peak-memory pass with the paged target selected, one cell per KV format |
| Prefix reuse | in-flight-retirement / NInfer side | none exists on the NInfer side (`prefix_identity` has no bench). Ours: rerun the live scheduler/prefix proof with an in-flight retirement case. Needs a harness change |
| Sampling | target-distribution NInfer side | `$NB/ninfer_sampling_select_bench` on the same 64 real-logit rows already used by `optimized-sampling-real-logit-oracle.json` |
| Benchmark semantics | raw-input-ids / call-return | G-b (one NInfer cell through the approved adapter) |
