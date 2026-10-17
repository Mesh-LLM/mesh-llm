# Matched runner, 2026-10-17

Copied from `../matched-runner-20261011`, with the semantic gate copied from
`../optimization-runner-20261013`. Neither historical directory was changed.
The item26-b GPU matrix exists with 490 samples. After correcting the
`request_body` validator, replay against unchanged original receipts recovered
490 valid samples across 35 cells with seven pairs each. The unchanged gate is
FAIL with `complete=true`, one PASS cell and 34 FAIL cells. See the
[reanalysis evidence](../item26-reanalysis-20261017/) and read `AUDIT.md` first.
These are recovered diagnostics; item-26 qualification remains OPEN because
metric definitions, server token-ID proof, and total warmup work remain unaligned
or unverified, alongside quality and peak-memory gates.

## Run on Carrack

Use an approved GPU0 window. This stops only initially active USER
`ninfer-qwen38.service` and `battlecity-comfy.service`, then restores them.
The lock covers collection, reporting, and cleanup; restoration failure exits 99.
OUT must not exist and its parent must exist. Requires bash, flock, jq,
Python >=3.10 as `python3`, curl, setsid, timeout, sha256sum, and nvidia-smi.

```bash
tools=crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261017
REPS=7 FP8_KV_OURS=on bash "$tools/run-matched.sh" \
  "$PWD/target/specialize/matched-20261017-$(date +%Y%m%d-%H%M%S)"
```

Set `R` to the built Carrack worktree. `OURS_XTASK`, `PTX`, `NINFER`,
`NINFER_XTASK`, `MODEL`, and `WORK` override the historical path defaults.
Optional `EXPECTED_{XTASK,PTX,MODEL,SERVE,NINFER_XTASK,PROMPTS,PLAN,TEMPLATE}_SHA256`
variables reject mismatches before services stop. Model SHA and NInfer HEAD
remain pinned even without overrides. Manifest records actual artifact hashes,
source dirtiness, GPU, clocks, toolchain, and frozen input/template provenance.
Hashes bind bytes, not proof that the NInfer binary was built from its HEAD.

## Protocol and limits

- Seven pairs by default, configs `mtp{0,1,4}-{bf16,fp8}` plus `fastest`.
- Input lengths 106, 512, 2048, 8192, 32767; capacity 40960; 256 outputs.
- Fresh process for every side/cell/rep. AB/BA and reversed config order retained.
- Full-prompt warmup, then a fresh timed session. Warmup outputs are 2 plain,
  3 MTP1, 6 MTP4. `fastest` requires ours MTP4. NInfer's internal hi/4 remains.
- NInfer has no ignore-EOS control. Any output count other than 256 is invalid.
- Ours prompt IDs must equal frozen IDs. NInfer proves counts and submitted
  single-turn rendered-text SHA only; server token-ID identity remains unverified.
- `target_prefill_ms`, `ttft_ms`, `decode_tok_s`, `full_request_ms` retain the
  historical definitions. TTFT and request-allocation boundaries differ.
  Do not call gate PASS an aligned end-to-end or complete item-26 qualification.
- Plain sequence timing excludes session allocation; MTP sequence includes it.
  `harness_elapsed_seconds` starts before model_benchmark::run and includes
  loading, JIT, warmup, and timed work. It is not request latency.
- Device-wide memory sampling covers each process, not request-only allocations.

Artifacts include `manifest.json`, `frozen/`, `inputs/`, `raw/`, `mem/`,
`samples.jsonl`, `cells.txt`, `report.{json,md,log}`, `gate.json`, `cleanup.json`.
`report.sh OUT [REQUIRED_PAIRS]` is the offline-safe production report/gate path.
It propagates the semantic gate exit code. Parity is allowed by the copied gate;
only per-metric `improvement_supported` justifies an improvement claim.

## Local validation

```bash
python3 -m unittest discover -s "$tools" -p test_contract.py
bash "$tools/validate.sh"
```

See `VALIDATION.md` for replay commands and recorded exit codes. Local validation
and replay used no GPU; the recovered diagnostics come from the actual item26-b
GPU run. Service restoration and HTTP 200 health were verified.
