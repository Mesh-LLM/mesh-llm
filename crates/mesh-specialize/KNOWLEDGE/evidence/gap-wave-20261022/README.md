# Gap-wave batch harness v2 (2026-10-22)

Successor of `../batched-flags-20261021/`. Run on Carrack. Stats/gate/compare tools
(`stats.py`, `report_gate*.py`, `compare_scores.py`, ...) still come from
`../matched-runner-20261017/` and are copied into ROOT by the operator, as before.

## Files

| File | Role |
|---|---|
| `batch-full.py` | Phases `op, selection, identity, quality, perf, accept32k, prefill_profile`; resumable through `.run.json`. |
| `launch.sh ROOT` | GPU0 idle gate (15 min), `flock /tmp/mesh-specialize-gpu0.lock`, runs the batch. Stops and restores `ninfer-qwen38.service` and `battlecity-comfy.service` (done inside batch-full.py). `DRY_RUN=1` skips the gate and prints the plan. |
| `build.sh ROOT` | Builds xtask and PTX bundle (adds the `launch_profile` test filter; `TEST_FILTERS` overrides the filters). |
| `flags.template.json` | The six new flags with `PLACEHOLDER_*` report keys for the integrator. |
| `dry-run.txt` | Captured `DRY_RUN=1` output against a stub root. |

## Changes versus v1

1. **Profile output tokens.** `qwen-model-bench` needs `--output-tokens` in 2..=512; v1 passed 1. `bench()` now asserts the range and the profile runs use 2.
2. **Per-flag op timeout.** `"op_timeout"` (seconds) in each flag entry; default 1800.
3. **Base env.** `"base_env": {"bf16": {...}, "fp8": {...}}` in flags.json is applied to BOTH arms of every run, below the flag arms. If absent the default is the current fastest stack: `SPECULATION=mtp4 MTP_SESSION_REUSE=on VERIFY_DOWN_ADD=on VERIFY_FP8_SWIGLU=on`, plus `KV_FP8_VERIFY_MMA=on` for fp8. Op checks run without base env. Selection and score runs use it too (selection runs with the base speculation mode, since flags such as MTP_DRAFT_* need MTP to dispatch). A flag's optional `"requires": [ENV,...]` pulls those flags in when it is the only one selected (the EXACT-only identity set).
4. **Session-reuse cells.** A PERF_CELLS entry may carry a fifth field, `MODE:KV:PROMPT:TOKENS:TAG`. TAG names an override set (`perf_overrides` in flags.json; default `nosession` = `MTP_SESSION_REUSE=off`) applied over base env to both arms, so M1 (per-request zero-fill) is visible. The gate wants unique cell names, so each tag writes its own `samples-TAG.jsonl`, `cells-TAG.txt`, `report-TAG.*`, `gate-TAG.json`. Defaults add `nosession` cells for mtp4 bf16/fp8 at 512 and 8192. `PERF_CELLS` env still overrides the whole list.

## New phases

- **accept32k** - `wiki-32k` (32767 tokens), mtp4, bf16 and fp8 (fp8 on the fastest stack incl. `KV_FP8_VERIFY_MMA`), 3 repetitions each, flags all at their default (no new flag set), arms `default`, `MTP_DRAFT_PREFILL_ROWS=5`, `MTP_DRAFT_PREFILL=serial`; 3600 s timeout per run (serial may be slow). Records per repetition `acceptance_rate`, `accepted`, `drafted`, `rounds`, `decode_tok_s` (including draft prefill), `decode_excl_draft_prefill_tok_s`, `round_ms` (decode_total / rounds), and whether the generated ids equal the default arm's first repetition. Output: `run/accept32k.json`.
- **prefill_profile** - for kv in bf16, fp8 and arm in off, on (new flags at off/on over the base env):
  - `qwen-model-bench` at 8192 and 32767 tokens with `STREAM_PROFILE=prefill`, speculation off, 2 output tokens, giving per-kernel prefill attribution (`profile` key). `MESH_SPECIALIZE_PROFILE_MAX_LAUNCHES` is set to `PROFILE_MAX_LAUNCHES` (default 262144).
  - `xtask specialize qwen-model-profile` on the 512-token prompt. That subcommand validates `1..=512` tokens (`model_profile.rs`), so the 8K/32K prompts cannot go through it; the 8K/32K kernel profiles use the bench path above, which is the same `launch_profile` machinery the old 32K run used.

## Profiler launch limit

`crates/mesh-specialize/src/kernels/cuda/launch_profile.rs` has `const MAX_LAUNCHES: u64 = 65_536` (the 8192 in the 20261013 finding is stale; the cap was already raised once). It is now overridable with `MESH_SPECIALIZE_PROFILE_MAX_LAUNCHES=<positive integer>`, read once per process; unset, zero or unparsable keeps 65 536. Unit test: `launch_limit_override_parses_positive_integers_only`. Whether a 32K profile at this cap fits is not proven locally: prefill launches scale with layers x chunks, so if the 65 536 default is still too low on Carrack, raise it through the env var; the error message names the variable.

## Usage

```
build.sh ROOT && launch.sh ROOT              # real run on Carrack
DRY_RUN=1 python3 batch-full.py ROOT          # plan only; needs ROOT/flags.json
PHASES=accept32k,prefill_profile python3 -u batch-full.py ROOT
```

Fill `flags.template.json` (replace every `PLACEHOLDER_*` report key, adjust `op_timeout`) and save as `ROOT/flags.json`.

## Dry run

`dry-run.txt` was produced with `DRY_RUN=1 python3 -u batch-full.py STUB` where STUB holds only the template flags.json (placeholders stripped). It exits 0 and prints 243 commands: setup 3, op 6, selection 4, identity 48, quality 4, perf 158, accept32k 6, prefill_profile 14. Under DRY_RUN nothing is executed, written, or stopped; systemctl calls are printed. `$ROOT` replaces the stub path.
