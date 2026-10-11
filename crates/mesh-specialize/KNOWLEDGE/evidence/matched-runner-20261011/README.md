# Matched runner: ours vs NInfer d44ab584 (2026-10-11)

These scripts compare `crates/mesh-specialize` with NInfer
`d44ab58408aa389728cd8b1ee50179527e1f3e0d` on Carrack GPU0 (RTX 5090). Both sides
get the same token inputs and the same model file, and each pair is measured in
alternating order. The verdicts come from paired statistics.
Status: the scripts are written but have not been run. I checked them locally
with `bash -n`, `shellcheck -S warning` and `python3 stats.py --selftest`. I
also ran the `sample-*` extractors against the existing evidence in
`device-pool-20261011` and `combined-sweep-20261010`. Nothing has run on Carrack.

## Files

| File | Role |
|---|---|
| `run-matched.sh OUT_DIR` | Runs the whole job: manifest, inputs, ABAB/BABA loop, JSONL samples, report. |
| `manifest.sh OUT_DIR` | Writes `OUT_DIR/manifest.json`. Exits 3 if the NInfer HEAD differs and 4 if the model SHA-256 differs. |
| `stats.py` | stdlib only. Subcommands: `tokens`, `ninfer-plan`, `sample-ours`, `sample-ninfer`, `report`, `--selftest`. |

## Usage (on Carrack)

```sh
bash run-matched.sh "$R/target/specialize/matched-$(date +%Y%m%d-%H%M)"
# knobs (env): REPS=7  FP8_KV_OURS=off|on  CONFIGS="mtp0-bf16 mtp1-bf16 mtp4-bf16 mtp0-fp8 mtp1-fp8 mtp4-fp8 fastest"
#              INPUTS="story-128:106 pg19-512:512 wiki-2k:2048 pg19-8k:8192 wiki-32k:32767"
#              OURS_FASTEST_ENV / OURS_FASTEST_LONG_ENV / NINFER_FASTEST_ARGS / NINFER_MTP_EXTRA
python3 stats.py report --jsonl OUT/samples.jsonl --expect-cells OUT/cells.txt \
  --out-md OUT/report.md --out-json OUT/report.json [--gating decode_tok_s,ttft_ms]
python3 stats.py --selftest
```

Outputs in `OUT_DIR`:
- `manifest.json`, `run-config.txt`, `inputs/` (with `inputs.json`), `input-hashes.txt`, `cells.txt`
- `raw/`: every report, log, plan and request log
- `mem/`: nvidia-smi memory traces
- `samples.jsonl`: one line per side/cell/rep
- `report.md`, `report.json`
- `service-before.txt` and `service-after.txt`; `processes-*.csv`

## Protocol

- **Inputs.** Each name:length pair is matched against `matched-prompts.json` `.prompts[]` by
  `name` and `token_count`. If an entry already exists as `tokens-<name>.txt` in the
  work dir, the two must be equal. If no exact entry exists, the IDs are derived:
  all prompts are concatenated (longest first, then by name), repeated cyclically
  and cut to the target length. A derived input has no chat text, so NInfer cannot
  run it through the chat API (see gaps). `inputs.json` records the method and a
  hash for each input. The hash is SHA-256 over little-endian u32 IDs, the same
  encoding as the `input_tokens_sha256` field in `qwen-chunked-bench`.
- **Requests.** 256 output tokens with greedy decoding. Ours uses fixed-length raw
  tokens and ignores EOS. NInfer runs with `--greedy`, `temperature 0` and
  `max_tokens 256`, and every request must stop with `completion_tokens == 256`.
  Any other count marks the sample invalid. The runner sets presence and frequency
  penalties to 0 explicitly, because the NInfer request log reports
  `presence_penalty 1.5` as a default.
- **Configs.** Cells are named `<config>,in=<tokens>`. The configs are
  `mtp{0,1,4}-{bf16,fp8}` plus `fastest`.
  - Ours: `MESH_SPECIALIZE_SPECULATION=off|mtp1|mtp4`. FP8 adds
    `MESH_SPECIALIZE_KV_DTYPE=fp8`, but only when `FP8_KV_OURS=on`. Otherwise the
    runner emits an `unsupported` sample and the cell FAILs.
  - NInfer: `--kv-dtype bf16|fp8`. MTP adds `--spec mtp --draft-tokens N`. `fastest`
    defaults to the deployed configuration,
    `--kv-dtype fp8 --spec mtp --draft-tokens 4 --lm-head-draft`.
- **Context.** NInfer runs with `--max-context 40960 --kv-capacity 40960 --no-prefix-reuse
  --max-concurrency 1 --prefill-chunk 2048`. Ours runs without prefix reuse, and every
  sample is a fresh process.
- **Order.** Odd reps run ours first (AB), even reps run NInfer first (BA), and the
  config order is reversed on even reps. Each (config, rep) gets one fresh
  `ninfer-serve` with a warmup request; the built-in warmup in our bench covers our side.
- **Isolation.** The runner calls `gpu_exclusive_begin` from `reassess-20260927/gpu-exclusive.sh`.
  The cleanup trap stops the server and sampler, chains any EXIT trap that
  `gpu_exclusive_begin` installed, and restarts `ninfer-qwen38` if it was active.
  It then waits for `:1235/health`. If the service does not come back healthy,
  the script exits with 99. Progress lines go to `prog` when `/tmp/progress.sh` exists.

## Metric boundaries

| Metric | Ours (`qwen-model-bench`, ≤512 tokens) | Ours (`qwen-chunked-bench`, >512 tokens) | NInfer (request log `request_done`) |
|---|---|---|---|
| `target_prefill_ms` | `prefill_seconds` (target stream prefill + final logits + first greedy token) | `prefill_wall_seconds` | `timings_seconds.prefill` |
| `ttft_ms` | same as prefill (the first token is produced inside prefill) | same as prefill | `timings_seconds.ttft` (engine; includes queue/prepare) |
| `draft_prefill_ms` | `draft_prefill_seconds` | null | null |
| `decode_tok_s` | `decode_including_draft_prefill_tokens_per_second` (255 tokens / decode incl. draft prefill) | `decode_tokens_per_second` (255 intervals) | `(completion_tokens−1) / timings_seconds.decode` |
| `mtp_round_ms` | `decode_total_seconds / speculation.rounds` | null | `timings_seconds.decode / speculative.rounds` |
| `full_request_ms` | `sequence_wall_seconds` (includes session allocation) | `sequence_wall_seconds` | `timings_seconds.total` |
| `peak_mem_mib` | max nvidia-smi `memory.used` at 200 ms over the process | same | same, but over the server's whole lifetime for all inputs in that (config, rep) |
| `graph_captures` / `graph_replays` | decode_graph + verify_graph counters | same (stream_forward) | null |
| `alloc_count` / `transfer_count` / `sync_count` | null | null | null |

Every sample also keeps an info block. On our side it holds acceptance, chain
equality, kv_dtype, capacity, PTX and model SHA, arena bytes, and decode
excluding draft prefill. On NInfer's side it holds the client
`first_visible_ms`/`total_ms`, `client_predicted_decode_tok_s` (the
`(predicted_n−1)/predicted_ms` rule from the 2026-09-28 finding), `prompt_ms`,
`prepare_ms`, accepted/drafted counts, sampling and finish reason.

## Statistics (`stats.py report`)

- Samples are paired by (cell, rep). A sample only counts if `status == ok` and `valid`.
- For each metric the report gives the median of each side and the median of the
  paired ratios ours/ninfer. It computes two 95% CIs: a bootstrap of the median
  ratio (10,000 resamples, seed 1393) and a Student-t interval on the mean
  log-ratio. The verdict uses the union of the two intervals.
- In goodness space (g = ratio for throughput, 1/ratio for latency):
  - **PASS** if median g ≥ 1 and the CI lower bound is ≥ 0.97.
  - **FAIL** if the CI upper bound is < 1.
  - **parity** otherwise.
- A cell passes only if every gating metric passes. The gating metrics are
  `target_prefill_ms`, `ttft_ms`, `decode_tok_s` and `full_request_ms`, which
  `--gating` can override. If any gating metric FAILs, the cell FAILs. If none
  FAILs but any is parity, the cell is parity.
- A cell FAILs when it is listed in `cells.txt` but has no valid pair, or when a
  gating metric is null on either side.
- Non-gating metrics are reported as `gap`, `n/a` or `insufficient`. They never
  affect the cell verdict.

## Gaps (null on purpose, never estimated)

- **NInfer:** `draft_prefill_ms` (the request log does not separate it), graph capture/replay,
  alloc/transfer/sync counts. NInfer's `ninfer_qwen3_5_mtp_round_bench` reports a round
  latency, but at an isolated boundary, so it is not merged into these samples.
- **Ours:**
  - alloc/transfer/sync counts. The reports only give descriptive text
    (`per_forward_host_transfers`) and arena bytes.
  - Prompts over 512 tokens with MTP1/MTP4: `qwen-model-bench` allows 1..=512 prompt
    tokens and `qwen-chunked-bench` has no speculation path. These cells are emitted
    as `unsupported` and FAIL.
  - `draft_prefill_ms` and `mtp_round_ms` for prompts over 512 tokens.
  - FP8 KV, which stays off until `FP8_KV_OURS=on`.
- **Capacity mismatch.** Our benches size the KV capacity to prompt + outputs (+ MTP
  slack), not 40960. Nothing exposes a capacity override. The actual
  `configured_capacity` is recorded in each sample's info.
- **TTFT boundary.** Our TTFT is in-process prefill with no HTTP, tokenizer or
  queue. NInfer's TTFT is the engine-side `ttft`. Neither includes client HTTP
  latency; NInfer's client `first_visible_ms` is in info only.
- **Derived inputs.** Inputs with no exact `matched-prompts.json` entry have no chat
  text. Because `xtask specialize baseline` only uses `/chat/completions`, these
  cells have no NInfer sample and FAIL. Today this covers any length not present in
  the file. The 2026-09-28 finding lists all five lengths as present, so the
  default set should resolve exactly.
- **Peak memory.** The sampler reads device-wide `memory.used`. On NInfer it covers
  the server lifetime, not a single request.

## Flags I could not confirm from source

- The `ninfer-serve` flags `--draft-tokens 1` (MTP1) and whether `--lm-head-draft`
  belongs in non-fastest MTP cells. `NINFER_MTP_EXTRA` (empty by default) is the
  knob for that.
- Whether `ninfer-serve` honours `presence_penalty`/`frequency_penalty` in the
  request body under `--greedy`. Check `request.sampling` in the request log.
- Whether `qwen-chunked-bench` honours `MESH_SPECIALIZE_KV_DTYPE=fp8`. It is not in
  its `PROFILE_ENV` list, although `stream_forward.kv_dtype` is reported, and the
  sample asserts on it.
- Whether `qwen-chunked-bench` accepts 32,767 prompt tokens with 256 outputs. The
  prompt limit is 32,768; capacity equals prompt + 255.
- Whether `gpu_exclusive_begin` installs its own EXIT trap. The runner chains any
  trap that exists and calls `gpu_exclusive_end` if it is defined.
- NInfer `fastest` for long prompts: the default is the deployed config at every
  length.
- Ours `fastest`: the default is `mtp4` for ≤512 tokens and `off` (chunked
  2048-row prefill) above that. Set `OURS_FASTEST_ENV`/`OURS_FASTEST_LONG_ENV` to
  the currently qualified schedule env before running.
