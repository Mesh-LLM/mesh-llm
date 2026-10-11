# Gap budget vs NInfer d44ab584 (2026-10-11)

Tooling to split the remaining gap between our runtime and NInfer d44ab584 into
per-operation milliseconds. Model: Qwen3.8-27B NVFP4. Device: RTX 5090, Carrack
GPU0. Nothing here has run on Carrack yet. `--seed-from-summary` uses only
numbers already recorded in
[ninfer-gap-summary-20261010](../../findings/ninfer-gap-summary-20261010.md).

| File | Role |
| --- | --- |
| `collect.sh` | Carrack collector: NInfer op benches plus our profiles and timed runs |
| `budget.py` | Stdlib parser and table generator (Markdown and JSON) |

## collect.sh

```
bash collect.sh <trial-name>     # writes $R/target/specialize/<trial-name>/
```

`R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003`. The script sources
`gpu-exclusive.sh` from the reassess work dir and calls `gpu_exclusive_begin`.
It stops `ninfer-qwen38.service` if it is active. An EXIT trap restarts the
service and waits up to 180 s for `/health` = 200; exit 99 means the service did
not come back. If `gpu-exclusive.sh` installs its own EXIT trap, the collector's
trap chains it before restoring the service.

**NInfer half (`ninfer/{cold,warm}/`).** Each bench sleeps `IDLE_S` (default
30 s) and runs once into `cold/`, then repeats immediately into `warm/`. The
flags are the ones from `ninfer-reference-bench-20261009/run-ninfer-opbench.sh`.
Decode and verify shapes use `DEC_T=1,5`; prefill uses `PRE_T=512,2048`, plus a
separate T=8192 attempt (`NINFER_8K=1`). Projection and gating benches get
`--cache $PROJ_CACHE` (default `cold`) and retry with `warm` if that fails.
Per-bench GPU clocks go to `ninfer/gpu-states.txt`, and exit codes to
`ninfer/exits.txt`. With `HELP_UNKNOWN=1`, every `ninfer_*_bench` not run here
gets its `--help` saved to `ninfer/help/`. `MTP_ROUND=1` retries
`ninfer_qwen3_5_mtp_round_bench`.

**Our half (`ours/`).** Every run uses `xtask specialize ... --ptx probes.ptx
--device 0` under a `systemd-run` scope with a 32G memory cap.

| Output | Command / env |
| --- | --- |
| `prof-decode-<p>.json` | `qwen-model-bench`, `EXECUTION=stream DECODE_GRAPH=off STREAM_PROFILE=decode` |
| `prof-verify-<p>.json` | same, plus `VERIFY_GRAPH=off`, `STREAM_PROFILE=verify` (rows2 and rows5) |
| `prof-prefill-<p>.json` | `STREAM_PROFILE=prefill` |
| `prof-prefill-pg19-8k-first2k.json` | prefill profile of the first 2048 pg19-8k tokens (8K fallback) |
| `mtp4-pg19-512.json` | `SPECULATION=mtp4`, 256 tokens, 2 repetitions, graphs on |
| `timed-pg19-512.json` | plain timed run, 64 tokens, 2 repetitions |
| `chunk-{wiki-2k,pg19-8k}.json` | `qwen-chunked-bench --chunk-size 2048`, 2 repetitions |
| `nsys-prefill-<p>*` | `nsys profile --trace=cuda` of a 1-repetition chunked run, then `nsys stats` `cuda_gpu_kern_sum` CSV |

`<p>` is one of `PROMPTS` (default `pg19-512 wiki-2k pg19-8k`). Tokens come from
`tokens-pg19-512.txt` and `matched-prompts.json`. `NSYS=auto` looks on `PATH`,
then `/opt/cuda/bin/nsys`. Use `NSYS=off` to skip it. `RUN_NINFER_SERVE=1` also
runs `run-ninfer-rebase.sh` into `ninfer-serve/`, which refreshes the whole-model
NInfer numbers.

## budget.py

```
python3 budget.py --selftest
python3 budget.py --seed-from-summary [--out-md F --out-json F]
python3 budget.py --trial <dir> [--ninfer-pass cold|warm] [--ninfer-serve DIR]
                  [--prompt pg19-512] [--mapping causes.json] [--nsys-passes wiki-2k=4,pg19-8k=2]
```

Sections:

- plain decode token
- verify forward, 5 rows
- MTP4 round split: round, verify, draft, teacher, fold, host
- prefill 512, 2K and 8K

Each section has a total row, rows per op class, and a remainder row: total diff
minus every class diff that has both sides. Rows are sorted by diff. The JSON
keeps, for every NInfer number, the bench used, the T, the cache mode, the
median in µs and the call multiplier. It also keeps the top kernels for each
of our classes. The other pass (warm or cold) goes in `ninfer_other_pass_ms`.

To get NInfer ms for one of our op classes, the script multiplies the bench
median at our shape by the number of calls the model makes per unit. Examples
per token: SwiGLU ×56, FP8 linear+add ×72, GDN input ×48, attention input ×16,
head ×1. RMSNorm uses our launch count. For prefill, the NInfer number is per
chunk: 8K is four T=2048 chunks. Classes with no NInfer bench show `n/a`:
attention core, GDN recurrence, conv/norm, quantize, misc, FP8 MLP gate/up.
Kernel-to-class rules are the `RULES` list in `budget.py`.

Whole-model NInfer numbers come from the `ninfer-serve` request logs.

- Plain decode: `predicted_per_token_ms` from `mtp0-bf16/trial-<p>-r*.json`.
- Prefill: `prompt_ms` from the same files.
- MTP4 round: `timings_seconds.decode / speculative.rounds`, and
  `engine_timing.host_exposed_seconds.total / rounds` for host, from
  `mtp4-fp8-requests.jsonl`.

The default source is `combined-sweep-20261010/sweep-ninfer-20261010`.

Mapping file (`--mapping`):

```json
{"causes": {"decode:nvfp4_swiglu": "text", "lm_head": "text applied to every section"},
 "rules": [{"pattern": "^my_kernel", "grid0": [1024], "class": "gdn_other"}]}
```

Mapping rules are checked before the built-in rules. A row with no cause shows
`unexplained`. `--seed-from-summary` ships its own causes with summary line
references, and a mapping file overrides them. Every seed row records
`file:line` plus a snippet, and the tool checks each snippet against the
knowledge files. If any citation fails, it lists it and exits 1.

## Caveats

- STREAM_PROFILE synchronizes after every launch. Class totals rank kernels;
  they do not add up to timed wall time. The total row is timed with graphs on,
  so the remainder includes launch and sync overhead.
- Our profiles are eager and run after an unprofiled prefill. NInfer linear
  benches flush L2 ("cold"). Its projection and gating benches ran warm in a
  CUDA graph on 2026-10-09; `PROJ_CACHE=cold` tries to fix that, and the `cache`
  field records what each number actually used.
- FP8 small-T and A8 prefill kernels are not split by role. Their class is
  compared against NInfer's GDN input ×48 + attention input ×16 + FP8 add ×72,
  so it may include our FP8 MLP projections.
- NInfer's head bench is FP8 full head + top-16 (`linear_topk --profile all`,
  `fp8-full`). The verify row uses U=5. Prefill uses U=1, matching one
  final-logits row.
- One-shot `StreamForward` is capped at 2048 rows, so `prof-*-pg19-8k` is
  expected to fail. The 8K section uses nsys when available. Otherwise it uses
  the first-2048-row profile ×4, which underestimates attention in later chunks.
- nsys totals cover every prefill pass in the run: warmup, timed, and the
  wiki-2k partition check. Divide with `--nsys-passes`; the defaults are
  assumptions to confirm. Decode-only kernel names are dropped from nsys data.
- NInfer MTP4 runs with FP8 KV and ours with BF16 KV. NInfer has no per-phase
  round split, because `ninfer_qwen3_5_mtp_round_bench` exited 1 on 2026-10-09.

## Unconfirmed

- NInfer bench flags not seen in a successful run: `--cache cold` on
  `ninfer_gdn_input_proj_bench`, `ninfer_attn_input_proj_bench` and
  `ninfer_gdn_gating_proj_bench` (warm is the fallback); `--t-sweep 8192` on the
  linear benches; `--tokens 512,2048` on `ninfer_gdn_gating_proj_bench` (only
  `--tokens` up to 16 is known to work).
- `ninfer_rmsnorm_bench` takes no shape flags and prints `dflash2_hidden`
  T=1..2048 at D=5120 (cold, graph). The parser uses the nearest T.
- There is no NInfer bench for GDN recurrence, attention core, conv or quantize.
  `HELP_UNKNOWN=1` saves `--help` for every other `ninfer_*_bench`, so they can
  be checked.
- The `nsys stats` report name differs between versions (`cuda_gpu_kern_sum`
  vs `gpukernsum`). Both are tried. The parser picks up
  `nsys-prefill-<p>_*kern*sum*.csv`.

## Validation (local, 2026-10-11)

- `bash -n collect.sh` and `shellcheck -S warning collect.sh`: clean.
- `python3 budget.py --selftest`: ok. It builds a synthetic trial covering every
  section, nsys pass division, a mapping rule and causes. It also checks the
  real summary citations and that a fake citation is caught.
- `python3 budget.py --seed-from-summary`: renders 5 sections with no citation
  problems.
- `--trial` on a scratch directory symlinked to existing evidence (the 2026-10-09
  op benches, the final2 decode profile, the 2026-10-08 verify profile, the
  2026-10-06 prefill profile, the rerun-spec MTP4 run and final-chunk wiki-2k)
  parsed every format. The 2026-10-06 wiki-2k prefill profile has
  `completed=false`, and the tool reports that in the section notes.
