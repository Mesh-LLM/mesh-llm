# Stage-3 defaults quick benchmark vs NInfer dev (2026-10-25)

Fast matched pass of the promoted stage-3 defaults (commit `0f35b487bc`) against NInfer dev `2c94555b` on
Carrack GPU0, Qwen3.8-27B NVFP4. Same runner, inputs and NInfer arguments as the stage-3 final matched run,
REPS=3 instead of 7, config `mtp4-fp8` only. Our side set nothing beyond the runner's own
`MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_KV_DTYPE=fp8`: every qualified lane came from the new
defaults, confirmed live in the sample reports (`prefill_small`/`prefill_residual_norm` enabled,
`verify_down_add` selected, `kv_fp8_verify_v2` dispatching, GDN on the `ninfer` silu path).

Bundle: `bundle-hashes.txt` (xtask `aba276f3…`, PTX `335af839…`, source `bc45c9ee…`), built on Carrack from
the shipped `source.tar.gz` of HEAD; ptxas clean, 91 lane tests passed there. NInfer dev worktree rebuilt at
the same commit (`build/rtx5090-dev`, `build/apps` symlink; the service build `~/dev/oss/ninfer/build` was not
touched). 12/12 samples valid, `gate.json` complete, strict parity gate verdict FAIL (prefill and 32K full
request remain above 1.0, as expected).

## Ratios (ours / NInfer, lower is better)

| Cell | Metric | Old defaults | Qualified flags (7 pairs) | **New defaults (3 pairs)** | Verdict |
|---|---|---|---|---|---|
| 8K | target_prefill_ms | 1.1130 | 1.0517 | **1.0615** | FAIL |
| 8K | full_request_ms | 1.2940 | 0.9228 | **0.9565** | **PASS** |
| 8K | mtp_round_ms | 1.4179 | 0.9043 | **0.9052** | **PASS** |
| 8K | decode_tok_s | 0.7612 | 1.1329 | **1.1322** | **PASS** |
| 32K | target_prefill_ms | 1.2315 | 1.0581 | **1.0757** | FAIL |
| 32K | full_request_ms | 1.7839 | 1.0526 | **1.0817** | FAIL |
| 32K | mtp_round_ms | 2.7869 | 0.9255 | **0.9274** | **PASS** |
| 32K | decode_tok_s | 0.3322 | 0.9523 | **0.9514** | FAIL |
| both | peak_mem_mib | 0.79 | 0.80 | **0.80** | PASS |

Medians: 8K ours 609.63/2243.95 ms vs NInfer 574.32/2349.30 ms (prefill/full); 32K ours 3002.13/4357.60 ms
vs 2788.58/4026.59 ms.

## Reading

The new defaults are close to the explicit qualified stack on round time. The qualified
run also set three Phase-0 fastest-stack flags that were not part of the approved promotion and remain
default-off — `MESH_SPECIALIZE_SESSION_ZERO=device`, `MESH_SPECIALIZE_MTP_SESSION_REUSE=on`,
`MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk`. These differences were not isolated, so they do not
establish the cause of the ~1% prefill and ~3% full-request delta versus the qualified
column. NInfer used its default full proposal head; ours used the indexed Q4 head.
Use the earlier `fastest` comparison, which selects NInfer's optimized proposal head,
for the proposal-head-matched result. The report also retains historical request-time
boundaries and rendered-text rather than server-token-ID prompt proof.

Where we stand at defaults with FP8 KV: MTP round beats NInfer by 9.5% (8K) and 7.3% (32K); 8K full request
is 4.4% faster than NInfer; 32K full request is 8.2% slower, dominated by target prefill (+7.6%) plus the
separate draft prefill (~116 ms). BF16 KV startup is unchanged (KV dtype still defaults to bf16).

## Environment states

`services-before/after.txt`: `ninfer-qwen38` and `battlecity-comfy` inactive before and after.
`containers-before.txt` shows the run window with `comfyui-mcp` stopped (GPU0 user, per the standing
"stop, restart after" instruction); `containers-after.txt` was written by the launcher before the restore.
`comfyui-mcp` was restarted after the run (Up, healthy) and GPU0 returned to its 935 MiB baseline.
`cleanup.json`: restored=true, run_rc=1 (strict gate FAIL, not a run failure).

Harness: `run.sh`; raw outputs stay in `matched-defaults/` on Carrack
(`/home/ndizazzo/dev/mesh/worktrees/stage3-defaults-20261025`).
