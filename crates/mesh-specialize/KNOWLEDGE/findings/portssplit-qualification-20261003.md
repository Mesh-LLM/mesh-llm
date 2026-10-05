# Portssplit decode stack qualification, 2026-10-03

Status: quality gate PASS, whole-model memcheck and synccheck clean, whole-model racecheck OOM (NOT RUN), per-kernel memcheck/synccheck/racecheck of the three new kernels clean. Promoted to default on 2026-10-03 (see "Default" below).

## Default

With no `MESH_SPECIALIZE_*` variables set, the stream bench now selects stream execution, A16 FP8 decode, Ninfer GDN decode, split-decode attention, paired-FP64 A/B and PRMT NVFP4 decode. Teacher-forced scoring still runs legacy unless `MESH_SPECIALIZE_EXECUTION=stream` is set. Trial `perf-defaults-20261003-h` (evidence dir, script `perf-bench-20261003-h.sh`, xtask `88f4e1ba...`, PTX `6e709076...`) ran defaults against explicit portssplit, forward/reverse: decode 59.71/59.53 tok/s for both, prefill 306/328, and all 256 generated tokens identical at 106 and 512 inputs. Gates on the flip: macOS tests 461, host and Linux-target Clippy, no-console-print, Carrack native tests 746+26.

Wide NVFP4 prefill (`nvfp4_prefill_wide`, 32x128 tiles, 256 threads, same ABI as `nvfp4_linear`) is now wired into the stream path and is the default NVFP4 profile (`MESH_SPECIALIZE_NVFP4_PROFILE=baseline` restores the old kernel). It is bit-exact. Trial `perf-wide-20261003-i` (xtask `baa46963...`) ran defaults against `wide-prefill`: prefill 306.2 -> 323.4 tok/s at 106 inputs and 328.2 -> 349.0 at 512, decode unchanged at 59.7/59.5, and every generated token identical. Trial `perf-widedefault-20261003-j` (xtask `7980ceb4...`, PTX `6e709076...`) confirms the default selects it: prefill 323.4/348.9, tokens identical to trial i. The gain is small because NVFP4 is about 12% of prefill time; `fp8_prefill_exact` is 46-56%. Gates: macOS tests 461, host and Linux-target Clippy, no-console-print, Carrack native tests 746+26.

Native FP8 prefill (`fp8_prefill_native`, 32x64x64 tiles, 128 threads) is now wired into the stream path and is the default FP8 profile (`MESH_SPECIALIZE_FP8_PROFILE=exact` restores the bit-exact control; MLP workspace still requires `exact`). It changes arithmetic. Trial `perf-native-20261004-k` (xtask `896c89f1...`) ran defaults against `native-prefill` and `native-prefill-short`: prefill 323.5 -> 602.8 tok/s at 106 inputs and 348.8 -> 579.8 at 512, decode unchanged at 59.7/59.5, first token divergence at 8 and 14. Decode-mode scoring of the full stack with native prefill (`score-native-20261004-a`, `cmp-native.json`) passes the gate: NLL -0.205% overall (chinese -0.331%, english long -0.220%, english reference +0.032%, code -0.444%), 0.0488% of targets lose more than 2 nats, -0.165% against Ninfer BF16, full-logit hashes identical across two runs. Decode-mode scoring prefills only through the first scored row of each window, so it exercises native prefill on prefixes of up to 256 rows. Trial `perf-nativedefault-20261004-l` (xtask `01c7a8ab...`, PTX `6e709076...`) confirms the default selects it: prefill 603.2/578.7, every token identical to `native-prefill` in trial k. Gates: macOS tests 461, host and Linux-target Clippy, no-console-print, Carrack native tests 746+26.

Fused FP8 residual decode (`fp8_a16_linear_add_decode`, Ninfer `fp8_linear_add_decode` port) and Ninfer prompt attention (`attention_prompt_bf16`, FA2 tensor-core port of `prompt_bf16.cuh`, rows >= 9) are now defaults (`MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE=separate` and `MESH_SPECIALIZE_PROMPT_ATTENTION=baseline` restore the old paths). Both change arithmetic. Trial `perf-ub-20261004-m` (xtask `2ef18d16...`, PTX `90e3166e...`) at 106/512 inputs: defaults 59.72/59.54 decode, 601/580 prefill; fused residual 60.43/60.27 decode; prompt attention 646/799 prefill; both 60.42/60.26 decode, 647/798 prefill. `san-ub-20261004-a`: `attention-prompt-check` normal/memcheck/synccheck/racecheck all clean (0 errors, 0 hazards), whole-model memcheck and synccheck of both clean; the residual kernel has no standalone check, so no racecheck. Decode-mode scoring with both on top of native prefill (`score-ub-20261004-a`, `cmp-ub.json`) passes: NLL -0.080% overall (chinese -0.232%, english long -0.139%, english reference +0.292%, code -0.495%), 0.0570% of targets lose more than 2 nats, -0.041% against Ninfer BF16, full-logit hashes identical across two runs. With no environment variables, `perf-ubdefault-20261004-n` (xtask `32e5274e...`, PTX `90e3166e...`) runs 60.42/60.25 decode and 645/797 prefill, and every generated token matches the explicit both-on run in trial m. Gates: macOS tests 463, host and Linux-target Clippy, no-console-print, Carrack native tests 758+26.

Chunked GDN prefill (`gdn_chunk_prepare/solve/finish`, 16-row chunks) is now the default GDN prefill schedule (`MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=recurrent` restores the serial recurrence). It changes arithmetic. Trial `perf-fus-20261004-o` (xtask `c16f9fe5...`, PTX `4277d85e...`) at 106/512 inputs: defaults 60.31/60.20 decode, 644/798 prefill; chunked GDN 60.30/60.18 decode, 749/949 prefill (+16%/+19%), first divergence at token 8. The same trial measured the opt-in Ninfer GDN decode fusions (`MESH_SPECIALIZE_GDN_FUSION_SCHEDULE=ninfer`, `gdn_norm_gating_ninfer` and `fp8_a16_gdn_conv_decode`): 60.19/60.05 decode, no gain, so they stay opt-in and unqualified. Decode-mode scoring with chunked GDN on top of the residual and prompt-attention stack (`score-gdnc-20261004-a`, `cmp-gdnc.json`) passes: NLL -0.156% overall (chinese -0.155%, english long -0.160%, english reference -0.032%, code -0.481%), 0.0529% of targets lose more than 2 nats, -0.117% against Ninfer BF16, full-logit hashes identical across two runs. With no environment variables, `perf-gdncdefault-20261004-p` (xtask `cd2d2ba1...`, PTX `4277d85e...`) runs 60.36/60.23 decode and 750/952 prefill, and every generated token matches the explicit chunked run in trial o. The same tree carries an opt-in 2048-row stream limit (`MESH_SPECIALIZE_STREAM_MAX_ROWS`, default 512, used by `qwen-chunked-bench` and `stream-check`); it is untimed and wide NVFP4 prefill is qualified only to 512 rows. Gates: macOS tests 464, host and Linux-target Clippy, no-console-print, Carrack native tests 769+26.

Whole-token decode graph replay (`optimizations/decode-graph.md`) is the default (`auto`) since 2026-10-04. It is bit-identical: trial `perf-mg-20261004-q` (xtask `b8f9fad3...`, PTX `85f17cce...`) measured eager defaults 60.36/60.23 decode, graph 61.27/61.13 (+1.5%), prefill unchanged 750/952, all tokens identical. The same trial measured the opt-in Ninfer sliced-K MMA head (`MESH_SPECIALIZE_HEAD_SCHEDULE=mma`, `fp8_a16_head_mma`): 60.40/60.27, +0.1%, tokens identical to the GEMV head on both prompts; it stays opt-in and has no standalone oracle check. With no environment variables, `perf-graphdefault-20261004-r` (xtask `efbb55aa...`) runs 61.27/61.13 decode and 750/952 prefill, tokens identical to trial q; `san-graph-20261004-a` whole-model memcheck and synccheck 0 errors. Gates: macOS tests 464, host and Linux-target Clippy, no-console-print, Carrack native tests 779+27.

Since 2026-10-04 the defaults also match Ninfer's decode choices: the sliced-K MMA head (`HEAD_SCHEDULE=mma`), the GDN norm/gating and QKV conv fusions (`GDN_FUSION_SCHEDULE=ninfer`) and the NVFP4 SwiGLU A16 GEMV (`NVFP4_SWIGLU_SCHEDULE=a16`). The old choices stay selectable as `gemv`, `separate` and `separate`. Our ports of the two fusions are slower than the separate kernels: trial `perf-ninferdef-20261004-s` (xtask `f9151b08...`, PTX `85f17cce...`) measured the previous defaults at 61.27/61.13 decode and the new defaults at 59.98/59.83 (-2.1%), prefill unchanged 748/952; tokens diverge at 8 (106) and 131 (512). Decode-mode score `score-ninferdef-20261004-a` (`cmp-ninferdef.json`) passes the gate: NLL -0.287% overall, every domain below control, 0.033% of targets lose more than 2 nats, -0.248% vs Ninfer BF16, full-logit determinism equal across two passes. Recovering the 2.1% means tuning the fusion and SwiGLU ports, not turning them off. Carrack native tests 779+27.

The 2.1% came back the same day. The stream SwiGLU path now calls a second entry, `nvfp4_swiglu_a16_act`, which shares the mainloop with the legacy 15-argument kernel but stores only the BF16 activation; the legacy resident path keeps the six-output kernel. The GDN conv fusion folds the 6,144 Z rows into the same A16 GEMV as the 10,240 QKV rows (16,384 rows, one launch) and drops the separate Z launch; the decay output stays because both recurrence kernels read it. Trial `perf-wave1-20261004-t` (xtask `6a70c3a0...`, PTX `a5d8da51...`) measured the defaults at 62.37/62.22 decode and 750/952 prefill, with generated tokens identical to the scored `perf-ninferdef-20261004-s` defaults, so the existing score still applies. The old separate kernels measured 61.26/61.12 in the same trial. Carrack native tests 779+27; the new entry and the conv kernel have no `.local` traffic. No new sanitizer run on this combination.

The stream row ceiling now defaults to 2048 rows (`MESH_SPECIALIZE_STREAM_MAX_ROWS`, was 512), matching NInfer's 2048-row prefill chunk. Callers still pick their own row count and arena: `qwen-chunked-bench` uses 2048-row chunks, while `qwen-model-bench` and `qwen-model-score` still request 512. Trial `chunk-2048-20261004-u` (32 outputs, two repetitions, forward and reverse) measured wiki-2k at 948.5 prefill with 512-row chunks, 985.3 with 2048-row chunks and 810.5 with 2048 rows on the baseline NVFP4 kernel; pg19-8k measured 935, 975 and 802. Every variant produced the same tokens for each prompt, which is token-level (not full-logit) evidence that wide NVFP4 prefill matches `nvfp4_linear` from 513 to 2048 rows. Trial `chunk-2048default-20261005-v` (xtask `f8ef7a6d...`, PTX `a5d8da51...`) confirmed that the no-env default equals the explicit 2048 setting: 985.5/974 prefill, 61.93/59.71 decode, identical tokens. Larger chunks buy only 4%, so the prefill gap to NInfer sits in the kernels, not the chunk size.

NInfer A8 and A4 prefill MMA ports are the default since 2026-10-05 (`MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE` and `MESH_SPECIALIZE_NVFP4_PREFILL_SCHEDULE`, absent means `ninfer`; `native` and `wide` select the earlier kernels). Trial `perf-mmap-20261005-w` (PTX 5ab84735, xtask 79f7d547) measured prefill 828/1142 tok/s at 106/512 inputs against 750/952 for the previous defaults (A8 alone 789/1016, A4 alone 785/1062); decode unchanged at 62.4/62.2. Trial `chunk-mmap-20261005-x` with 2048-row chunks measured 1205.5/1187.7 tok/s at 2K/8K against 985.5/973.7. Every run, both ports alone and together, produced generated tokens identical to the previous defaults, so the scored stack stands without rescoring. ptxas: `fp8_a8_prefill_ninfer` 79 registers, `nvfp4_a4_prefill` 255 registers, both 0 spills. No sanitizer run on these kernels yet. Default confirmation trials: `perf-mmapdefault-20261005-y` (no environment, xtask d892777f) measured 827.3-828.2/1141.8 prefill and 62.36/62.20 decode, and `chunk-mmapdefault-20261005-z` measured 1205.2-1205.6/1191.6-1191.7 at 2K/8K; all generated tokens match the explicit both-on runs.

## Stack

Base: `MESH_SPECIALIZE_EXECUTION=stream AB_SCHEDULE=paired-fp64 NVFP4_DECODE_SCHEDULE=prmt STAGED_FP64_SCHEDULE=prefix-parallel-v2`.
Candidate adds `FP8_DECODE_SCHEDULE=a16 GDN_DECODE_SCHEDULE=ninfer ATTENTION_PROFILE=split-decode` (no reuse-input).
Control is the combined exact stream stack (`FP8_DECODE_SCHEDULE=vector16 FP8_QUANTIZE_SCHEDULE=reuse-input ATTENTION_PROFILE=staged-fp64`).
Timing from [ninfer-decode-ports-20261003.md](ninfer-decode-ports-20261003.md): 59.71/59.53 decode tok/s vs control 45.08/40.51 at 106/512 inputs.

## Scorer change

`qwen-model-score` used to reject `MESH_SPECIALIZE_EXECUTION=stream`, so the ported kernels could not be scored. It now accepts stream execution in decode mode only (`resident_model_score/stream.rs`). Each window gets a fresh session. The scorer prefills through the first scored row, then runs one-token forwards, and computes records on the host from the stream's BF16 head logits with the independent FP64 `row_logprob_topk_reference`. The report records `execution: stream` and the stream dispatch report. Control and candidate both go through this same path, so they share head rounding.

## Score (current gate, quality-gates.md)

Corpus `ninfer-ppl-1m-v1-slice12k`, 512/256 windows, 49,148 targets, decode mode, full-logit hash on. Comparator `validation/scripts/compare_scores.py --decode-only --repeat --ninfer` (Ninfer BF16-KV report from reassess-20260928). Verdict PASS.

| Row | Result | Limit |
|---|---|---|
| Mean NLL vs control, overall | -0.188% (1.62141765 -> 1.61836724) | <= +0.5% |
| Chinese / English long / English ref / code | -0.384% / -0.230% / +0.123% / -0.364% | <= +1% each |
| Targets losing > 2 nats | 0.0326% | < 0.1% |
| Mean NLL vs Ninfer BF16 (1.620777) | -0.149% | <= +0.1% |
| Full-logit determinism (portssplit vs repeat) | identical hashes | identical |
| Decode-mode scoring, a16 dispatch counters > 0 | PASS | required |

Reported only: top-1 agreement 94.70%, mean common-partition KL 0.0167, p99.9 0.821. The stream-scored control lands +0.040% above Ninfer (`cmp-ctl.json`).

## Generation

Trial g bench outputs for story-128 and pg19-512 (256 greedy tokens each) for control, portssplit and portsswiglu all have max 8-gram repeat count 1. No degeneration.

## Sanitizers

qwen-model-bench story-128, 3 output tokens, 1 repetition, GPU0 exclusive.

| Tool | Result |
|---|---|
| memcheck | exit 0, 0 errors |
| synccheck | exit 0, 0 errors |
| racecheck (32G cap) | OOM-killed after 71 s, exit 143, empty report |
| racecheck (52G cap) | OOM-killed after about 2 min, exit 143, empty report |
| racecheck (56G cap, 8-token prompt, 2 outputs), trial c | OOM-killed after 70 s, exit 143, empty report |
| trial d | invalid filter syntax (`regex:`), exit 1, not a run |
| racecheck (56G, 8 tokens, 2 outputs, `--kernel-name regex=attention_split\|fp8_a16\|gdn_recurrent_ninfer`, memcpy-async off), trial e | OOM-killed after about 70 s, exit 143, empty report |

Peak host memory does not depend on prompt length or on which kernels are instrumented, so the cost comes from racecheck tracking the whole model's device allocations (about 24 GB of weights plus arena). Racecheck on the whole model does not fit in the 62 GiB host, so the new kernels were checked one at a time on small synthetic inputs instead.

### Per-kernel checks (trial `san-kernels-20261003-a`)

Script `san-kernels.sh`, GPU0 exclusive, services restored active and Ninfer health 200 afterward. Each check ran normally and under memcheck, synccheck and racecheck (one worker, memcpy-async off), with `--kernel-name` limited to the kernel under test. All 12 runs exited 0 and every report has `all_passed: true`.

| Check | Kernel filter | Cases | Sanitizers |
|---|---|---|---|
| `feature-gdn-ninfer-check` (new) | `gdn_recurrent_ninfer` | rows 1, width 128, heads 1/1 and 2/4; output, unrounded and state vs FP64 `gdn_recurrent_reference`, repeat launch identical | 0 errors, 0 hazards |
| `feature-projection-check` | `fp8_a16` | fp8_a16_decode [n,k] 5x256, 17x512, 33x5120 vs FP64 reference | 0 errors, 0 hazards |
| `attention-v2-check` | `attention_split` | split decode/prefill/reduce, rows 1-8, past 0 to 32767 | 0 errors, 0 hazards |

These cover the kernels' own memory access and synchronization at these shapes. They do not race-check the full model schedule (inter-kernel ordering in the stream arena), which still has no racecheck. xtask 14ad4c5f6f4b37db3bd11c2a628572c4943497652db01864f6b8e53b7b298e59, PTX 6e709076c75b1c07cfb1f470d0edb24b729004fefd6b38728db7f803cbc31663.

## Hashes

xtask f6533403692f396e107eba3b52bd6adbeb43365d424d88d1eb7baf011832fafb, PTX 6e709076c75b1c07cfb1f470d0edb24b729004fefd6b38728db7f803cbc31663, artifact 74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82. The score `.bin` records are not in git. Their SHA-256 hashes are in `evidence/portssplit-qualification-20261003/score-records.sha256`.

## Gates on the scorer change

Mac 461 tests, host clippy, no-console-print, Linux-target clippy, Carrack native 746+26 tests.
