# Re-match against NInfer 64d10fbf on the fix-wave stack (2026-10-23)

Status: stage A complete; stage B (prefill attribution and lanes) in progress.

## Setup

- Carrack GPU0, RTX 5090, driver 615.71.09; model `qwen3_8_27b_nvfp4.ninfer` (sha256 74d2c571...), same file both sides.
- Ours: bundle built from `a967d9d5f` (code `6c0632820`). NInfer: `64d10fbf`, `ninfer-serve` sha256 recorded in
  `../evidence/rematch-20261023/matched/manifest.json`.
- Runner `../evidence/matched-runner-20261017/run-matched.sh`, unchanged from the Oct 21 run: 7 AB/BA pairs, 256 output
  tokens, capacity 40960, NInfer `--prefill-chunk 2048`, cells `mtp0-bf16`, `mtp4-bf16`, `mtp4-fp8` and `fastest` at
  512/2048/8192/32767 input tokens. Run 11:59 to 14:15; 224 of 224 samples valid; gate `complete=true`.
- Only our `fastest` env changed from Oct 21. It added `KV_FP8_GROUPED=on`, `KV_FP8_PROMPT_MMA=on` and
  `SESSION_ZERO=device` to `SPECULATION=mtp4 MTP_SESSION_REUSE=on VERIFY_DOWN_ADD=on VERIFY_FP8_SWIGLU=on
  KV_DTYPE=fp8 KV_FP8_VERIFY_MMA=on`. NInfer's fastest stays `--kv-dtype fp8 --spec mtp --draft-tokens 4 --lm-head-draft`.
- The runner exits 1 because the semantic gate is FAIL (parity is not reached in every cell). It is not a harness failure.
- Attempt 1 failed in 2 minutes before measuring: the runner derives `OURS_XTASK` from `R`, which pointed at the source
  tree. Attempt 2 passed absolute bundle paths. Both are in `../evidence/rematch-20261023/` (`attempt1/` on Carrack only).

## Result

Full per-metric table with CIs: `../evidence/rematch-20261023/comparison.md`. Ratio is ours/NInfer (lower is better
except decode tok/s).

The plain cells (`mtp0-bf16`, `mtp4-bf16`, `mtp4-fp8`) reproduce Oct 21 within 0.4% on every metric. The harness, the
machine and both binaries behave the same, so the `fastest` changes below come from the new flags.

| Fastest cell | Full request, Oct 21 -> today | MTP round | Target prefill | Decode tok/s | Acceptance ours / NInfer |
|---|---|---|---|---|---|
| 512 | 1.1405 -> **1.1957** | 1.1169 -> 1.1321 | 0.8596 -> 0.8941 | 0.8702 -> 0.8260 | 0.557 / 0.616 |
| 2048 | 1.1621 -> 1.1783 | 1.1350 -> 1.1320 | 1.0252 -> 1.0987 | 0.8494 -> 0.8391 | 0.690 / 0.731 |
| 8192 | 1.0390 -> **0.9919 (PASS)** | 1.1872 -> 1.1252 | 1.1205 -> 1.1603 | 0.9920 -> 1.0718 | 0.571 / 0.414 |
| 32767 | 1.3221 -> **1.2306** | 1.4092 -> 1.1876 | 1.2332 -> 1.2112 | 0.6425 -> 0.7732 | 0.739 / 0.736 |

- The grouped FP8 decode kernels (F1b) shorten rounds at long context: -5% at 8K, -16% at 32K. 8K full request is now
  ahead of NInfer (CI [0.9918, 0.9923]); part of that is acceptance (0.571 against NInfer's 0.414 on this prompt).
- Short context got worse: 512 full request 1.14 -> 1.20 and 2K 1.16 -> 1.18. Rounds did not change there; acceptance
  fell (512: 0.557 against 0.616) and prefill rose with `KV_FP8_PROMPT_MMA` (2K prefill 1.025 -> 1.099). F2 should not
  be part of the short-context fastest profile.
- Target prefill is now the largest remaining long-context gap: +92 ms at 8K (1.160) and +587 ms at 32K (1.211). The
  remaining round gap is 2 to 3 ms (1.13 to 1.19), with NInfer at 16.0 to 16.9 ms per round.
- With BF16 KV and no speculation, prefill is 1.112 at 8K and 1.116 at 32K, so the prefill gap is not specific to FP8 KV.

## Next

Stage B profiles target prefill on both engines at 8K and 32K (`../evidence/rematch-20261023/prefill-profile.sh`,
`attribute.py`); the code-level candidates are in `../evidence/rematch-20261023/source-comparison.md`.
