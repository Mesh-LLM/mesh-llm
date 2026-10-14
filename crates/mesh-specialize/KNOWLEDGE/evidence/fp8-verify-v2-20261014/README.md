# FP8 verify attention v2 — 2026-10-14

**Verdict: NOT promoted.** `MESH_SPECIALIZE_KV_FP8_ATTENTION_KERNEL=v2` remains opt-in; default stays v1.

- Selection proof: PASS.
- Token identity: DIVERGENT in 4/6 cases. For both mtp1 and mtp4, pg19-512 diverges at index 118 and pg19-8k at index 4; wiki-2k is identical. This is an arithmetic change in verify attention.
- Graph synccheck: rc 11 despite `ERROR SUMMARY: 0 errors`; the process didn't terminate successfully. This matches the unexplained rc11 pattern in the old teacher graph synccheck (item 22).
- Eager synccheck: 0 errors. Filtered graph/eager racecheck: 0 hazards.
- Timing gate: FAIL, 84 valid samples. Decode ON/OFF ratios:

  | MTP | 512 | 2048 | 8192 |
  |---|---:|---:|---:|
  | mtp1 | 1.011 | 0.977 | 0.925 |
  | mtp4 | 1.023 | 1.076 | 1.438 |

  Since outputs diverge, decode differences include acceptance-rate changes. The mtp4 8192 gain is not attributable to the kernel and is not claimed.

Open follow-ups: measure long-window NLL quality of v2 vs v1 (the scorer now supports 8192) and diagnose graph synccheck rc11.

The finding note `findings/fp8-attention-v2-first-batch.md` was already staged
and is intentionally unchanged. The unstaged continuation ledger was updated.
