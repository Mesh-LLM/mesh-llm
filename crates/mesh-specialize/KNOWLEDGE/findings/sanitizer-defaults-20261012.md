# Sanitizers on current defaults (2026-10-12)

Status: Clean.
Commit: 2c40c05dc (all defaults through wide-row draft prefill).
GPU: RTX 5090 (Carrack GPU0), driver 615.71.09.
Evidence: `KNOWLEDGE/evidence/sanitizer-defaults-20261012/` (`w55.sh`, `w55-sanrun-20261012/summary.tsv`).

Repro:

```
CASES="decode-nograph decode-graph mtp4-pg19 mtp4-pg19-nograph prefill-pg19 chunk-wiki2k" \
  bash crates/mesh-specialize/KNOWLEDGE/evidence/sanitizer-20261011/san.sh w55-sanrun-20261012
```

The six cases ran under memcheck, synccheck and racecheck (racecheck with the script's default launch count). All 18 runs exited 0 with 0 errors and 0 hazards. They cover the kernels added since the w22 pool run: lane-parallel verify and draft attention, paired FP8 verify/decode/MLP/prefill, pipelined prompt attention, the CTA-shared TMA destination, NInfer SiLU entries, RMSNorm v2 and wide-row draft prefill.

The graph-mode exit-11 failure on speculative GDN recorded in 2026-10-05 runs did not reproduce: `mtp4-pg19` (graphs on) is clean under all three tools.

The only stray output is `gpu-exclusive.sh: line 16: ninfer: unbound variable` from the shared helper after the run finished; it did not affect any result.
