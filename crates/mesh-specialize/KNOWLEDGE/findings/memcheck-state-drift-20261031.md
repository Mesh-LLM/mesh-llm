# Memcheck-only Run/Skip state drift in the prefill boundary check (2026-10-31)

Symptom: `qwen-prefill-boundary-check` (FP8 KV, 4097 tokens, chunk 2048, MTP4, graphs auto) fails
Run-vs-Skip state identity under compute-sanitizer memcheck. The failure appears as
`target/layers.N.gdn.recurrent` or `target/layers.N.attention.k`, at a different layer each time, on
either the Run or the Skip side. Memcheck itself reports 0 errors. The drift is small: at most 4.2e-4 in
GDN recurrent state. FP8 K codes differ by +-1 because the BF16 K row maximum, and so the row scale,
already differs before encoding.

Discriminator (`/data/parity4-evidence-20261025/gdn-repro2-20261031`, `inputs/gdn-memcheck-repro.sh`):

| Arm | Failures |
|---|---|
| memcheck, filter = prompt attention | 1/2 |
| memcheck, filter = unrelated kernel | 2/2 |
| memcheck, filter matching NO kernel | 3/3 |
| memcheck, unfiltered | 1/3 |
| memcheck + device pool off / TMA off / producer mainloop off | 1/3 / 3/3 / 0/3 |
| initcheck, unfiltered | 0/1, and 0 uninitialized reads |
| CUDA_LAUNCH_BLOCKING=1, no sanitizer | 0/3 |
| plain, no sanitizer | 0/3 |

Earlier control (`gdn-disc-20261031`): 6/6 failures with PREFILL_ATTN_VECTOR_IO on and off, so it is
independent of the candidates. Clock and throttle traces (250 ms) show no thermal or power difference
between passing and failing trials.

Code reading (`.omo/notes/gdn-memcheck.md`) found none of the usual causes. Prefill uses no atomics, the
split-K reduce sums in a fixed order, and prefill runs on one in-order stream. The arena is
0xa5-filled, so a stale read would give garbage rather than 1e-4 drifts. The check synchronizes before
downloading.

Conclusion: production and initcheck runs are deterministic. The drift needs memcheck attached, and
instrumenting no kernel is enough to trigger it. Root cause not found.

Decision (user, 2026-10-31): qualification memcheck rows gate on memcheck's own error count. Run/Skip
identity for the same case is enforced by its synccheck and racecheck rows. Implemented in
`run-qualification.sh` (b7421a2f80).
