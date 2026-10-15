# Loads-first decode qualification — 2026-10-14

## Reproducibility and correctness

- xtask: `16dc5aad…`; PTX: `f1b02ffb…`; model: `74d2c571…`.
- GDN, PAIR, and SWIGLU each passed identity qualification (3 inputs, 256 tokens).
- All three arms passed selection.
- For each arm, graph synccheck and racecheck reported 0 errors / 0 hazards with filter `regex=loads_first`.
- Timing: `mtp0-bf16`, seven AB/BA pairs; ratios are ON/OFF.

## Results

| Arm | Decode @512 | Decode @8192 | Full request | Decision |
|---|---|---|---|---|
| GDN | 0.9887 | 0.9894 | — | FAIL — REJECTED |
| PAIR | 1.0009 [1.000832,1.001197] (cell parity) | 1.0009 [1.000699,1.001107] (PASS) | — | PASS |
| SWIGLU | 1.0022 [1.002041,1.002238] (cell PASS) | 1.0019 [1.001855,1.002125] (cell PASS) | 0.9978 / 0.9984 | PASS |

## Decision

GDN is rejected and remains opt-in. PAIR and SWIGLU remain opt-in pending broader confirmation (MTP1/MTP4/FP8/32K). No default changed.

## Evidence layout

`loads-first-a/` contains the qualification script output, per-arm reports, samples,
selection/identity/sanitizer/gate summaries, and sanitizer `.log` files. Raw bench
JSONs are intentionally excluded; `raw-manifest.txt` records their SHA-256 and size.
