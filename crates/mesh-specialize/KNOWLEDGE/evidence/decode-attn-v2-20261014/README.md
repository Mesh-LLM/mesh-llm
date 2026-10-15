# BF16 decode attention v2 qualification — 2026-10-14

- Flag: `MESH_SPECIALIZE_DECODE_ATTENTION_KERNEL`; `v1` default vs `v2`.
- BF16 KV, MTP off, capacity 40960; Carrack RTX 5090.
- Selection PASS: OFF selects v1; ON selects v2.
- Identity DIVERGENT in 5/5 cases; prompt IDs were identical.
- First divergence: 512@28, 2048@21, 8192@64, 32767@28, eager 8192@64.
- Graph and eager synccheck: 0 errors.
- Graph racecheck (`attention_split` regex): 0 hazards.
- Eager racecheck NOT RUN: 50 GiB MemAvailable preflight failed; UNQUALIFIED.
- Timing: 7 AB/BA pairs, 42 valid samples.
- Decode ON/OFF: 1.0237 (512), 1.0287 (8192), 1.1023 (32767).
- Full request ON/OFF: 0.977, 0.976, 0.952; prefill parity.
- Gate parity; complete; gate exit 0. Cells: 512 PASS, 8192 parity, 32767 parity.
- Sample label corrected from `mtp0` to `off`; raw data unchanged.
- Decision: NOT promoted. Keep v2 opt-in and default v1.
- Output divergence changes arithmetic; measure decode-path quality before considering default.
- Timing gain is not claimable as a default gain; this is the most promising remaining decode lead.
- `report.json`, `gate.json`, identity/selection summaries, qualification summaries,
  sanitizer logs, samples, script, and console log are retained here.
- Raw per-run benchmark JSONs and files over 200 KB are excluded; see `raw-manifest.txt`.
