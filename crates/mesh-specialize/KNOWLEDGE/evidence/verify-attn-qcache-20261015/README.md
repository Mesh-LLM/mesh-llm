# Verify attention Q-cache qualification (2026-10-15)

- Identity: 4/4 PASS, 256 generated tokens each; MTP1/MTP4 × pg19-8K/wiki-32K.
- Selection: `verify_attention_kernel=v2_qcache`, `selected=true` when enabled; selection count was not reported.
- Synccheck: eager 0 errors; graph exited 11 with `ERROR SUMMARY: 0 errors`, no valid benchmark report. This is FAIL, consistent with teacher and FP8 v2 graph synccheck failures.
- Racecheck: graph and eager `regex=qcache` each report 0 hazards. No OOM.
- Timing gate: parity; 14 valid samples per cell. Decode ON/OFF ratios: MTP1 8K 1.00083, MTP1 32K 1.00066, MTP4 8K 1.00277, MTP4 32K 1.00163; all `improvement_supported`.
- PTXAS: Q-cache 129 registers, position kernel 186 registers, 0 spills, 73,728 B dynamic shared memory; v2 uses 136 registers.
- Decision: NOT promoted. `MESH_SPECIALIZE_VERIFY_ATTENTION_QCACHE` remains opt-in and default-off, blocked on graph synccheck rc=11 (continuation item 22).

Receipts are retained alongside this summary. Identity benchmark JSONs above 500 KB are represented in `raw-manifest.txt` with source path, size, and SHA-256; input token dumps and binary/profile/database artifacts are excluded.
