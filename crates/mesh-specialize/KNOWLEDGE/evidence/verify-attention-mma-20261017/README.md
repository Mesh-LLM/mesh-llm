# Grouped MMA verify attention qualification — 2026-10-17

- Revisions: xtask `dcbe05bb…`; PTX `0dd8e1fd…`; model `74d2c571…`.
- ptxas: MMA 175 registers, no spill; v2 136 registers, 416 B stack.
- Operator MMA/v2: 0.664 at 8192 keys; 0.658–0.664 at 32767; all operator cases correct.
- Selection: OFF selects v2; ON selects v2_mma; 32 dispatches observed.
- Identity: first divergence pg19-512 at token 28 and pg19-8k at token 79 (MTP1 and MTP4); wiki-32k identical.
- Sanitizers: graph synccheck FAIL rc11 with 0 errors (same pattern as `graph-synccheck-rc11-20261015`); eager synccheck PASS; graph filtered racecheck PASS.
- Decode NLL delta 0, but the decode scorer does not exercise verify attention; verify-path quality is **UNMEASURED**.
- Seven pairs, 42 valid gate cases: mtp4@8192 decode 148.217/142.179 (+4.2%), full 0.97; prefill +0.06% **FAIL**. mtp4@32767 decode 185.326/174.246 (+6.4%), full 0.98 **PASS**. mtp1@32767 parity.
- Decision: kept opt-in (`MESH_SPECIALIZE_VERIFY_ATTENTION_MMA`, default off), not promoted: output diverges, verify quality is unmeasured, and graph synccheck exits rc11.

Receipts are organized by their Carrack source names. `raw-manifest.txt` records source path, SHA-256, and byte count for source receipts over 500 KB; these were intentionally not copied. See `p4-a/report.md` and `p4-a/gate.json` for compact summaries. This checkout had no `tests.log` on Carrack; test invocation results are in the `p4-a` run receipts. Preserved build-failure console/exit logs are not present in the recorded run root.
