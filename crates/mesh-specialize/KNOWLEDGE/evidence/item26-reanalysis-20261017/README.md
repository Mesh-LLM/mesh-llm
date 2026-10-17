# Item26 diagnostic matrix recovery, 2026-10-17

Recovered historical-v1 diagnostics, not final item-26 qualification.
Corrected request-body validation admits 490 valid samples across 35 cells,
seven pairs per cell. The unchanged gate is FAIL with `complete=true`,
one PASS cell and 34 FAIL cells. No gains claim follows from this recovery.

All 3,238 original file hashes match before and after replay. Both original
hash manifests are included. Historical failed receipts remain untouched.
`provenance.json` records equality of every nonvalidation sample field.
The replay changed no numeric formulas, thresholds, GPU code, or services.

Historical ours MTP `decode_tok_s` includes draft prefill; NInfer excludes it.
Ours TTFT aliases target prefill, while NInfer includes prepare. Plain session
allocation is outside sequence timing; MTP includes allocation. Total warmup
work differs, including NInfer's mandatory hi/4 startup warmup. Server prompt
token-ID identity remains unverified; counts and rendered-text hashes do not
prove it. Quality and final peak-memory qualification also remain open.
`fastest` compares ours BF16 MTP4 against NInfer FP8 MTP4 + `--lm-head-draft`.
It is neither a matched-KV comparison nor proof of optimal profiles.

See [analysis](../matched-runner-20261017/analysis.md),
[audit](../matched-runner-20261017/AUDIT.md), and
[validation](../matched-runner-20261017/VALIDATION.md) for commands and limits.
`raw-manifest.tsv` records remote receipt paths, byte sizes, SHA-256 hashes,
and exclusions. Bulky samples and collector argv remain on Carrack.
`original-hashes-*.json` enumerate the 3,238 preserved original paths/hashes;
`raw-manifest.tsv` also records their current byte sizes and hashes.

Read-only integration observation: `ninfer-qwen38.service` active and
`http://127.0.0.1:1235/health` HTTP 200. No inference request was sent.
