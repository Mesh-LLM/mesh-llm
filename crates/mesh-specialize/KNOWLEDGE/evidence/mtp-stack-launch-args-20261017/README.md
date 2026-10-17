# P6 stack launch-argument evidence, 2026-10-17

Reviewer status: APPROVED for allocation simplification only; see `review.md`.
Base HEAD `236cfaf60ad081d53ce30c541fd3fdb992a75d37`.
Captured existing receipts only; no Cargo, GPU, service, or archived analyzer execution.
Remote host: `carrack.patio51.com`.
R: `/home/ndizazzo/dev/mesh/worktrees/mtp-stack-mode-20261017.erALDt`.
Build results are directly under R, not a `results/` subdirectory; QA is R/qa-a.
Prior build: `/home/ndizazzo/dev/mesh/worktrees/mtp-stack-args-20261017.Pi7Phu`.

Final QA: 116 invocations, 58 pairs, 30 identity pairs, 28 timing pairs.
Actual modes: 54 default host-seed-device-suffix, 2 device-seed, 2 host pairs.
Timing gate: parity in four cells, seven pairs each; no CI-supported gain.
One of 24 diagnostic envelopes shows a small phase slowdown: MTP1/in512
`draft_teacher_seconds` candidate/baseline conservative 95% CI
`[1.000066353939046, 1.0012818337249627]`, lower is better.
The other 23 envelopes cross 1. Do not claim all-phase parity.
All compared prompt/token IDs, cursors, and acceptance/accounting match.
Both sides are OUR runtime. Historical stats side `ninfer` is baseline, not actual NInfer.
No device-allocation, function-cache, or arena change. Six host Vec constructions removed.
No sanitizer, Miri, cross-engine, quality, arbitrary-state, or full-matrix qualification.
Historical `ttft_ms` is target-prefill timing, not aligned request TTFT.
Gate capacity/provenance fields remain NOT VERIFIED; binding receipts are separate.

`remote/build.log` records paired host/PTX exits 0 and test counts 7, 2, 10 per side.
Candidate launch-argument tests: 6 passed. Prior build includes completion 29 plus 1 ignored,
progress 19, suffix 5, FP8 path 9, xtask 137, and corrected function-cache 2.
Initial prior-build task exit 1 stays failed: zero-test cache filter and receipt checks
were corrected in `prior-build/result-final.json`; initial receipts remain distinct.
Initial QA checker failed after six calls with eager graph schema KeyError `captures`.
`remote/qa-a/attempt1/` and the original failing check log retain that failure.
The corrected checker reused those raw calls; final task exit 0 is not a rewrite of attempt1.

`source/` and `p6-executable-delta.patch` compare only the three executable P6 files.
Both bench overlays hash to `671cd952ce99acefe5df2204a3355846a3b19d0cc9caf8142ad6ed2b8ad9de0c`.
Exact binary/PTX/archive/model bindings are in build-bindings and input-bindings receipts.
All check summaries, timing samples/ratios/CIs/stats/gate, plan/checker/report, cleanup,
task exits, and owned-reaping proof are retained under `remote/qa-a/`.
`original-inventory.jsonl` lists every scoped selected/excluded original path, bytes, SHA256.
Large manifests/archives/binaries and most successful full reports stay at original paths.
Four real reports retain eager/default, device-seed, and host examples; all raw argv/env/rc/log
contents are losslessly deduplicated in `raw-invocations.json` with original-path references.
Source-tree scope is the three executable files plus shared bench, not a fresh full-tree audit.
Captured remote/source/raw artifacts remain untouched; failure hashes stay in inventory.
Local README/review metadata and the finding were updated after review. The original
`fixed-local-source.json` values remain a captured historical binding; its added
`current_finding` binds the revised finding without relabeling the old digest.
Run `python3 -B verify.py` for size/hash/unexpected-file checks only, never analyzer execution.
`MANIFEST.tsv` covers every package file except itself; its external digest anchors the seal.
