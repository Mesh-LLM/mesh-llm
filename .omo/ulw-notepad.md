# Ultrawork Notepad — close mesh-specialize vs NInfer d44ab584 single-request gap (Qwen3.8-27B NVFP4, 5090)
Started: 2026-10-10
## Contract
Section 9 gates: every cell median >= NInfer, paired 95% CI excludes >3% regression; full-request incl draft prefill; defaults; same quality/memory; no wrong tokens/sanitizer findings.
## Facts
- SSH: carrack.patio51.com (not `carrack`). Mirror /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003 at c05022e79 (differs from local HEAD a957d4237!).
- Docs under crates/mesh-specialize/KNOWLEDGE (quality-gates in findings/).
## Now
## Todo
## Findings
## Learnings

## User rule (m0379)
Correctness gate = our output matches NInfer output (same prompt/settings). Matching/beating NInfer on correct output clears acceptance. Serial-greedy self-equality is no longer the gate.

## Handoff correction, 2026-10-12

Read .omo/ninfer-measure-iterate-handoff-20261012.md and .omo/ninfer-original-task-contract-20261012.txt for the current continuation state. Earlier HEAD, mirror and gate notes above are historical. The user later selected quality parity against same-KV-dtype NInfer with frozen NLL/determinism/no-degeneration thresholds, not bit-exact tokens across arithmetic-changing profiles.

Canonical HEAD at handoff: ee75e0e47f04a8c7ea62960924333777a26a5423, branch codex/issue-1393-feasibility. The user's dirty tools/xtask/src/specialize/stream_speculation.rs must remain unstaged and untouched.

Carrack checked at 2026-10-12T23:31:13-04:00: w63 completed, no GPU trials queued/running, ninfer-qwen38 restored active. w63 FC-window change is token-identical on 512/2K/8K and saves about 3% draft-prefill time. Its test/docs commits remain owed. Latest seven-pair w56 comparison fails all 15 tested cells overall; the required full MTP1/FP8 matrix and several measurement/quality/edge gates remain incomplete.
