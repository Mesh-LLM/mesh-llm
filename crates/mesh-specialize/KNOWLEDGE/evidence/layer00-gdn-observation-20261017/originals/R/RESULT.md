# One-shot layer00 observation, 2026-10-17

Exactly one workload invocation. GPU0 RTX5090, driver 615.71.09.
The frozen eager argv/env/cwd were retained; only xtask, identical PTX path,
and output path changed. Literal story106 IDs, depth1, capacity108, BF16,
DECODE_GRAPH=off, VERIFY_GRAPH=off, VERIFY_FUSED_GDN absent.
No inference, selector, oracle, tolerance, product, Git, or build edits.

Workload exit1 FAIL. Original strict checker exit1 FAIL. Observation checker
exit0 PASS. Orchestration exit0 means cleanup/evidence completed, not inference
success. Systemd ExecMainStatus=0, real terminal SubState=exited.

All complete strict cases equal eager. Every original top-level field is equal
except request.ptx_path and model_source.startup_verification_seconds:
30.032307641 -> 29.786468503000002. All strict criteria unchanged and failing.
accepted0 replay regions0 / fold127; accepted1 replay128 / fold0.
Original all_passed remains false. Tokens matching is not a correctness pass.

Diagnostic complete. Initial states equal base. A pending760 at M1; A2 g1=9662
at M1 on the same fork; B [760,9662] unrecorded M2; R same M2 recorded ordinal0.
Cursors remain106, unpoisoned. No full Recorded marker or cursor advancement.
Entry and first GDN only, before MLP. No expired intermediate/raw fused-M1 QKV.

B/R input both rows20480 bytes, full history61440 bytes, recurrent3145728 bytes
are bit-identical. All required neutrality checks pass. A/B row0 input10240
bytes is bit-identical. All comparison nonfinite-pair counts are explicitly0.

Same-two-token A2/B and A2/R have identical difference reports:
history1 differing word /1 byte; first index23435, bits14612 vs14611;
finite max abs9.5367431640625e-7, relative0.006756756756756757.
recurrent786382 differing words /1835594 bytes; first index0,
bits961029866 vs961062688; finite max abs0.12426471710205078,
relative1.9979288567488112. Relative uses max(abs(left),abs(right)).
History words/hashes/counts were independently checked from the captured words.
Recurrent counts/statistics are source-bound diagnostic reports; raw recurrent
arrays were not independently retained for recomputation.

History alignment A.row0=base.row1, A.row1=base.row2, B/R.row0=base.row2,
A.row2=B/R.row1 all match exactly. The same-two-token history difference is
in final row2 at channel2955. A/B ONE-vs-TWO is an observation only, not a
comparable final state:786432 differing recurrent words /2624214 bytes,
first index0 bits960161586 vs961062688, abs13.981589913368225,
relative1.9999872283982039, nonfinite0.

Narrow established fact: this isolated fixture already differs in persistent
layer00 same-two-token state before MLP, while recording is neutral for B/R.
The responsible arithmetic operation and causal link to all strict failures
remain unproved. No sanitizer, performance, full-model repair, or admission claim.
Possible next observation, not executed: source-reviewed live-boundary captures
around M1/M2 convolution and gate preparation to locate the first divergence.

GPU0 flock held. Before stop only ninfer service PID969131 owned GPU0;
exclusive GPU list empty. Only active user service ninfer-qwen38 was stopped.
Owned workload PGID1156670 reaped before restoration, remaining group empty.
ninfer restored active/running PID1156827; battlecity-comfy stayed inactive/dead
PID0. Health HTTP200 restored. Systemd MemoryMax48G, swap0, workload timeout900.

Preservation before/after matches23172 original control/source/build files.
Five Rust sources validated against diagnostic-sources.sha256 before launch.
Build receipt and its failed selector/checker/build snapshots retained unchanged.
Task-owned runner/checker compiled; LSP unavailable because basedpyright absent.
Runner owns lifecycle only; checker owns offline interpretation only. Both below
200 source lines. No product code changed. No new inference tests or builds run.
Final receipt.sha256 seals all new evidence except itself and its check log.
