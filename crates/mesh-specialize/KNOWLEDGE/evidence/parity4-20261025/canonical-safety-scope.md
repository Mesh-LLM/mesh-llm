# Bounded canonical sanitizer cases

Two full-matrix racecheck attempts ended without a completion summary: canonical
FP8 attention reached a 1,200-second timeout; NVFP4 ended on SSH exit 255 with
only the sanitizer header. Neither result is a clean safety verdict.

`MESH_SPECIALIZE_CANONICAL_CHECK_SCOPE=safety` now selects explicit, smaller
standalone operator cases for instrumentation. `full` and absent remain the
unchanged complete operator matrices. Inference never reads this diagnostic
selector, and the report labels bounded coverage explicitly.

Attention runs T2 and T5 across short causal boundaries with one/seven slots,
both position ABIs, every partial/output comparison, independent numerical
checks, future poison, and endpoint-specific poison. Timings are omitted. NVFP4
runs T2 and T5 for both SwiGLU and down-add, with one complete channel CTA and
random/cancellation/BF16-boundary fixtures, preserving alias and guard checks.

These cases reduce redundant instrumented launches rather than suppressing a
sanitizer finding or changing correctness bounds. Long indexing and full-channel
coverage still require the full operator and affected-stack safety evidence.
All nine bounded runs completed with exit zero and actual zero-error summaries.
Both attention operators and NVFP4 passed memcheck, synccheck, and racecheck;
racecheck reported zero hazards and zero warnings. Original timeout/disconnect
receipts remain negative/incomplete evidence for their broader runs. These
bounded passes do not replace long indexing or complete affected-stack checks.
