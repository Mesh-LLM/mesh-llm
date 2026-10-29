# Pinned NInfer ordinary versus MTP self-consistency

Pinned NInfer `2c94555b8a74c3feff25df8a50b767c22961e559` was run as two independent
local-only server processes on Carrack GPU0. The existing server and existing
Rust HTTP benchmark driver were used; no C++ adapter was authored, built or
approved, and the separate service build was not modified.

Both runs used the same frozen 8192-token chat input text/template, FP8 KV,
temperature zero, seed zero, no penalties, thinking off, prefix reuse disabled,
max context 40960, chunk 2048 and concurrency one. Each process received its own
explicit short warmup (2 ordinary outputs, 6 MTP outputs), then a 256-output
request. MTP used depth four and the optimized proposal head.

Actual `request_done` logs report prompt count 8192, completion count 256, zero
prefix reuse and output-limit termination for both measured requests. Their raw
generated-ID vectors first differ at output index 44. Ordinary emits token 11;
MTP emits token 725. The preceding three IDs match. These are server-emitted IDs,
not text retokenization. Parent read both complete vectors and request receipts.

Reference server SHA256:
`6b1693290084bc82c261655f4c4d835607e30470e6c15a4fb2d152abaa06aea2`.
Rust HTTP driver SHA256:
`63a5113df556689ee998f6a49dbafe470c0b9e2e865e2439f314549e9debc397`.

This is a reference self-consistency observation, not final raw-ID input proof or
a matched performance result. The HTTP schema still does not expose the actual
prompt-ID vector, and its timing includes service preparation. No claimed final
raw call-return comparison is derived from these timings.

The first attempt reached readiness but the existing driver rejected an empty
API-key environment variable. The server was stopped by its exact PID and the
GPU lock was verified free. A fresh output directory and nonempty local dummy
client token fixed that driver precondition. The second attempt completed both
requests and cleaned up both exact server PIDs; no other service/container was
stopped or started. Readiness subscribed to the actual server output pipe, not a
sleep or health-poll loop.

The current user completion contract still requires ordinary/MTP token identity.
This observation does not weaken it or convert our own divergent cases to PASS.
A material contract decision was asked explicitly; until answered, exact identity
remains binding. The evidence shows why numerical arithmetic and speculative
semantic correctness must be distinguished rather than assuming the reference is
bit-identical across shapes.
