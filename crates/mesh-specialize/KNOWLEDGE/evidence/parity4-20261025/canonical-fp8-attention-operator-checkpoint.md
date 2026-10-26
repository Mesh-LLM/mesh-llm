# Standalone canonical FP8 attention

The inactive per-query lift runs ordinary grouped FP8 decode separately for
each causal query while retaining the frozen session workspace stride. It
rebases only Q and partial output rows; cache planes retain their absolute
bases. Value and device-position ABIs preserve each query's ordinary split
partition, arithmetic, and neutral records. Model integration stays separate.

The retained actual report passed 31 shapes, two future-poison variants, and
both position ABIs. Every active/unused FP32 partial word and final BF16 output
matched separate ordinary GPU decode. The complete-dot FP64 encoded-cache oracle
retained maximum/mean absolute limits 0.02/0.002; observed maximum absolute error
was 0.0012736773879673258. These bounds cannot waive a differing ordinary bit.
Future-cache poisoning was moved independently after each causal endpoint.

Raw report SHA-256 is
`74542110d55cf46c0d210de0f8b729d8b32b06eb331ce2490ce75302a6c7a91c`,
with PTX SHA-256
`c7a6fdba33a1a1f8093b0d03e127defe79b48d69acf9e9081c693721af24c2ba`.
The new entries reported 128 registers and 40 local bytes, with 40,320 dynamic
shared bytes. Existing ordinary entries have distinct resources. Synthetic event
costs at multiple rows remain slower than the existing grouped verify control;
no speed or default promotion follows from exactness or reduced local storage.

Independent references reuse the existing host FP64 cache decoder through
narrow CUDA-module visibility changes only. No oracle arithmetic changes. Pure
geometry rejects bad extents and retains per-query split caps. The standalone
diagnostic and device entries are the only new routes in this increment.
The isolated host snapshot passed three geometry tests, Linux check, both
warning-denying Clippy gates, workspace formatting, and Rust PTX compilation.
The native isolated library suite passed 1,712 tests with zero failures; its
fatal-child fixture is exercised by parent failure tests. Native check, Clippy,
and the supported tools build all exited zero. The four existing grouped decode
and verify PTX entry bodies are unchanged after compiler-local symbols, comments,
and whitespace are normalized. Gate receipts preserve these exact observations.
No model selector, default, numerical bound, or existing test was changed.
