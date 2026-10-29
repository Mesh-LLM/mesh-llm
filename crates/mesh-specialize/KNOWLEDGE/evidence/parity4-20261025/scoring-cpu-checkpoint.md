# Scoring host work without arithmetic changes

The real exact FP8 short-window control completed 49,148 targets in
2,790.763 seconds with mean NLL 1.6208548532544313. This is the actual original
integer-expanded, FP64-attention control, not the default candidate compared with
itself. Its output remains immutable.

Source inspection found two unnecessary host costs in every vocabulary row:
full sorting of 248,320 IDs when only 64 are retained, and a SHA256 update for
each individual BF16 word. The reducer now partitions to the exact best 64 with
the same total ordering, then sorts those 64. Log-sum-exp still uses the same
FP64 exponentials and original vocabulary-order sum. Full-logit hashing batches
the identical little-endian bytes in an 8 KiB buffer.

Seven owning reference tests passed, including a full-vocabulary complete-sort
comparison with exact IDs and identical log-probability/log-sum-exp bits. A
Linux-path regression compares the old per-word hash with the batched hash across
multiple chunks and a short tail; native execution passed. Host and cross-Linux
warning-denying Clippy passed. This optimization
does not change GPU arithmetic, thresholds, sampling, corpus, or window protocol.

Native execution passed the batched hash regression and all seven independent
reducer tests. No measured scorer speedup is claimed yet. The earlier immutable
candidate completed all 49,148 targets in 1,331.423 seconds with mean NLL
1.6143970032633626, but the outer qualification run terminated before recording
that arm or launching repeat/comparison. Both completed original arms are retained
unchanged. Their dispatch/corpus gates were replayed successfully.

The missing-arm-only launcher completed successfully using the new host scorer
and original candidate PTX. All compact records and full-vocabulary logit hashes
match the original candidate. All nine comparison gates passed, including the
stricter control-relative NLL limit, same-KV NInfer NLL, tail loss, and full-logit
determinism. Candidate NLL is 0.3984% below control and 0.3987% below pinned NInfer.
The fraction losing more than two nats is 0.0002645072, below 0.001.

The accelerated repeat took 821.864 seconds versus 1,331.423 seconds for the
original candidate, with identical score records and logit hashes. This is an
unpaired host-scoring wall comparison, not model inference throughput evidence.
Only FP8 decode with context 512/stride 256 is qualified by this receipt; the
other KV/window/mode quality rows remain open.
