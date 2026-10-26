# Sparse target fork and prefix restore

All four BF16/FP8 eager/graph-auto partitions passed the actual sparse target
fork and prefix-cache experiment. Each partition performed real prompt forwards,
forked the target owner, compared every defined state byte, and continued both
owners through the same suffix with exact hidden/logits/selection and state.
The two owners had distinct stable virtual addresses and preserved physical
mapping coverage.

Each partition also restored the identity-bound target-state and hidden prefix,
evicted its cache entry before continuation, and completed two suffixes. All
reported three cache hits. BF16 initial physical mapping was 220,200,960 bytes;
FP8 was 253,755,392 bytes. The payload and copy extents are retained per partition
in `paged-fork-prefix-model-proof.json` with raw report and launch hashes.

The command exited zero, and parent checked every partition. This is bounded
runtime evidence rather than a source-only ownership argument. It does not
establish explicit graph owner retirement, complete affected-stack sanitizer
coverage, draft rebuild under prefix reuse, matched latency, or final NInfer
technique parity. Dense remains the default storage choice.
