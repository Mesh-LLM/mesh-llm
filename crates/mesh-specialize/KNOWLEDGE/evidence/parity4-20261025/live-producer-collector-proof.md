# Actual producer and collector proof

All eight actual producer cells completed: BF16/FP8, ordinary/MTP4, and
106/8,192 prompt IDs, with capacity40,960, chunk2,048, and 16 retained outputs.
Each cell ran in its own real native process, emitted raw/launch/warmup/measured
receipts, and passed source-bound import. Parent downloaded every JSON receipt
and checked raw report hashes, same-process warmup linkage, exact prompt vectors,
ordered warmup/measurement clocks, complete outputs, and wall-time subtraction.

The collector joined all eight measured requests to their actual ordinary-target
receipts. Its samples contain those retained target IDs rather than fabricated
semantic values. The final validator returned INCOMPLETE with no failures and
no qualified comparison metrics. Missing NInfer pairs and actual peak memory
remain explicit. The overall proof command exited zero because this evidence-only
experiment required the gate to remain incomplete.

`live-producer-collector-proof.json` binds all raw, measured, warmup, sample, gate,
executable, PTX, manifest, and script hashes. The immutable producer tool remains
separate from newer completion-clock diagnostics. This is actual native runtime
evidence for our receipt path, not synthetic fixture coverage, but it does not
qualify NInfer raw input IDs, the final 35-cell seven-pair benchmark, arithmetic
quality, actual peak memory, or performance parity.
