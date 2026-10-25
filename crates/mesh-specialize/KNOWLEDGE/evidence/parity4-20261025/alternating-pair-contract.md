# Observed alternating pair positions

Raw request receipts now require `pair_position`, zero for the first engine in
the serial pair and one for the second. Pair indices are zero based. Even pairs
must run ours then NInfer, odd pairs NInfer then ours. Warmup and measured
receipts must both carry their process's actual position. Missing or reversed
positions fail admission before statistical reduction.

The collector previously accepted seven fixed-order pairs because it had no
execution-order field. The new deterministic regression exercises every side
and pair, reversed measured/warmup positions, and absent position metadata.
The bootstrap and metric traversal are unchanged.

Local and native execution passed all 22 parity-contract tests and warning-denying
xtask Clippy, including the new rejection cases and the certified statistical
fixtures. Existing native manifest/toolchain warnings remain separate from
changed Rust code. No real seven-pair benchmark is supplied by these tests.

Position is runner-produced evidence, not derived from unrelated process-local
clock origins. The eventual launcher must record it from the actual serial
invocation order and preserve launch logs. Merely filling the field cannot prove
physical order without that producer binding. The raw NInfer adapter and full
matrix remain unfinished; this change does not claim those receipts exist.
