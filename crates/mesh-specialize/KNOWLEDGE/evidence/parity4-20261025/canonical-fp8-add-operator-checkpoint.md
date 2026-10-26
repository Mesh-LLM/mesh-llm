# Canonical FP8 residual-add operator checkpoint

The inactive token-row residual-add entry passed all 297 retained GPU cases.
Each case checked four poison, permutation, and exact in-place alias variants.
Every output channel matched the actual ordinary GPU control bit-for-bit, with
independent FP64 decoded-dot bounds unchanged. Parent rechecked every reported
row, guard, inactive suffix, immutable operand, and alias comparison.

The raw report SHA-256 is
`aed58eeb54f6df2852e51da47898f53949e92c840f8f7b7cd0856c990a6c6733`,
with PTX SHA-256
`df38f79ff33f3109c3ae296bef41256b3a7463113de3db04dc4393034353b639`.
Dynamic policy reported 40 registers; static K6144 and K17408 candidates each
reported 39. All had zero local and static shared bytes.

The dynamic entry retains the ordinary four-chain reduction and fused residual
FMA. Static entries reuse the exact ordinary K-specialized function. Inputs and
outputs are rebased by token CTA; exact output/residual alias is supported,
while partial overlap is excluded by the documented ABI. The independent host
oracle reuses only the separately decoded FP64 projection fixture, not device
arithmetic or its reduction order.

This increment registers a standalone operator diagnostic only. Its geometry
rejects unsupported static shapes instead of falling back. It does not activate
canonical model arithmetic or change defaults. Isolated compiler, regression,
and PTX gates passed: four focused host tests, Linux cross-check, xtask Clippy,
workspace formatting, and `just specialize-ptx`. The complete native isolated
library suite passed 1,690 tests with zero failures. Native check and the
supported tools build passed. Native Clippy retains the four sampling-oracle
dead-code errors reproduced on clean HEAD; none were suppressed.

All four ordinary residual-add PTX entry bodies match the preceding snapshot
after compiler-local labels, comments, and whitespace are normalized. Complete
memcheck, synccheck, and racecheck reports each passed all 297 cases and four
variants, with zero reported errors or hazards. The safety and identity JSON
receipts bind these observations. Synthetic event timings are not model
throughput or a promotion gate; model integration remains separate.
