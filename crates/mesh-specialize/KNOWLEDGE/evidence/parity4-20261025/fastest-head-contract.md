# Fastest-profile proposal head contract

The final task requires matched optimized proposal heads for the fastest
profile. The gate previously let that profile select depth zero with a full
target head, because it accepted every supported depth and then derived the
head label from that depth. Such a cell could satisfy the generic profile
rules while measuring a different requested configuration.

Fastest now requires depth one or four. Both remain valid when the existing
optimized-head domain, KV, sampling, and timing checks pass. The focused
regression rejects a depth-zero/full-head fastest profile while admitting both
supported speculative depths. Ordinary profiles keep their full target head.

All 44 parity-contract tests, xtask check, and warning-denying Clippy pass
locally and natively. This corrects manifest admission only; it supplies no
reference adapter, measured fastest selection, or performance result.
