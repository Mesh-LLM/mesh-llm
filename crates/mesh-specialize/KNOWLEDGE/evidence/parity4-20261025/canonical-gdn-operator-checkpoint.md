# Canonical GDN convolution operator checkpoint

The standalone `canonical-gdn-conv-check` passed 90 independent oracle cases,
five actual ordinary GPU controls, and all five accepted-prefix controls.
The raw report SHA-256 is
`5e6b586e1b5eb4c60387b3f322c81b7e5d997af93c824375ef2c0d6ca2781ed3`.
The actual CUDA function reported 39 registers, zero local bytes, and zero
static shared bytes. These are device operator results, not model throughput.

The operator preserves four ordered FP32 FMAs per row, raw current projection,
BF16-persisted older projections, ordinary FP32 SiLU, and exact BF16 history
and record publication. The independent oracle uses logical timeline indexing.
Adversarial low-bit fixtures distinguish this contract from retaining raw FP32
older projections. Guards, immutable inputs, prehistory, output rounding, and
repeat comparisons passed without relaxing numerical bounds.

The six pure geometry/oracle tests also passed in the current complete native
library suite, with Linux checks and warning-denying Clippy clean. The sole new
assembly site reads CTA/thread coordinates; arithmetic reuses the existing
ordinary helpers. Its device memory safety depends on disjoint, aligned buffers
and one thread owning each channel, as documented beside the entry and launch.

After extracting the reference tests and actual GPU control into owned modules,
all six focused tests, Linux cross-check, integrated warning-denying Clippy,
isolated xtask Clippy, workspace formatting, and isolated Rust PTX compilation
passed. The staged-only Linux Clippy check exposed four dead-code errors in
the pre-existing sampling oracle, whose CUDA consumer is outside this increment.
That failure is retained; it is not suppressed or counted as a passing gate.
The same command reproduced all four errors on a clean HEAD export without
the GDN increment. Native isolated tests and check passed; the complete native
library suite passed 1,676 tests with zero failures. Its one ignored fatal-child
fixture is explicitly invoked by the parent completion-failure tests. The
repository-supported `just specialize-tools-build` also exited zero.

`just no-console-print` retained its pre-existing failure at the three archived
`println!` sites in `selected-recurrence-reference-20261017/originals/main.rs`.
No new GDN warning or console-policy violation was reported. The independent
staged snapshot excludes the unfinished CUDA sampling-oracle consumer, which
explains why its inherited Linux oracle registration remains dead code.
`canonical-gdn-isolated-gates.json` records exact commands, exits, and log hashes.

This increment registers only the standalone operator, oracle, and diagnostic
command. It does not activate canonical target arithmetic or change defaults.
Model integration, complete affected-stack safety, quality, and performance
remain separate. The earlier worker handoff records source-delivery status and
does not override this parent-verified checkpoint.
