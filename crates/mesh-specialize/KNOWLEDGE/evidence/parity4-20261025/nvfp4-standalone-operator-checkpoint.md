# Standalone ordinary-arithmetic NVFP4 operators

The token-row SwiGLU and residual-down entries passed 50 hardware cases against
actual ordinary GPU controls and independent decoded FP64 references. Every
output channel is compared bit-for-bit; the independent numerical bounds cannot
waive those comparisons. Poison, permutation, inactive rows, and exact down-output
alias checks remain mandatory. The ordinary selected entries do not export raw
FP32 planes, so no raw-plane equality is claimed.

The shared-weight variants retain independent named token accumulator chains
while decoding each phase's weights once. Each family passed 75 actual operator
cases and seven alternating event groups against the actual token-row control.
Separate rejected-count checks passed all ten capacity symbols and 20 invalid
launches. All five shared-down and shared-SwiGLU capacities passed their three
bounded 45-case sanitizers. The individual bounded model observations are saved
separately and do not make these standalone entries production defaults.

The durable receipts are `post-reboot-kernel-observations.json`,
`shared-token-rejected-launches.json`, and the two bounded model qualification
JSON files. They retain immutable executable/PTX hashes, actual resources,
independent arithmetic limits, positive and negative timings, and scope limits.
T1 shared SwiGLU is slower than its control. Neither resource counts nor a
comparison with multiple serial ordinary launches establishes model superiority.

This increment registers only explicit operator commands, device entries,
independent references, geometry contracts, and diagnostic case selection.
Model selectors and execution integration remain separate. Full operator scope
is the default; the explicit safety scope retains all capacities and valid
prefixes with bounded shapes and no timing loops. The isolated host snapshot
passed seven operator tests and the diagnostic-scope test, Linux check, both
warning-denying Clippy gates, workspace formatting, and Rust PTX compilation.
The existing ordinary SwiGLU loads-first and static down entry bodies are
unchanged after normalizing only compiler-local labels, comments, and whitespace.
The isolated full native regression passed 1,698 tests with zero failures.
Its sole ignored fatal-child fixture is invoked by the parent completion-failure
tests. Native check, warning-denying Clippy, and `just specialize-tools-build`
all exited zero. `nvfp4-standalone-isolated-gates.json` binds commands and logs.
No new warning, suppression, weakened test, or model default change was added.
