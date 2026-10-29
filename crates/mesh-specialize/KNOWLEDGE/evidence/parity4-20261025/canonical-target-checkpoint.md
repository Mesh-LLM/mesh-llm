# Canonical target arithmetic experiment

Status: default off, bounded original-budget identity PASS; broad qualification
and performance remain open.
`MESH_SPECIALIZE_CANONICAL_TARGET=on` enables only explicit multirow verify
forwards. Short prompt forwards do not infer this role from their row count.
Ordinary M1 and all prefill arithmetic remain unchanged.

The experimental path combines ordinary-arithmetic token-row FP8 projections,
static FP8 residual-add, ordinary NVFP4 SwiGLU/down, raw-current and BF16-history
GDN convolution, and per-query ordinary grouped FP8 attention partitions. It
preserves the existing ordered GDN recurrence and actual recorded-prefix fold.
Unsupported ordinary symbols or policies fail admission instead of selecting
a numerically different fallback. Initial scope is the qualified default FP8
KV/A16 ordinary policy. BF16 split-v2 attention now has the corresponding
per-query ordinary partition implementation; arbitrary ablations are rejected.

The raw QKV slot remains live through convolution, including the intervening
Z/gating operations. A deterministic planner regression checks that overlap.
The implementation separates the new enqueues into their owning module and
extracts the existing gated-GDN output stage to remain within Clippy limits.
No suppression or output substitution is used.

Standalone device evidence precedes model execution:

- FP8 projection passed 535 cases, full raw/BF16 equality, and all three
  sanitizers. Its simple row lift is slower than sliced verify at T5.
- FP8 residual-add passed 297 cases with four permutation/poison/alias variants.
  Dynamic used 40 registers, static candidates 39, with zero local/shared bytes.
- NVFP4 passed 50 cases. SwiGLU used 45 registers and down-add 54, with zero
  local/shared bytes. At T5 down-add measured 62.695 us versus 27.941 us for
  current verify; exact arithmetic is not automatically a speed improvement.
- Canonical GDN convolution passed 90 oracle cases, five actual ordinary fused
  GPU controls, and every prefix 1 through 5. It used 39 registers and no
  local/shared memory. The tests distinguish raw older history from the
  required BF16-persisted older history.
- Canonical attention passed 31 shapes, both position ABIs, every partial FP32
  and final BF16 bit, future-cache poison, and unchanged numerical bounds.
  Memcheck and synccheck completed. Racecheck reached its 1,200-second timeout
  with a header-only log, so it remains incomplete, not zero hazards.

The combined native operator bundle passed all 36 nearest canonical tests,
warning-denying native Clippy, and release build. The separately built target
diagnostic host built successfully. The actual original-budget eager FP8
8192/256/MTP4 retained/fused case now passes both Run and Skip with all 256 IDs
equal to ordinary, 93 rounds, and target frontier 8447. Comparison against both
retained prior failure reports confirms identical prompt IDs and identical
ordinary outputs. Only speculative arithmetic changed; the old difference at
output 100 is gone without redefining the ordinary target.

Four additional original-budget cases passed, fresh and retained/fused in both
eager and graph modes. Each produced all 256 identical ordinary/speculative IDs
and 93 rounds. All four ordinary vectors also match the pre-change ordinary
vector, so graph handling and allocation placement did not redefine the target.

BF16 standalone canonical attention passed all 43 actual shapes with both position
ABIs, exact active/neutral partials, final BF16 values, future poison, and the
independent oracle. All sixteen combined BF16 cases passed at 2047 and 8192
tokens, depths one/four, fresh/retained-fused placement, and eager/graph execution.
The 8192-token cases retained all 256 ordinary/speculative IDs. Actual canonical
projection/MLP/convolution and BF16 attention enqueue counters were positive.
The FP8 half also completed successfully. All 32 cases passed exact ordinary
and speculative output identity under both Run and Skip, with positive canonical
projection and corresponding attention enqueue counters. The compact bound
receipt is `canonical-target-both-kv-summary.json`. This is not the full literal
boundary matrix or a promotion/performance verdict.

The complete BF16 eager literal partition also passed all 56 scenarios: lengths
1/2047/2048/2049/4096/8192/32767, depths one/four, and fresh/retained/fused/
retained-fused paths. Parent checked all individual case receipts for passing
Run/Skip state comparisons and exact ordinary/speculative IDs. The saved summary
is `canonical-bf16-eager-boundary-summary.json`. The BF16 graph partition also
passed all 56 cases. Parent read every report, checked full output budgets with
no stop/discard, and compared Run/Skip state, hidden, and continuation digests.
Its checksum-bound summary is `canonical-bf16-graph-boundary-summary.json`.
All four BF16/FP8 by eager/graph partitions are complete, 224 of 224 cases.
FP8 eager and graph each passed all 56 cases, with every raw report checked for exact
ordinary/speculative IDs, full output budgets, no stop/discard, and matching
Run/Skip state/hidden/continuation digests. Its summary is
`canonical-fp8-eager-boundary-summary.json`; the graph summary is
`canonical-fp8-graph-boundary-summary.json`. The complete process exited zero.
All seven literal lengths, four placements, and depths one/four passed under
both head policies. This does not close separate rejection/EOS/failure, safety,
quality, or performance requirements.

These receipts establish the literal fixed-output boundary matrix, not every
canonical operation's bitwise state induction. Separate rejection/EOS/failure,
complete safety, quality, and paired request performance
remain required before promotion. There is no default change or parity claim.

The two AB/BA full-request diagnostics at 8192 inputs and 256 outputs are
negative. Default-off wall times were 2.2168/2.2229 seconds, versus
4.0444/4.0446 seconds with canonical target arithmetic. Decode was
1.5081/1.5084 versus 3.3340/3.3341 seconds; target prefill stayed about
0.607 seconds. Round counts differ, 89 versus 93, so the request ratio is not
a kernel-only attribution. The exact target repair stays default off and needs
a faster implementation before it can satisfy the requested performance goal.
