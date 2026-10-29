# FP32 GDN verify window checkpoint

Status: default-off CHANGED candidate, operator and bounded model application
passed; no demonstrated performance gain or promotion.

Pinned NInfer's T2/T3 fused GDN projection/convolution keeps projected values in
FP32 inside the token window, uses four ordered FMAs and FP32 SiLU, and rounds
only output and history/record publication to BF16. The separate Rust candidate
implements this window epilogue over the actual FP32 A16 projection plane. It
does not fuse projection itself. T4/T5 and the rounded default keep their prior
route; recovery capture retains its separate rounded contract.

Parent inspected the device entry, independent logical-history oracle, guarded
operator, selector, dispatch and planner. Source review caught an unconditional
raw-plane lifetime extension that would change the default arena. The corrected
plan preserves the complete rounded specs and extends raw lifetime only for the
candidate's arena. Arena capacity can exceed three because it also serves later
T2/T3 calls. The deterministic planner test covers capacities 1/2/3/4/5/2048 and
both input-sharing modes. Parent fixed compiler/lint failures without suppression.
Eight selector/oracle tests, cross-Linux and xtask Clippy, supported Rust PTX build,
native planner/selector/report regressions and the native tools build passed.

Actual operator result: ten T2/T3 fixtures passed guards, immutable inputs,
prehistory, BF16 records/history, bit-exact f32-FMA diagnostics and the unchanged
independent convolution/SiLU bounds. Driver resources: 40 registers, zero local
bytes, zero static shared bytes. This is not a memory/synchronization sanitizer.

The bounded real model test ran two alternating rounded/candidate MTP1 pairs at
8192 inputs, 16 outputs, capacity 40960, FP8 and raw-v2 timing. All IDs matched,
each arm used eight rounds, and the candidate reported 48 actual T2 host enqueues
(including graph capture) versus zero for rounded. Candidate/control round cost
ratios were 1.001768 and 1.001402; request-wall ratios 1.000632 and 1.000231.
There is no demonstrated gain. Retain rounded as default. These short model runs
do not establish long generation quality, ordinary/speculative identity at every
required boundary, NLL, T3 live application, eager/graph equivalence or sanitizers.

Source-bound operator/model bundle SHA256:

- Host: `32c2ae7bd16e6b2063c3615edb4c32a61a776164d1cb9444fb496a68bc4abd68`.
- PTX: `19bba9506bc80ca4a4c846427b80f87637e73eaebd839cb5b04d8f6cade7e011`.

Raw reports, source-before/source-after checks and process logs are retained in
the owned `gdn-window-bundle`, `gdn-window-operators` and `gdn-window-model` roots.
This candidate does not repair or qualify the outstanding 8K/256-output MTP4
continuation failure by itself.
