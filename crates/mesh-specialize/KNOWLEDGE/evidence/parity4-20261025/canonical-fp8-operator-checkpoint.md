# Canonical FP8 token-row operator checkpoint

The inactive token-row projection passed all 535 hardware operator cases against
actual ordinary M1 launches. Every channel's raw FP32 and rounded BF16 output
matches exactly. Separate FP64 decoded-dot checks retain the established SIMT
bound; tolerance cannot waive a differing bit. Both poison/permutation variants,
channel tails, and unused-row guards passed. CUDA reported 40 registers and zero
local or static shared bytes.

The retained report SHA-256 is
`bc5ab8de529a711d0f1757d68c2a157c1ad13821243068abd52a702c572b62c2`.
Its immutable tool SHA-256 is
`99be0774802624a958d4ab1bc18c2b21b74f0840e31764e74bf363d8011c9731`,
and PTX SHA-256 is
`ded5d580f8c328d8f030c1b1f08557df051c09fda05aa287948b8f39a26bf92f`.
The actual command was `xtask specialize canonical-fp8-rows-check --ptx PATH
--device 0 --output NEW_FILE` with the bound immutable paths.

The standalone memcheck and synccheck logs report zero errors. Racecheck reports
zero hazards, errors, and warnings. Their log SHA-256 values are, respectively,
`de0996e16ca4d7b70a34f77ab44bd54481a2b0a04407f9d283e7937fc72d405d`,
`88072c1dc65aa8852c8031373e48f803865da8e747af4ca0a2d912a83206a691`, and
`7f7892a1c23c120b11c1fd13c15fbdf6eb15e8f8182984bda011b6983222558d`.
This evidence does not establish complete model-stack safety.

The ordered ordinary projection epilogue is available as an inline helper for
the lifted entry. The ordinary entry retains its original inline body, and its
existing mainloop is reused without arithmetic changes. The lift adds only
the CTA token coordinate and disjoint input/output row offsets. The independent
oracle decodes E4M3FN in FP64 and does not reproduce GPU accumulator chains.

Seven alternating timing groups retain the negative result: T5 costs
2.5373 to 2.8616 times the sliced-W16 control across the four measured shapes.
Sliced arithmetic differs, so this ratio is operator cost evidence, not a
numerically interchangeable replacement or model throughput. The implementation
stays inactive; model integration and full performance parity remain separate.

The isolated atomic snapshot passed seven host tests, Linux cross-check, xtask
Clippy, workspace formatting, and `just specialize-ptx`. Comparison with the
prior staged PTX found both `fp8_a16_decode` and `fp8_a16_decode_pair` bodies
unchanged after local-label normalization. The new lifted entry is present.
All 535 cases and both variants in each complete sanitizer JSON report were
also rechecked; `canonical-fp8-standalone-safety.json` binds that coverage.
The isolated native CPU library suite passed 1,685 tests with zero failures;
the sole ignored child fixture is exercised by its parent failure tests.
Native check and `just specialize-tools-build` passed. Warning-denying Clippy
retains the same four sampling-oracle dead-code errors reproduced on clean
HEAD and recorded in the preceding GDN checkpoint. No FP8 row-lift diagnostic
was reported. These inherited failures remain explicit, not suppressed.
