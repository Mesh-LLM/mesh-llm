# Independent QK operator gate, 2026-11-02

Parent ran the independent dual-module oracle on Carrack GPU0 RTX 5090. All
168 cases passed, followed by all 16 default single-module sanity cases. This
is operator evidence only. The QK patch remains unapplied to product kernels;
sanitizer instrumentation and model performance are not qualified by this run.

## Exact invocation

```bash
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
R=$RT/tmp/ulw-resume-20261102.sg9xp3
QK_OPERATOR_ONLY=1 \
QK_ORACLE_XTASK=$RT/tmp/qk-oracle-host-gates-fa928176a6-v4/xtask \
RUNNER_E=$RT/inputs/qualification-admission-a4f1377cf7 \
bash "$R/inputs/attention-qk-device-gates.sh" "$RT" \
  "$RT/evidence/qk-operator-only-polaris-20261102-0547"
```

The unchanged inspected launcher was copied from local checkpoint `916abf98d`.
It acquires `/tmp/mesh-specialize-gpu0.lock`, binds original commands and hashes,
and validates both oracle reports before writing final status. Parent used a
held SSH PTY with a completion subscription, `mon_21SA66Y38XDE6MXZ` / `bash_22`.
No simultaneous GPU job ran.

## Bound inputs and results

| Input | SHA-256 |
| --- | --- |
| Validated v4 oracle xtask | b1e76b37ce8b117ad3b7649a1c6319c683623237a96c169bcefd0ab8c6b325df |
| Isolated candidate PTX | c99c8be8b9992d860099e2b1ee4e4a4c186f8fc51ae18c8e6d2e1dce3569ecf0 |
| Reviewed qualification runner | 85ac2643c592302efdf26e12b0f718eb27f38077df8c2112b7ee2dd778ebdba3 |

Frozen control PTX is `attention-bundle-d712954489/probes.ptx`; its complete
bundle checksum manifest passed before this run. Candidate source remains
`qk-source-d712-address`, separate from the frozen bundle/source. The v4 host
source manifest passed from its owning `qk-oracle-host-fa928176a6` tree. Parent
also read retained host check, Clippy, build and test logs: 1,904 library tests
passed with one existing ignored test, and one CLI test passed. The archived
console-print guard failure remains a pre-existing finding, not a clean gate.

The three entries each contain 56 cases and no failed cases:

```text
attention_prompt_fp8_mma_v2_k_rotated
attention_prompt_fp8_mma_v3_k_rotated
attention_prompt_fp8_mma_v3_k_rotated_vio
```

Each entry reports `all_passed=true` and `spill_free=true`. The unchanged
validator requires rows 9/64/127/128/129/513/2048, past lengths
0/2047/8191/30719, zero-query false/true, requested and selected split cases,
exact old/new work/output/raw planes, independent FP64 bounds for both arms,
fresh poison/write completeness, guards, immutable inputs, inactive work, and
both modules' producer/merge resource records. The single-module report has
`all_passed=true`, `spill_free=true`, and 16 cases.

Original `dual.exit-code`, `default.exit-code`, `runner.exit-code` and
`postcheck.exit-code` are all zero. Every entry in the final `SHA256SUMS`
verified. Native report hashes are:

| Artifact | SHA-256 |
| --- | --- |
| dual.json | f60d79c6208ff9d8b4b3cbda28d7343ffb67eec4fdf71602de4d6fcca4bac247 |
| default.json | 040bacb9c04a5a6bab9c782abdb72e64dfdd36b3e2950d2f0309bd815fba63f2 |
| SHA256SUMS | c8d52dcc542cd70cbeb874e7d3862d84ec61f651e93d1fea32b2b0f57fffbaa4 |

## Postchecks and scope

Service, container and comfy state before/after comparisons passed. Final
`lslocks` found no mesh-specialize holder; the compute-process query listed
none. Parent removed only this new root's `tmp`, `cuda-cache`, `cache`, and
optional `python-cache` after process exit. Each path was checked absent, and
both native reports plus the checksum manifest were rechecked present. All
original reports, commands, exits, hashes and failed historical roots remain.

No sanitizer verdict ran in operator-only mode. Identical symbols across two
modules still require authentic instrumentation proof for any later paired
sanitizer claim. No model quality, prefill/decode timing or promotion follows.

`kb: none`: retained independent operator evidence; product code is unchanged.
