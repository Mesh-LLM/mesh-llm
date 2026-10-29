# Existing FC assembly observations

Read-only Carrack inspection, 2026-10-25. Existing cubin
`/tmp/followup-20261025.cubin`, SHA256
`2540d75403547a30fec7510c0f041775251bc60eeffb66cb88f97a5a8b7b4651`.
This cubin predates the current phase and is not a newly source-bound qualification
build. It supports diagnosis of those existing entries, not a current speed claim.

Commands:

```sh
cuobjdump --dump-resource-usage /tmp/followup-20261025.cubin
cuobjdump --dump-sass --function native_mtp_q8_sliced_k_fc_c8 /tmp/followup-20261025.cubin
cuobjdump --dump-sass --function native_mtp_q8_fc_r64t128 /tmp/followup-20261025.cubin
cuobjdump --dump-sass --function native_mtp_q8_fc_r64t128_k64 /tmp/followup-20261025.cubin
```

| Entry | Registers | Stack bytes | Shared bytes from cuobjdump |
| --- | --- | --- | --- |
| Window C8 | 48 | 32 | 18432 |
| R64T128 | 40 | 128 | 12288 |
| R64T128 K64 | 102 | 0 | 22528 |

Shared allocation reporting differs from the earlier JIT function attribute;
do not substitute the offline module report for the runtime resource receipt.
R64 has LDL/STL instructions and an addressable accumulator array. K64 avoids
that stack, but retains synchronous scalar byte/halfword staging and many
predicate/select/move instructions. Full-entry static counts include:

| Entry | LDG.E.U8 | STS.U8 | LDG.E.U16 | STS.U16 | ISETP.EQ.AND | MOV | HMMA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R64T128 | 1 | 1 | 2 | 1 | 0 | 19 | 2 |
| R64T128 K64 | 9 | 9 | 4 | 2 | 128 | 148 | 32 |

These counts are static instruction sites, not dynamic executions. The two
entries have different loop unrolling, so dividing their counts is not a
throughput model. Runtime-indexed accumulator updates are a code-generation
hypothesis for the K64 predicate/select ladders, not a confirmed regression cause.
Constant-unrolled fragments and aligned vector staging are distinct experiments
that can preserve arithmetic; neither is qualified without a new operator and
paired model run. NInfer's scaled-BF16 operands are a separate arithmetic choice.

An initial shell awk disassembly counter failed its quoting. A second host-tool
read truncated the disassembly. Full text was recovered in the resident JS kernel
through `Bun.$` SSH before computing these observations. No GPU work, build,
service/container change, or source modification occurred during this probe.
