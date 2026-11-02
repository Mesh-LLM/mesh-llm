# Attention small-row sliced-K qualification

Status: incomplete. Candidate `d712954489` keeps attention sliced-K default off;
`MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED=on` opts in attention Q/K/V at rows
9 through 11. The control uses `off` and the candidate uses `on`.

## Nine-row quality

Remote evidence: `/data/parity4-evidence-20261025/attention-quality-d712954489/r9-comparison.json`.
The comparison reports FP8 KV, decode score mode, nine-row forward chunks,
context 512, stride 256, and four streams with 49,148 scored tokens total.
The qualification runner enables fused quantization and FP8 prefill sliced-K
in both arms.

| Measure | Result |
| --- | --- |
| Control mean NLL | 1.6142436885320754 |
| Candidate mean NLL | 1.6144447655993608 |
| Relative NLL increase | 0.0124564% |
| Largest domain increase | English reference, 0.0698396% |
| Targets losing more than 2 nats | 1 of 49,148 |
| Independent full-logit repeatability | true |
| Comparator verdict | PASS |

The runner also requires overall relative NLL increase at most 0.1%; the
nine-row result meets that bound. The NInfer comparison leaves logical weight
and exact tokenizer-ID equivalence unverified.

## Pending checks

Quality at rows 10 and 11, instrumented sanitizers and route checks, and paired
timing remain pending. This nine-row result is not a 406-row qualification,
matrix pass, or approval to promote the default.
