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

## Ten-row quality

Remote evidence: `/data/parity4-evidence-20261025/attention-quality-d712954489/r10-comparison.json`.
The same FP8 KV, decode, context 512, stride 256, four-stream protocol scored
49,148 tokens with ten-row forward chunks.

| Measure | Result |
| --- | --- |
| Control mean NLL | 1.6139210555106411 |
| Candidate mean NLL | 1.6137306638637063 |
| Relative NLL change | -0.0117968% |
| Largest domain increase | English reference, 0.0209176% |
| Targets losing more than 2 nats | 2 of 49,148 |
| Independent full-logit repeatability | true |
| Comparator verdict | PASS |

The ten-row result also meets the runner's overall 0.1% NLL increase bound.
The NInfer comparison retains the same unverified weight and tokenizer-ID
equivalence limitations.

## Eleven-row quality

Remote evidence: `/data/parity4-evidence-20261025/attention-quality-d712954489/r11-comparison.json`.
The same FP8 KV, decode, context 512, stride 256, four-stream protocol scored
49,148 tokens with eleven-row forward chunks.

| Measure | Result |
| --- | --- |
| Control mean NLL | 1.6143839400830649 |
| Candidate mean NLL | 1.6139993737089566 |
| Relative NLL change | -0.0238212% |
| Largest domain increase | Chinese reference, 0.0331330% |
| Targets losing more than 2 nats | 3 of 49,148 |
| Independent full-logit repeatability | true |
| Comparator verdict | PASS |

The eleven-row result also meets the runner's overall 0.1% NLL increase bound.
The NInfer comparison retains the same unverified weight and tokenizer-ID
equivalence limitations. Quality comparison is complete for rows 9, 10, and 11
under this protocol only.

## Pending checks

The resumed nine-row, fused-quant-off branch has clean memcheck, synccheck,
and racecheck verdicts for both attention selector arms. All six actual verdict
exit files are zero. Each corresponding separate memcheck inventory records
288 target launches in each arm, with 4,580 global launch records. This is the
expected route equality when fused quantization is disabled. The inventory
establishes its own target instrumentation, not per-tool instrumentation of
the separate verdict processes. Evidence root is
`RT/evidence/attention-safety-schema-resume-20261102`, with RT
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`.

Remaining row counts, fused-quant-on sanitizer and route checks, and paired
timing remain pending. This bounded branch is not the complete safety matrix.
The ten-row fused-quant-off branch has since passed the same three tools for
both selector arms, with all six verdict exits zero and each separate inventory
again showing 288 target launches per arm and 4,580 global records. The parent
verified all route receipts and stopped the long batch only after that complete
boundary to release the GPU lock for identity diagnostics. This intentional
stop is not a sanitizer failure. Rows 9 and 10 are retained; row 11, fused-on
branches, and boundary smoke cases remain open.
The candidate stays default off. These results are not a 406-row qualification,
matrix pass, or approval to promote the default.
