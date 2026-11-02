# tail manual QA (st_01a18b62)

currentAttemptDir: undefined (no ulw-loop plan), so artifacts live in `.omo/notes/`.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | count tail rounds / reasoning stop | data (nsys sqlite + run JSON) | `python3 .omo/notes/tail-count.py /tmp/verify-reattribution` | PASS (negative evidence: tail part <= 0.0009 GDN, <= 0.003 attn ms/round) | A1, A2, A4 |
| S2 | inventory of tail dispatch | data + source (`verify_schedule.rs::simt_fp8`) | same script, grids per kernel | PASS | A1, A4 |
| S3 | launch-gap cost of split launches | data | inline sqlite gap query (saved output) | PASS (0.180 us mean) | A3 |
| S4 | implementation, operator check, gates, tail-run.sh | n/a | not run: the task's stop rule applies (tail rounds too rare) | not_applicable | A4 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | per-call parity claim | aggregation bias (mixed row counts in one mean) | splitting by grid/row count shows whether the dominant call is really at parity | FAIL of the premise: five-row pair 53.79 vs 52.79 us, p10/p90 bands disjoint | A1, A4 |
| X2 | bitwise equality | numeric | n/a: no kernel change was made | not_applicable | A4 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | log | tail count and decomposition | .omo/notes/tail-count.txt |
| A2 | script | reproducer | .omo/notes/tail-count.py |
| A3 | log | adjacent split-launch gaps | .omo/notes/tail-gaps.txt |
| A4 | report | findings and stop rationale | .omo/notes/tail.md |
