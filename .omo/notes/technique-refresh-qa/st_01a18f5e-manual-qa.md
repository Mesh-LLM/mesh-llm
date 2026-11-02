# manualQa: technique-matrix refresh at 2b1543595a (st_01a18f5e)

No ulw attempt dir exists (`agentToolkit.status().currentAttemptDir` returned null), so artifacts are in the caller's notes directory.

## surfaceEvidence

| scenario | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | (1) checker binds and current state | CLI | `bash verify-techniques.sh /tmp/kdcopy` (copy of the KD dir) | PASS (observed exit 1, 6 global errors, 15/15 rows incomplete) | A1, A2 |
| S2 | (1) empty ROOT behaviour | CLI | `bash verify-techniques.sh /tmp/vt-root-empty` | PASS (exit 1, same errors) | A3, A4 |
| S3 | (1) checker self-tests | CLI | `bash test-techniques.sh` | PASS 53/53 | A5 |
| S4 | (3) midround EOS met | ssh + jq on Carrack evidence | `jq` over `canonical-short-eos-discovery-20261029/ok-{off,auto}/case-0000.json` and `qualification-core-head-fb5ae9ecbc/rows.jsonl` | PASS: `[3793,248046]`, discarded 4, rows passed | A6 |
| S5 | (2) barrier wording source-backed | ssh + sed on pinned NInfer, grep on local | line extraction `mxfp8_tiled_mma.cuh:114,212,296,438`, `attention_prompt_fp8_mma_v3.rs` barriers | PASS: two barriers in the loop on each side | A7 |
| S6 | (4) patch applies, no index touch | CLI | `git apply --check .omo/notes/technique-refresh.patch`; `git diff --cached --name-only` = 0 | PASS | A8 |
| S7 | (2) refreshed table | file | 15 rows, each with a class | PASS | A9 |

## adversarialCases

| scenario | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | (3) | stale-claim | Matrix said BF16 midround EOS unmet; artifacts must show otherwise before the claim changes | PASS (A6 shows hashes and passed rows) | A6 |
| X2 | (2) | inferred-not-measured | Rows must not be classed matched without a checker runtime report | PASS (0 MATCHED; 5 NEEDS-FINAL-RUN, 10 OPEN) | A9, A1 |
| X3 | (2) | empty-evidence | Down-family "queued" claim checked against the evidence dir | PASS (dir empty; matrix now says it never ran) | A9 |
| X4 | concurrency / GPU | not_applicable: analysis and doc only, no GPU or service touched | n/a | n/a | n/a |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | log | checker stdout on KD copy | .omo/notes/technique-refresh-qa/verify-kdcopy.stdout |
| A2 | json | checker report on KD copy | .omo/notes/technique-refresh-qa/verify-kdcopy-report.json |
| A3 | log | checker stdout on empty ROOT | .omo/notes/technique-refresh-qa/verify-empty.stdout |
| A4 | json | checker report on empty ROOT | .omo/notes/technique-refresh-qa/verify-empty-report.json |
| A5 | log | test-techniques output | .omo/notes/technique-refresh-qa/test-techniques.log |
| A6 | text | EOS discovery and qualification row extracts with hashes | .omo/notes/technique-refresh-qa/eos-midround-evidence.txt |
| A7 | text | barrier line extracts on both sides | .omo/notes/technique-refresh-qa/prompt-attention-barriers.txt |
| A8 | patch | refreshed matrix patch | .omo/notes/technique-refresh.patch |
| A9 | md | refreshed mechanism table | .omo/notes/technique-refresh-qa/refreshed-table.md |
