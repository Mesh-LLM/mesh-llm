# manualQa: attention sliced qualification note

No ulw-loop plan exists (`agentToolkit.status()` returned `ULW_LOOP_PLAN_MISSING`); `.omo/notes/` is the caller's established evidence directory. The requested fallback patch was written because `apply_patch` was unavailable. It has not been applied to the product tree.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | Nine-row comparison and arithmetic | Local JSON data and patch text | Read `/tmp/attention-r9-d712-comparison.json` and `.omo/notes/attention-quality-evidence.apply_patch`; run `python3 -` to print the JSON fields, multiply the relative increases by 100, and multiply the tail fraction by scored tokens. | PASS: 49,148 tokens, NLL 1.6142436885320754 / 1.6144447655993608, +0.0124564%, maximum domain +0.0698396%, tail 1, repeat true, comparator PASS. | A1, A2 |
| S2 | Configuration, scope, and pending qualification | Patch text and qualification runner | Read `.omo/notes/attention-sliced-qualify.sh`, the retention finding, and the patch. | PASS: runner specifies off/on arms, FP8 KV, decode, context 512, stride 256, and rows 9/10/11; the note limits the result to row 9 and records pending work. | A1, A3, A4 |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S3 | Qualification scope | Overstating a partial result as full promotion | Distinguish the nine-row comparator pass from 406-row qualification, matrix pass, and promotion; identify pending checks. | PASS: all three claims are explicitly excluded and rows 10/11, sanitizer, route, and timing checks remain pending. | A1, A2 |
| S4 | Percent and tail arithmetic | Fraction mistaken for percent or token count | Multiply fractional increases by 100 and tail fraction by 49,148. | PASS: 0.0124564%, 0.0698396%, and one target agree with the JSON. | A1, A2 |
| S5 | Runtime qualification | GPU, remote execution, or service testing | Not applicable: the caller explicitly prohibited these operations and requested a documentation artifact only. | not_applicable: runtime execution was outside the requested scope. | A1 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | patch | Unapplied fallback patch containing the requested note. | `.omo/notes/attention-quality-evidence.apply_patch` |
| A2 | data | Actual local nine-row comparison JSON. | `/tmp/attention-r9-d712-comparison.json` |
| A3 | source | Qualification runner defining arms and scoring parameters. | `.omo/notes/attention-sliced-qualify.sh` |
| A4 | finding | Default-off candidate and attention row admission. | `crates/mesh-specialize/KNOWLEDGE/findings/attention-prefill-sliced-retention.md` |

No Markdown/patch language server was configured; the patch was read back. No tests, Cargo, GPU, SSH, or services were run. An initial environment inspection inadvertently invoked `git status --short` despite the caller's no-git instruction; it made no changes.
