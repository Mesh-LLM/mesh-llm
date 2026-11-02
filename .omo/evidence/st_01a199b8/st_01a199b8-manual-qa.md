# manualQa

Scope: documentation patch only. No product file was edited. No ULW plan exists (`agentToolkit.status` returned `ULW_LOOP_PLAN_MISSING`); the caller did not supply an evidence directory, so artifacts are in this task-specific fallback directory. Runtime revision d712954489 and attention default-off GPU status are caller-provided; Git and GPU use were prohibited.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| DOC-01 | Patch applies to the assigned file without editing it | CLI, patch dry run | `patch --dry-run -p0 < .omo/evidence/st_01a199b8/technique-matrix.unified.diff` | PASS, exit 0; the equivalent apply_patch-format artifact was generated from the same hunks | A1, A2, A3 |
| DOC-02 | Six current rows reflect source and evidence; incomplete gates remain open | Rendered Markdown and source inspection | `patch -o .omo/evidence/st_01a199b8/technique-matrix.rendered.md crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/technique-matrix.md < .omo/evidence/st_01a199b8/technique-matrix.unified.diff`, followed by Python reads listed in A5 | PASS for documented source symbols and committed local evidence; not a GPU or revision-identity validation | A4, A5, A6 |
| DOC-03 | Current changes do not alter the required checker inventory | Rendered Markdown and checker-contract inspection | Python reads of rendered/original matrix and `technique-evidence-contract.md`; output in A6 | PASS: all 17 displayed labels preserved; checker contract specifies 15 literal mechanisms; no checker changed | A4, A6 |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| ADV-01 | Historical failures and pending safety | Misleading success | Retain original sliced NLL/synccheck failure, uninstrumented GDN CLI failures, graph memcheck mismatch, and pending checks | PASS by rendered-document inspection | A4, A5 |
| ADV-02 | Historical performance | Stale measurement as current | Attribute historical handoff and NVFP4 figures to their measured revisions; require final-stack remeasurement | PASS by rendered-document inspection | A4, A5 |
| ADV-03 | Final qualification and inventory | Overclaim | Do not claim final pass or expand 15 required checker mechanisms | PASS by rendered-document inspection | A4, A6 |
| ADV-04 | GPU qualification | Live GPU execution | GPU qualification cannot be run within the assigned scope; no GPU verdict is recorded | not_applicable: this is a documentation patch, and the caller explicitly prohibited GPU execution | A4 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | patch | Complete apply_patch-format artifact, targeting only assigned matrix | `.omo/evidence/st_01a199b8/technique-matrix.apply_patch` |
| A2 | diff | Equivalent unified diff for ordinary patch utilities | `.omo/evidence/st_01a199b8/technique-matrix.unified.diff` |
| A3 | CLI transcript | Final non-mutating patch dry run | `.omo/evidence/st_01a199b8/patch-dry-run.log` |
| A4 | rendered document | Patched matrix for inspection, outside the product tree | `.omo/evidence/st_01a199b8/technique-matrix.rendered.md` |
| A5 | read evidence | Exact local source symbols and nonempty referenced evidence files | `.omo/evidence/st_01a199b8/source-read-evidence.log` |
| A6 | review evidence | Final row-label, checker-contract, and bounded-claim review | `.omo/evidence/st_01a199b8/final-review.log` |
