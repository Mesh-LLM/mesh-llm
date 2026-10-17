# Collection review, independent approval pending

This is a collector's receipt review, not independent approval. The requested
reviewer has not approved this package. No review slot or service was created.

## Status distinctions

The live initial task stopped rc=1 after two measured calls because the identity
checker retained timing-rate fields. The resumed task stopped rc=1 after twelve
calls because exclusive creation of an existing binding log raised FileExistsError.
Both tracebacks, exits, cleanup receipts, and transient-unit journals remain raw.
Neither exit was rewritten as success. The successful offline v2 checks reuse
those raw calls. They do not make the live tasks successful.

The initial offline finalizer stopped before observations/seal output at its
warmup-string assertion. Its script and partial output directory survive.
No original traceback/exit file for that finalizer was found in this directory.
The corrected finalizer replaces the unobserved INFO-log warmup assertion with
listening-log evidence plus source evidence for internal hi4 warmup. This is a
weaker observed-runtime claim, not proof that the binary executed that source.

## Counts and scope

- Live seal: 1,241 original entries, all linked to the omissions/copies ledger.
- Calls: 12 total, four identity calls, two identity pairs, eight diagnostic
  samples, two AB/BA pairs per mode. Ten native observations admit, two controls
  reject the missing native field, and twelve accepted-output observations admit.
- Linux candidate and clean-HEAD suites each pass two report, seven clock, and
  ten accounting tests. Candidate xtask passes 137 and Python discovery passes 39.
- Build orchestration exits 101 at dependency Clippy. Initial/corrected strict
  Clippy and broad validation failures remain beside clean-HEAD baseline failures.
- The initial build seal caught a changing finish.log. The later final-receipts
  seal was created after completion. Both verification logs remain unchanged.
- Archive: 932 sealed entries, 933 files counting the seal itself, 3,391 primary
  input paths. All four before-manifest groups are included in the provenance
  ledger. The after-manifest is byte-identical and omitted with hash/bytes/reason.
- Archive checks retain 245 NInfer admissions and 52 old-report native-field
  rejections, with 297 independent checks. No inference was rerun for collection.

## Assumptions and exclusions

Native plain timing includes allocator, release, and context drain. MTP's new
field aliases its existing outer decode interval. NInfer subtracts prepare from
total, which is not the same cleanup or readiness boundary. Full-prompt warmup,
stream execution, bf16 KV, supplied source bindings, token-ID inputs, server
request association, and listening readiness retain their original limitations.
Archive request associations are supplied/corroborated rather than proved.

Every selected receipt is verbatim or losslessly gzipped. Representative raw
reports, commands, server logs, trial records, frozen expectations, and all 24
live CLI receipt triplets are included. Every other file in the enumerated live,
archive, build-top-level, archive-input, and source-binding scope has an absolute
original path, SHA-256, size, and exclusion reason in originals.json.gz.
Recorded-binding hashes are labeled rather than claimed as fresh rehashes of
model/binary/source-tree inputs. The parent separately verified all 1,241 live
hashes, two identity pairs, ten native values, 24 CLI receipt hashes, and health
200, as supplied in the collection brief. This package does not redo that work.

The full build source trees and target directories are outside the enumerated
copy scope. Their existing input manifests and runtime/model binding files are
the provenance anchors. Nothing here proves reproducible NInfer binary/source
correspondence or seven-pair qualification. No performance comparison is published.

## Local checks

`python3.14 -B verify.py` passes package membership, SHA/bytes, original-copy
bindings, both seals, source bindings, archive input bindings, final build seal,
Linux test counts, CLI/admission counts, and failed-live/successful-offline status.
`python3.14 -B test_verify.py` passes three copy-only tests: modified receipt,
unexpected file, and modified live status with a rehashed package manifest.
Python LSP was unavailable; installation had already been declined. No Cargo,
GPU command, service change, Git write, or original writing analyzer was run.
