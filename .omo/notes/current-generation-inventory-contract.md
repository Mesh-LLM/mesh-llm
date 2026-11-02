# Generation inventory contract and follow-up validation

Run after the bounded contract/fixture correction:

```text
$ python3.12 .omo/notes/current-generation-quality-rows-test.py
...
----------------------------------------------------------------------
Ran 3 tests in 2.012s

OK
```

Exit code 0. Language-server error diagnostics for both changed Python files were clean. Synthetic fixtures now use MTP `head=optimized`, plain `head=full`, BOS `raw-ids-no-transform`, frozen greedy sampling and fixed-output stop policies, and `depth+2` warmup IDs. Runaway and loop scenarios assert `generation degeneration` in the exported diagnostic, not merely rejection. These scenarios also violate identity/repeat checks; the exporter accumulates all those failures without short-circuiting. Divergence asserts exported first index 0; the direct boundary test asserts shorter-length index 255.

Apply `.omo/notes/current-generation-quality-rows.apply_patch` followed by `.omo/notes/current-generation-quality-rows-contract-fix.apply_patch` in a clean destination. The shared workspace already contains both changes.

## Exact inputs

Invocation: `python3.12 .omo/notes/current-generation-quality-rows.py ROOT AUTH NEWOUT`, all paths absolute, NEWOUT nonexistent. AUTH is an exporter input contract, not a claim that the existing runner emitted such a file. It has `manifest`, `inventory`, `external_review`, `source_listing`, `build_receipt`, `source_revision` references, each with absolute `path` and SHA256, plus absolute `source_root`.

The checksum inventory must cover these consumed files, using absolute paths or paths relative to ROOT:

- ROOT/commands.json and ROOT/parity-run/commands.json.
- ROOT/parity-run/manifest.json and the exact manifest path in every selected producer argv; these may be the same file.
- AUTH's manifest, external review, original source listing, original build receipt, and source revision files.
- Every frozen source file named by the source listing, resolved against source_root.
- Exact executable, PTX, and model file paths in the selected original producer argv.
- For each of four profiles (`bf16-off`, `bf16-mtp4`, `fp8-off`, `fp8-mtp4`), both input lengths 106/512, and all seven ours pairs: `attempts/NNNN/command.json`, `status.json`, `stdout`, and `stderr`, plus the job's actual receipt-directory `launch.json`, `raw.json`, `warmup.json`, and `measured.json`.

The inventory itself and AUTH are excluded from coverage to avoid circular hashes. Their hashes are still recorded in exported provenance. Raw timing is inline in raw.json and cross-checked against each request receipt; launch.json binds raw bytes. No separately named timing file is invented.

A caller may compute the checksum inventory after the run from retained files. It is a consistency index, not an original producer receipt, and hashing alone does not authenticate process capture. Original process commands, statuses, launches, raw reports, and request receipts must remain actual retained producer evidence; never reconstruct missing originals. External review must establish source/build linkage and authenticate the frozen manifest and retained receipt chain, binding the consistency index to those reviewed bytes. Absence of a historical whole-run inventory is not a missing prerequisite. The exporter only verifies byte consistency and joins, not that the review is truthful or that a particular source tree produced executable bytes.

This follow-up did not run retained matrix inference or a real export. No source receipt authenticity or C1/C2 completion verdict is established.
