# Same-verify recovery diagnostic evidence

Review APPROVED, diagnostic-only. One completed diagnostic, not item24/25 closure.
Run `python3.12 -B verify.py` and `python3.12 -B test_verify.py` here.
Both need only the Python standard library. Neither runs Cargo, GPU work, services,
archived writers, or remote commands. Tests mutate unique temporary copies only.

The new gate recorded PASS, 192/192 required comparisons, 1806 total comparison
hash records, and 48 captures with 480 field descriptors. `derived/gate.json`
is the exact raw JSON section extracted from the original report, not the
original full-array evidence. Its original SHA256 is
`72a3e3156b8ade6538ec8a57782e991e88da43860b6c5fd148ac29f1d20e811b`.
The full 110521558-byte report is omitted. Passing all-layer arrays were never
retained. No archive subset supports independent all-layer arithmetic replay.

Legacy serial-M1 remains FAIL, 127/128 mismatched fold regions. Workload exit1,
strict checker exit1, observation checker exit0, and orchestration exit0 are
distinct. Historical all-target and strict/library Clippy exit101 failures,
no-console-print exit1, successful Linux tests, checker negative-fixture source,
and original checker results remain unchanged in `build/` and `run/`.

`inventory.json` lists every immediate original regular file from the named run
and build roots, retained copies, exclusions, exact original byte counts/hashes,
and the nonrecursive inventory boundary. Large archives, duplicate 25634-entry
preservation receipts, source trees, generated targets, and binaries are omitted.
Original manifests bind excluded source trees. Before/after bindings compare
originals without rewriting them. `sources/` copies match frozen source hashes;
Rust bytes are stored losslessly as `.rs.gz` to avoid console-guard discovery.
Gzip original sizes/hashes and encoding are explicit in the inventory.

`manifest.json` binds exact package membership, sizes, and SHA256s. The verifier
rejects symlinks, unsafe paths, malformed/duplicate/nonfinite JSON, altered
records, relabeled legacy failures, and omitted or extra files. This is retained
integrity verification, not authenticity against a malicious manifest rewrite.
Read-only modes discourage accidental changes; they are not a security boundary.
No performance, safety, model-quality, native admission, or complete item24 claim.
Originals remain remote and untouched. Collection scripts are provenance only.
Review receipt: `review-receipt.json` cites source review and parent raw/hash checks.
Historical finding/source bindings stay unchanged; the receipt separately binds
the current owning finding. First-failure retention and cleanup faults were untested.
