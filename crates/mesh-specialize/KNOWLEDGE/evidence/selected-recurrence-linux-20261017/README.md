# Linux CPU selected recurrence evidence

Independent Linux qualification review: completed by general reviewer `bg_d0857d12`.
Scope: one Linux x86_64 host, one immutable layer00 two-row fixture only.
Source commit: 44812b6570920be5d019f7457e421686bc470c81.
The original dependency-only attempt passed 21 host tests, then driver build exited 101.
Its negative checks and qualification were NOTRUN. The successful CPU retry passed
21 tests and all 20 comparisons, 6,481,920 words and 25,657,344 compared bytes.
Build, negatives, qualification, and process exited 0. Both attempts and verbatim
failures remain under `failed/` and `success/`; `mac/` retains the qualifier's small records.
The retry kept the exact lockfile. Only its Cargo path dependency changed.
All 55 packages and 52 exact registry versions/checksums are retained in the
lock, repair receipt, and archive inventory. No cache or service was changed.
`sandbox.txt` records the live 40 GiB private-device CPU sandbox; `unit-after.txt`
contains manager defaults after garbage collection, not execution properties.
Run `python3.13 -B verify.py` here. Requires Python >=3.11, stdlib only.
`inventory.json` lists actual original paths, bytes, SHA256, inclusion and reasons.
Large reports, source/cache archives, executables, 26 observed arrays, and ten
expected arrays remain external. Full source/failed-root hash manifests are
excluded but hash-bound; lossless gzip retains their complete integrity results.
Source archive/full manifests bind untouched trees without duplicate traversal;
`preservation-summary.json` records complete-manifest counts and selected-source bindings.
Collection before/after inventories compare original bytes.
`seal.json` binds local membership, hashes, and sizes; it is not a signature.
Four archived `main.rs` runners use deterministic lossless `main.rs.gz` storage,
so standalone evidence is not scanned as product Rust. Original inventory paths,
byte counts, and hashes remain; only retained paths/encodings and matching metadata changed.
Original manifests, defects, and self-exclusions remain uncorrected; the negative
mismatch retains its `negative-identical` label and FAIL. Collection used Python
3.13 after system Python lacked `hashlib.file_digest`; no run was repeated.

Excluded arithmetic cannot be recomputed here. The parent retrieved and approved
the general review of the original Linux qualification, scoped to the host/fixture above.
The raw-result collection worker's final output was inaccessible, not a review receipt.
`test_verify.py` tests only this checker. This repair reran no arithmetic and grants
no performance qualification or native admission. Original serial-M1 FAIL and
all_passed=false remain. General arithmetic, all layers, native recovery/admission,
model quality, performance, Miri, sanitizers, and safety remain UNQUALIFIED.
No GPU, Cargo, archived writer, or extra qualification ran during collection;
no existing evidence or product file changed.
