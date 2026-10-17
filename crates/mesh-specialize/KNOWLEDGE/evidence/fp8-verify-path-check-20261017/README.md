# Fixed-input FP8 diagnostic evidence, 2026-10-17

Read-only collection from carrack.patio51.com, remote root
`/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-repaired-20261017.PoGKql`.
Source base `4257cc4e5dab42ab0c825c5a4ab34c64982db19d`, with uncommitted harness.
`remote/` retains original bytes and filenames. No archived script was executed.
`remote-inventory.json` records SHA256, bytes, disposition and reason for every
file in its stated scope, including all omitted raw exports and empty receipts.

Five GPU correctness shapes PASS: rows/past 2/15, 5/28, 2/31, 5/63, 5/32767.
Both runs retain device-result JSON, checker, lifecycle, exits and cleanup.
Build receipts retain the actual nine host-fixture and 137 xtask-test logs.
Broader check and Clippy failures remain archived, alongside baseline comparisons.
The build-only result.json's GPU NOTRUN refers to that earlier build phase only.

Bundle xtask SHA256:
`a56051e545b50a588b07bc6737ec22aa127e2e9de667db9f58acfca5a809d701`.
Unchanged PTX SHA256:
`0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e`.
Large source archive, executable, PTX, tree inventories and verbose process
snapshots remain remote, hash/byte inventoried rather than copied.
The actual trace.sqlite, 1265664 bytes, and trace.nsys-rep, 300927 bytes, are retained.
Large exported CUPTI JSON and samples.json are omitted as derived duplicates;
original/corrected analyzers, classification scripts, schema and queries remain.

Timings are diagnostic only. Original unprofiled event medians remain unexplained:
direct 3451.504 us, predecoded 3125.552 us, decode 5715.600 us, combined 4720.720 us.
Profiled kernel-sum medians differ: 2200.784, 224.786, 417.539, 499.268 us.
Those are different measurements, not a speedup comparison. Exact GPU event
bounds are unavailable; host API grouping does not supply GPU event timestamps.
Nsight warns driver 13.4 is unsupported and uses 12.8 collection libraries.
Trace task exit 1 is the initial offline analyzer's missing-start-column error;
target, profiler and unchanged checker succeeded. Failure receipts are retained.
Corrected offline results did not rerun the target. Independent source, GPU
correctness, and trace reviews approved the bounded diagnostic; see [review.md](review.md).
Remote report.md/result.json remain operator analysis, not the independent review.
No sanitizer safety, model gain, fallback qualification or general equivalence claim.
Timed samples lack individual fresh-write coverage; readbacks perturb execution.

Run `python3 verify.py --sources` from any working directory using its full path.
MANIFEST.tsv binds every package file except itself, including this verifier.
Source-before/after inventories bind local Rust source and manifests, not Git state.
The verifier checks bytes, hashes, unexpected files, source preservation and the
2500000-byte logical payload limit. Checksums detect changes, not authenticity.
Remote originals were read only. Local archived files are made read-only after QA.
