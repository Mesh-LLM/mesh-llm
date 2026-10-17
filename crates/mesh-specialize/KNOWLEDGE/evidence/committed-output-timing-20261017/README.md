# Committed-output timing QA, 2026-10-17

This package preserves existing Carrack QA evidence. Collection ran no Cargo,
GPU workloads, services, or cleanup, and changed no remote file. The updated
[timing-boundary finding](../../findings/ninfer-timing-boundaries-20261017.md)
links to these completed bounded QA receipts and retains their limitations.

Source host: `carrack.patio51.com`. Source root:
`/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3`.
Final QA is `remote/qa-a/`; `remote/qa-a-postcheck.json` is the source root's
postcheck, not a file originally inside `qa-a`.

## Results and limits

- Final QA has 106 invocations: 52 successful paired comparisons plus one
  invalid-output=1 pair. There are 104 successful reports, not 106 successful
  generations. Both invalid probes returned rc=1 and matched the expected
  bounds error. `comparison.json` labels those expected failures PASS.
- The checker compares token IDs, cursors, and non-timing repetition structure,
  including speculation counters, after excluding timing fields and the
  additive timing object. Coverage includes graph auto/eager off, plain/MTP1/
  MTP4, short tails, 256 outputs, automatic-chunked pg19-8k, EOS fixtures,
  and an FP8 KV case. See `plan.tsv` and the retained checker, not just counts.
- `accepted-output-commit-wall-v1` adds a host committed-output interval only.
  It includes intercommit memory-checkpoint and timestamp overhead. Commitment
  may precede deferred fold/teacher maintenance and is not an all-GPU-complete
  boundary. Final maintenance does not advance the endpoint. TTFT and
  full-request timing remain unaligned with NInfer. This is no proof of speed,
  instrumentation overhead, or cross-engine timing alignment.
- Source provenance records no device-source or build-input differences.
  Control and instrumented PTX are identical, SHA-256
  `0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e`.
  Instrumented snapshot HEAD is `b7e2bf04d042a79d02533d2f5f6710372b5fbb1a`
  plus the recorded working diff and untracked timer helper. Control source
  revision is `ebedf30c9be4f45641a02c71aa7606d1d584eef9`.
- Linux clock tests passed 7, accounting tests 10, report test 1, and xtask
  model-bench tests 5. Host/PTX builds and check returned 0. The overall build
  gate is FAIL: warning-denied Clippy returned 101, with the same 13-error
  baseline failure. Both logs and exits are retained. `remote/result.json`
  predates GPU QA and correctly says GPU QA was then NOT RUN; do not replace
  that historical FAIL with the later GPU-only PASS.
- Final cleanup records restoration of initially active NInfer, initially
  inactive Comfy, owned-child reaping, and health HTTP 200. Task exit is 0.
  The later postcheck also records health 200 and hash-check rc=0. These are
  recorded receipts, not a fresh service probe during evidence collection.

## Retained failures

`remote/qa-a-attempt-1-checker-diagnostic/` retains the checker-aborted attempt
with 0 PASS, 2 FAIL, 104 NOTRUN. Its assertion expected a different error string.
Attempt 2, `remote/qa-a-attempt-2-rate-filter/`, has 2 PASS, 2 FAIL, 102 NOTRUN;
its non-timing structure comparison asserted. Both cleanup receipts report
restoration and health 200, and both task exits are 1. Their scripts, check
logs, comparisons, and original hash lists remain intact.

Final QA also retains the PermissionError from a regression replay against
read-only attempt 2 and the later successful scratch replay. Root postcheck
v1/v2 assertion failures and v3 KeyError, empty JSON outputs, and versioned
verifiers are retained beside the successful final verifier and postcheck.
The collector's first local attempt failed before extraction because the local
Python lacks `tarfile.extractall(filter=...)`; explicit bounded member
extraction then succeeded. No remote evidence changed for that correction.

## Inventory and verification

`REMOTE-MANIFEST.json` records remote absolute path, byte count, SHA-256,
local copy path or omission reason for every file in the collection scope.
It covers all root artifact files and the complete final QA, two earlier QA,
bundle, fixtures, and tooling trees, including all raw files and replay files.
Expanded source/build trees and root Python bytecode are outside the scope;
the source archives identify the input snapshots. Large archives, binaries,
PTX, setup transcripts, parent fixtures, and successful raw report JSON stay
on Carrack. All raw argv/env/log/rc files, invalid-probe JSON, QA fixtures,
checker receipts, provenance, Linux tests, and failures are copied unchanged.

Original remote `SHA256SUMS` files are copied verbatim. They refer to the full
remote trees and are not local-package checksum lists. `PACKAGE-SHA256SUMS`
instead covers every local file except itself. `PACKAGE-FILES.tsv` lists exact
local file sizes except the two self-referential package inventory files.
`verify.py` verifies copied bytes and the 2,000,000-byte ceiling without running
the archived scripts. Do not execute archived QA or build scripts; they contain
the original service/GPU/build commands. `collect.py` documents and implements
the bounded read-only SSH collection and refuses an existing collection.

The completed directory has write bits removed. SHA-256 detects later byte
changes; filesystem permissions are not a cryptographic immutability guarantee.
