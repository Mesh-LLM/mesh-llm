# QKV lifetime QA

## Frozen source and build

The isolated source was HEAD `20315d79ba8bc74f1f7d35049638247335ff9e03` plus
15 parent-owned selector, function-resolution, and QKV-lifetime files. Teacher,
norm-row, and new private device sources were excluded. Native check, release
xtask build, and Rust NVPTX build exited 0. The build ran from
`2026-10-13T16:32:22-04:00` through `16:34:07-04:00` and exited 0.
Native tests passed, 1045 library and 42 validation tests. Native Clippy exited
101 with 11 retained baseline findings, not a clean native lint result.

Recorded xtask SHA-256:
`93e49c1e1ca2ed14efad016f30688edbbdf0667d6f9977ae0c9d16fee01eac05`.
Recorded PTX SHA-256:
`3417115d569ca6d2636e1061a95689d14b85c28de52fb6b22291920ab4c6fbfd`.
The PTX equals the earlier artifact because this change fixes host liveness for
an existing entry. It is not a build receipt for the new private candidates.
Recorded model SHA-256:
`74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`.

## Actual GPU evidence

Carrack GPU0 was RTX 5090, UUID
`GPU-80ded6bd-1a89-2628-3d94-902187dbab1d`, driver `615.71.09`.
Each fresh process used BF16 KV, plain greedy decoding, capacity 40960,
stream execution, and only `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=off|on` changing.
Every pair generated 256 tokens. Prompt lengths were
9/11/12/25/63/64/65/127/128/129/511/512/513/2047/2048/2049/8192/32767.
These are prefixes of one pinned stream, not the five-input NInfer matrix.
The checker verifies every generated ID, both cursor positions, unpoisoned
state, actual capacity, artifact identities, exact arguments, and graph replays.
These checks do not compare full logits, all persistent bytes, or NLL.

The untimed 512-token profile used eager execution and synchronized per-launch
CUDA events. It confirms 16 triple-entry launches when enabled and none when
disabled. It is dispatch evidence, not throughput evidence.

Four unfiltered sanitizer runs completed with child exit 0 and zero errors:
memcheck/graph, memcheck/eager, synccheck/graph, and synccheck/eager. Each used a
128-token prompt and six outputs with triple enabled. These bound only that
workload. Racecheck/graph contains a startup line but no exit receipt or summary.
Racecheck/eager did not run. The full six-run safety gate did not pass.

## Retained failures and recovery

The first attempt put `--capacity` before `--output-tokens`, contrary to the
existing ordered CLI. It exited 1 before inference and restored services.
The corrected attempt put capacity last, completed the bounded checks above,
then lost its SSH runner. Its task-exit, cleanup, and result receipts are absent.
No planned seven-pair timing samples ran. Do not infer successful completion
from a terminal-monitor exit or from the clean sanitizer summaries.

Parent confirmed all recorded owned PGIDs absent and acquired the free GPU
lock before restoring only the originally active USER NInfer service. The
separate `qkv-recovery-20261013.iVvqSz/task-exit.json` records exit 0, owned
processes stopped, restored services, HTTP 200, and original verdict INCOMPLETE.
The originally inactive Comfy service stayed inactive. Original failures remain
unchanged; subsequent runners use remote tmux rather than an SSH lifetime.

## Offline regression and limits

`check-receipts.sh` returned exit 3 and wrote INCOMPLETE against the retained
archive. `test-check-receipts.sh` passed the archive case and twelve mutations:
failed child, wrong input hash, wrong capacity, poisoned cursor, changed token,
wrong PTX, wrong model, missing graph replay, filtered sanitizer, failed
sanitizer child, missing triple dispatch, and positive sanitizer summary.
`bash -n` and ShellCheck passed. Bash LSP is unavailable and installation was
previously declined.

Quality, actual transient peak, allocation-inclusive request latency, seven-pair
confidence intervals, the full 35-cell matrix, and combined-stack promotion are
NOT RUN. Sequence wall excludes session allocation. Payload sizes and sampled
free memory are not transient peaks. Triple remains off by default.
