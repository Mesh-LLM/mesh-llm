# MTP draft without success-path synchronization (2026-10-10, negative)

The native MTP draft forward calls `context.synchronize()` after each resident op
(activation, norms, embedding, attention prepare/core/gate, Q8 FC, Q4 head). A trial
switch `MESH_SPECIALIZE_MTP_DRAFT_SYNC=async` skipped those 11 success-path
synchronizations and kept the error-path drains. All work stays on the default stream,
so downloads and frees still order behind the launches.

## Result (Carrack RTX 5090, mtp4, 256 output tokens)

| Prompt | sync tok/s | async tok/s | draft s | teacher s | tokens |
|---|---|---|---|---|---|
| pg19-512 | 113.71 | 114.09 | 0.267 → 0.262 | 0.251 → 0.249 | identical (b6696b46) |
| story-128 | 88.35 | 88.88 | 0.352 → 0.341 | 0.361 → 0.355 | identical (2ccc9624) |

Verify argmax chain equal in all runs. The gain is within run-to-run noise, so the
switch was not committed.

## Why

Each resident op still allocates its outputs with `cuMemAlloc` and frees inputs with
`cuMemFree`. A free blocks until the device is idle, so the device drains at every op
whether or not the explicit sync runs. The draft-plus-teacher cost (~6.5 ms per round)
needs persistent per-session buffers for every resident op on the draft path, or a
draft that runs inside the stream graph. Both touch the shared resident modules used by
the trials.

Evidence: `evidence/stream-mtp-draft-async-20261010/`.
