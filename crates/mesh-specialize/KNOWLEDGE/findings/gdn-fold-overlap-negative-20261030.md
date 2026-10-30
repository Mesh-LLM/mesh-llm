# GDN fold overlap: diagnostic state-reader hazard

2026-10-30, HEAD `f001625a15851426fe10176d58c9947f4cede576`.
Source-only result. GPU, Cargo, sanitizers, timing, and state identity were
not run. No runtime or kernel code changed.

The native MTP teacher and recursive draft use a separate KV-only session.
Their read/write bindings do not intersect the batched GDN fold's outputs
or saved inputs. The teacher reads a completed target hidden prefix export,
not GDN state. Its final hidden row and proposal are needed for the next
seed. The fold reads per-layer saved K, decay, delta, pre-state, pre-history,
and QKV, and writes only target recurrent state and convolution history.

Waiting for a side-stream fold only at the next verify's first GDN consumer
does not protect every reader. With
`MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on`,
`src/kernels/cuda/stream_forward/speculation/decode.rs:550` forks target
state after drafting but before the next target forward. The fork copies
the full dense arena or mapped paged ranges through
`resident_state/backing.rs:277-295`. That includes fold outputs. There is
no explicit producer-stream wait before this copy; a later wait inside
verify cannot protect it. Successful draft readback completes the draft's
legacy work, not an independent nonblocking fold stream. This is an
ordering-proof failure, not a GPU-reproduced corruption claim. Incidental
allocation synchronization and usual kernel durations are not the proof.

HEAD already enqueues the fold asynchronously on its target stream and
allows legacy teacher work to proceed independently with the pool on.
The same diagnostic edge is unproven in that baseline. Kernel SUM of
0.172557 ms/round does not establish 0.172557 ms of removable critical-path
latency. The recursive draft graph does not include acceptance or teacher.

The requested candidate stopped before implementation under the explicit
instruction to stop on any hazard. No selector was added or default
changed. The complete binding inventory, causal chain, source references,
and gate dispositions are in `.omo/notes/fold.md`. A future attempt needs
completion ordering before diagnostic forks as well as verify consumers,
and measured critical-path evidence; ordinary compute disjointness alone
does not establish the full lifecycle contract.
