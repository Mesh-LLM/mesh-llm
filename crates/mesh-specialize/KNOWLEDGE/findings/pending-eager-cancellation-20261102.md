# Event-backed eager cancellation and physical retirement

Status: implemented and native-observed on Carrack for an eager single-slot
diagnostic. Affected lifetime sanitizers and partial-enqueue fault probes remain
unrun. This is not graph cancellation, scheduler fairness or full C3 parity.

## Ownership

`stream_forward/pending_forward.rs` retains an exclusive mutable borrow of
`StreamForward`, stable boxed token-upload bytes and an owned cursor transaction
before enqueue. The generic serial executor retains the session and work through
submission errors. The session cursor is replaced with a poisoned, identity-bound
lease while in flight; successful completion restores the same cursor once.
Discard leaves it poisoned because cancellation does not roll back device writes.

Submit enqueues eager body/head/export work and records a completion event. It
does not explicitly synchronize, read results or commit the cursor. Pageable H2D
can still block inside the driver. Poll uses actual `cuEventQuery`: success is
Ready, CUDA code 600 is Pending, and other codes fail. Readback and publication
follow the exact event's completion. A second reservation remains Busy while
owners are retained, including after cancellation and before retirement.

The original synchronous executor and `BOUNDARY_EXECUTOR=on` diagnostic remain
unchanged. New `eager-pending` and `eager-pending-gated` diagnostic modes require
decode/verify graphs off and no capture or recording; they do not force graphs
off. Ordinary forward and batched-verify arithmetic are unchanged.

## Deterministic native observation

The gated diagnostic uploads tokens first, then enqueues a host function before
the real CUDA forward. NVIDIA documents that the host function follows prior
stream work and blocks following work. It calls no CUDA API, waits only for an
independent host release, and cannot unwind through the FFI boundary. Context
errors may skip the callback, which is failure rather than proof of Pending.

A host-only watchdog acknowledges arming before callback enqueue and remains
active until physical retirement. Deadline, disconnect or controller failure is
sticky and invalidates the observation even if outputs later match. Every wait
and drain releases the gate first. Callback userdata remains owned through a
confirmed context drain, including skipped callbacks; failure cannot free live
readers. The isolated process still requires an external completion deadline.

The parent ran six observations: BF16 and FP8, each with original synchronous,
ungated pending and gated pending execution. Both gated cases observed nine
actual Pending queries, including cancellation of the third forward. Busy and
publication rejection checks passed; ordinary-control IDs and full logits match
exactly. All nine watchdogs per gated case were armed, retired and joined with
no failure and a controller release. Every native command and collector exited
0; immutable input/evidence hashes, service/GPU postchecks and owned-cache cleanup
were verified by the parent.

```text
native-tested host 7200c486613b299058c569b0abd8604e1f1f983d6cdc0147fe9a5696f7a14b87
PTX 11ec23f17c0ba71b1aa34a0f3e9894d02cbddec639d29bf662f18afa5d0f0d8a
summary b46d27ba84c6bb787922859642919952627d02b985ed8806152d685fa01e8292
BF16 gated ee913b2f2168919b9d9241e5f4b76ebf5b52eaf0307bafcf016c06c4f3a6d77c
FP8 gated def863ec2fff0ae6023f823bcef197de610329be2fbc947942132d2ef6299a9c
```

Evidence is under `evidence/pending-eager-native-polaris-20261102-v1` in the
Carrack parity worktree. The live integration's 10 affected files were compared
byte-for-byte with the Linux-built and native-tested source after package-aware
formatting. Linux fmt/check, 1,955 tests, warning-denying Clippy and the supported
tools build pass. Workstation check and 1,217 tests pass; workstation all-target
Clippy reports 14 unchanged-source dead-code findings in five other owners.
The console-output gate still reports three pre-existing archived-source prints.
None are suppressed or counted as a clean gate.

Partial enqueue, event/readback errors, watchdog rescue and failing completion
boundaries require separate evidence. Normal success plus exact output is not
proof of those fault paths, sanitizer coverage, cache retirement or full C3.

## Bounded scheduler admission and prefix eviction

Two later isolated diagnostics add native observations without changing the
scope of the original six-mode proof or qualifying the tracked integration.

The scheduler diagnostic passed in BF16 and FP8. While the actual completion
event remained Pending, cancellation kept the executor Busy, retained work and
one capacity charge, blocked the second admission, and rejected publication.
Physical retirement released the work and refunded the charge. The second
request then admitted once and matched independent ordinary IDs and full
logits. Both native runs and production state replays exited 0. Original
collector/postcheck/final statuses, input/evidence manifests, cache absence,
empty GPU process list and lock release were verified.

```text
scheduler host ec617922504d4b413ebac4f4a4a41734093a525c3a5fc463787ef671f0ffa05a
scheduler summary 436ca7a49a3b540f3a42eb393ccc4f9497a422f0f90718277dbf826fc000a8dc
scheduler evidence pending-scheduler-native-polaris-20261102-v1
```

The prefix diagnostic also passed in both KV formats, with baseline state
replay and a separate saved-prefix comparator. Logical cache clear removed the
entry while a retained packed owner kept its bytes alive through the pending
event. Payload destruction occurred after retirement. Restored state, hidden
bytes, all 248,320 BF16 logit values and the selected ID matched independent
cold execution for the `[3,1]` partition. BF16 copied 128 state ranges; FP8
copied 192 ranges including its status storage. The parent verified all six
original native/replay statuses, both complete native sidecar manifests and
final collector integrity/cleanup.

```text
prefix producer/replay host 83726e75e034a09f1158c2f2f290ec48472bd4fd6d4f8d67423e2d74695a91be
prefix summary 75f4074f7bcaaa13c7a8bcd6176f3985c99c54df87e173e0e74c8fea21ca8768
prefix evidence pending-prefix-native-polaris-20261102-v1
```

Both evidence roots are under the Carrack parity worktree's `evidence/`.
These diagnostics remain isolated, not a promotion of live runtime behavior.
Logical eviction is not physical reclamation while in flight. CPU replay checks
saved bytes and receipt consistency, not event re-execution. Sanitizers,
fairness, reference-side comparison, throughput and full C3 remain open;
both summaries retain `allqualified:false`.

## Bounded physical-page admission

A later isolated quota probe passed calibration and confirmation in BF16 and
FP8 at the unchanged 2,047 submitted rows and capacity 40,960. Confirmation
holds A's completion event Pending and retains its physical-page charge while
B requests growth. B receives typed capacity exhaustion with zero available;
its mapping, cursor, poison flag and the shared ledger remain unchanged. Both
Pending and Busy are observed before and after denial. Commit retains A's
charge; only owner release refunds it, after which B can grow and final usage
returns to zero. All full cold/A/B logits and selected IDs match in the native
probe. This is native quota evidence, not an independent saved-byte state replay.

The original pre-body gated quota attempts failed: submission blocked in a host
launch wrapper until the 30-second watchdog released the callback. The wrapper
name did not prove use of `cuLaunchKernelEx`; no driver queue capacity was
inferred. The quota adapter now selects a terminal gate after body/head/export
and before the completion event. Existing eager diagnostics retain their
pre-body gate. The terminal gate blocks event retirement, not necessarily body
execution. Paired host traces independently verify this ordering and event
record return by 0.0147 seconds BF16 and 0.0201 seconds FP8. Watchdogs remain
unchanged and retire through controller release with no failure.

BF16 denies 167,772,160 bytes with a full 541,065,216-byte ledger; FP8 denies
136,314,880 with a full 505,413,632-byte ledger. Dropping A leaves only B's
initial charge (186,646,528 / 184,549,376 respectively), B growth reaches
354,418,688 / 320,864,256 and final charge is zero in both formats. All four
original native calibration/confirmation exits and collector/final exits are
0 with postcheck flag 0. Native state inventories, input/final manifests,
service equality, comfyui-mcp false, cache absence and GPU/lock release verified.

```text
quota host 51ab055018ecbdde88716b7855722c517d8efd89a8adc69d1e7984476a8f77f3
quota summary 7dd0fb07b8f9382928f0ffdfefc3bc1edda6585039b5d58c4b6f4b2d096224f8
quota inventory 0b4105b07630c3d9f15ed6e7c2dc9c57436008b75737ff29781ca6e2e13f51c6
quota evidence quota-terminal-gate-native-polaris-20261103-v1
```

Independent CPU replay subsequently checked the actual saved quota state bytes
in both formats. A narrow explicit quota-report adapter admits every state
against its canonical target layout, frontier, capacity and FP8 status planes,
then invokes the existing streamed `compare::states` for calibration integrity,
calibration/confirmation cold, cold/A and cold/B. Full 248,320-value logits and
IDs also match. The eight canonical state admissions/eight byte comparisons
passed with original replay/collector/final exits 0 and postcheck flag 0.
The complete native inventory and input bindings verify before and after, and
the replay cache is absent. The probe emits no separate hidden-state snapshot.

```text
quota replay tool 11aeed5c967cca6656926172acf08db37c4d385b1344243c422e40b6945178d0
quota replay summary c61043658413c406798c0371d28a00f52e62ef3a498efc689c592aa760a43b39
quota replay inventory 75558b86e4f0702b305b86f1fc2bf6936386e0582fc0041a93b52d3f430ce494
quota replay evidence quota-state-native-replay-polaris-20261103-v1
```

Replay is saved-byte validation, not CUDA event re-execution or a new native
mechanism. Its verdict keeps `qualified:false`, `saved_bytes_only:true` and
`native_failure_repaired:false`.

This source remains isolated and unpromoted. Fault/sanitizer coverage, broader
physical-page lifecycle scenarios, reference-side observation, matched memory
and throughput, and the complete 15-mechanism C3 comparison remain open. The
summary retains `allqualified:false`; the failed pre-body observations and
their original statuses remain preserved.

Reference: <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html>
for `cuLaunchHostFunc`, and the Driver API event documentation for `cuEventQuery`.
