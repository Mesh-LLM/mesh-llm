# Exact-prefix restore cost, 2026-10-29

## Finding

Our checkpoint already lives on the GPU and already stores the terminal selected
token. The avoidable cost is constructing a fresh **zero-initialized full-capacity
session** before copying the defined checkpoint bytes over it. At capacity 40,960,
BF16 KV, this uploads 2,838,298,624 zero bytes from pageable host memory in 2,707
synchronous calls. Only 290,258,944 state bytes actually need restoring.

The measured 129.753 ms exact-hit TTFT is consistent with this initialization,
not a second model prefill. On cold requests the first kernel starts at
124.468, 129.044, 129.511, and 128.864 ms after capture entry. On the exact hit,
the first kernel starts at 129.781 ms, **after** TTFT ends at 129.753 ms: it is the
first continuation decode, not prompt recomputation. This is direct evidence
that the dominant delay precedes model execution. Exact per-call attribution
still requires a driver trace; these files do not provide one.

Implemented the local correction in the requested isolated HEAD archive. All
three required gates pass. No GPU work or GPU lock acquisition was performed.
Actual post-fix TTFT and GPU state/ID correctness remain unmeasured; the operator
script is supplied rather than claiming a measured 1 ms result.

## Sources and measurement boundaries

Our baseline: Carrack `/data/parity4-evidence-20261025/sched-prefix-bEhfyHeQ/`
`ours.json`, `ninfer.json`, and `sequence.json`, read-only. Sequence lengths:
2,080 / 2,080 / 8,224 / 8,224 / 2,080; 64 output IDs, capacity 40,960, four
entries, 8 GiB cache budget. Request 5 repeats request 1. Our requests 1-4
compute all prompt tokens; request 5 restores 2,080 and computes zero.

Archive base: local HEAD `a5e57a21db3cb36183f6fa5c7a172a8fa27633b1`.
Fix tree: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-restore/`.
Target directory: sibling `tmp/target-restore`. No index operations or commits.
NInfer references below are relative to
`/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, revision
`2c94555b8a74c3feff25df8a50b767c22961e559`.
Our references below are relative to `crates/mesh-specialize/src/`, at HEAD
before the patch unless explicitly described as new.

Our TTFT is measured inside synchronous backend execution, before the remaining
63 decode steps, not HTTP or executor result-publication latency
(`kernels/cuda/stream_forward/request_sequence/backend.rs:36-46`). NInfer's
1.021081 ms is the first-token observation since submit, including 0.174231 ms
queue wait. Our diagnostic synchronizes its first observed kernel's CUDA event
(`kernels/cuda/launch_profile.rs:32-54`); on this exact hit that kernel occurs
after the measured first-token boundary. Graph modes differ: our report has
decode/verify graphs off; NInfer options have CUDA graphs enabled. The exact-hit
branch does not execute our decoder graph, so that difference cannot explain
the pre-kernel 129 ms delay.

## Our exact-hit operations, in order

1. Enqueue, reserve executor ticket, admit one request, and submit synchronous
   backend work (`kernels/cuda/stream_forward/request_sequence/lifecycle.rs:16-39`).
   Host metadata only. Weights, module, stream workspaces, identity hashing,
   and cache construction occur once before this loop
   (`kernels/cuda/stream_forward/request_sequence.rs:43-82`), not per hit.
2. Begin first-kernel capture, start TTFT clock, and serialize cache counters
   (`request_sequence/backend.rs:36-45,81-85`, relative to the same stream-forward
   directory). No model launch here.
3. Retire boundary readers: drain, synchronize context, invalidate any retained
   decode/verify executable (`kernels/cuda/stream_forward/bench/prefix.rs:71`;
   `kernels/cuda/stream_forward/prefill_boundary_check/live.rs:66-81`). Graphs
   are off in this evidence. No graph rebuild occurs before the selected token.
4. Longest exact token-prefix lookup and LRU refresh
   (`engine/prefix_cache.rs:189-211`). Restore independently rechecks all four
   execution-identity fields, exact prefix tokens, capacity, and token range
   (`kernels/cuda/stream_forward/prefix_checkpoint.rs:141-175,293-306`). It
   validates CUDA context, fixed geometry, capacity, and V storage format too.
5. Context synchronize (`prefix_checkpoint.rs:306`). Allocate a full-capacity
   independent resident state through `ResidentState::new_with_format`
   (`prefix_checkpoint.rs:307-311`; `kernels/cuda/resident_state.rs:31-43`).
   Backing selects dense by default, takes a same-size pool block or calls
   `cuMemAlloc_v2`, then initializes it (`kernels/cuda/resident_state/backing.rs:93-111`;
   `kernels/cuda/driver.rs:438-472`). Pool reuse does **not** skip initialization.
6. Default session zero mode is `host`
   (`kernels/session_zero.rs:1-6,25-36`). Clear the entire arena with 1 MiB
   synchronous `cuMemcpyHtoD_v2` uploads from a 1 MiB zero Vec
   (`kernels/cuda/resident_state.rs:294-335`; `kernels/cuda/driver.rs:525-550`).
   No checkpoint state is downloaded. `device` would memset full capacity;
   `selective` would memset the 153,944,064 GDN bytes. Both are redundant before
   complete checkpoint overwrite. These alternative modes are not recorded in
   the baseline JSON; the default-host interpretation is supported by the cold
   pre-kernel offsets and the 2.84 GB transfer calculation, not an env receipt.
7. Validate restored layout/format. Allocate 21,299,200 bytes of prefix hidden
   output (`prefix_checkpoint.rs:312-318`). Restore 128 defined state ranges
   using synchronous D2D calls (96 GDN history/recurrent ranges and 32 active
   K/V ranges), then one D2D copy of all 2,080 hidden rows. Context synchronize
   (`prefix_checkpoint.rs:418-443`; `kernels/cuda/resident_state.rs:184-196`;
   `kernels/cuda/driver.rs:494-519`). All destinations are independent owners.
8. Fork the saved cursor and publish the session only after copies complete
   (`prefix_checkpoint.rs:319-329`). Increment restored counters and return
   the checkpoint's saved selected u32 immediately
   (`kernels/cuda/stream_forward/bench/prefix.rs:85-89`). The temporary copied
   prefix-hidden buffer drops on return. There is no final-chunk re-prefill,
   output-head run, token readback, or checkpoint recapture on this exact branch.
9. Record TTFT and append the first token to generated IDs. Only then run the
   remaining 63 one-token forwards (`request_sequence/backend.rs:43-50`). Later
   retire/synchronize/counter serialization and scheduler publication are outside
   TTFT. They must not be attributed to first-token latency.

Capture is outside the exact-hit path: it fences and reads the terminal
selection, allocates a packed device buffer, D2D copies only defined state and
full-prefix hidden, and fences again (`prefix_checkpoint.rs:221-282,376-415`).
FP8 capture additionally checks status bytes through bounded host scratch;
BF16 has no such status transfers. The immutable packed checkpoint itself is
never serialized through host RAM.

## Byte costs at RTX 5090 bandwidths

Schedule geometry is explicit in `packages/qwen3_8_27b/schedule.rs:9-19,65-84,99-129`:
48 GDN layers, 16 full-attention layers, four KV heads, 256 head width. GDN
history is BF16, recurrence FP32. The checkpoint range tests independently assert
`153,944,064 + past * 65,536` BF16 state bytes
(`kernels/cuda/stream_forward/prefix_checkpoint.rs:456-484`).

These are transfer-only estimates, not measurements. Assume 1,792 GB/s peak VRAM
bandwidth, 800-1,400 GB/s effective DRAM traffic bandwidth, and 25-55 GB/s
effective PCIe host upload bandwidth (link width/speed were not measured).
D2D requires reading and writing, hence estimate `2 * bytes / bandwidth`.
Driver calls, pageable staging, allocation, fences, CPU contention, and clocks
add cost. A 5090 VRAM bandwidth number cannot price a host upload.

| Work | Logical bytes | Calls | Transfer-only estimate |
| --- | ---: | ---: | --- |
| Full-capacity host zero upload, removed | 2,838,298,624 | 2,707 H2D | 51.6-113.5 ms plus per-call/staging overhead |
| GDN restore | 153,944,064 | 96 D2D | 0.172 ms peak floor; 0.220-0.385 ms effective |
| Active BF16 KV, 2,080 rows | 136,314,880 | 32 D2D | 0.152 ms peak floor; 0.195-0.341 ms effective |
| Total defined state | 290,258,944 | 128 D2D | 0.324 ms peak floor; 0.415-0.726 ms effective |
| Full-prefix hidden, BF16 2,080 x 5,120 | 21,299,200 | 1 D2D | 0.024 ms peak floor; 0.030-0.053 ms effective |
| Restore state plus hidden | 311,558,144 | 129 D2D | 0.348 ms peak floor; 0.445-0.779 ms effective |
| Checkpoint H2D / D2H during exact restore | 0 / 0 | 0 / 0 | 0 |
| Dense destination allocations | 2,838,298,624 + 21,299,200 | 2 | Pool hit or driver allocation; not inferable from bytes |
| NInfer terminal hidden | 10,240 | retained state view | No full-prefix hidden copy needed for selection |
| NInfer BF16 vocabulary logits | 496,640 | output-head result | Compute/head-weight traffic, not a checkpoint transfer |

At 129.753 ms the full-arena zero upload corresponds to 21.9 GB/s effective
end-to-end throughput including call overhead, a plausible pageable upload
rate. D2D copies alone cannot explain that time without implausibly low device
bandwidth. Cold TTFT 283.372 ms versus NInfer's approximately 140 ms includes
the same roughly 125 ms pre-first-kernel delay, plus our synchronous capture and
hidden export. Do not label the full 2x cold gap a prefill-kernel throughput gap.

## NInfer's corresponding path

1. `src/runtime/engine/context_cache/prefix_index.h:11-36` supplies a semantic
   shortlist, not authority to restore. `src/models/qwen3_5/session/source.cpp:8-20`
   verifies frontier, identity tag, digest, and actual token/position/media
   identity. `source.cpp:83-98` chooses Fork for device-resident state, Restore
   only for nonresident state, and Move for an exclusively consumable source.
2. `src/models/qwen3_5/session/binding.cpp:91-105,114-121` revalidates the
   checkpoint and records its frontier and terminal-hidden validity. It obtains
   state/history reservations, rather than allocating and clearing a dense
   40,960-row session. Fork prepares a pending writer; Move transfers the image
   identity (`binding.cpp:299-342,406-431`). A device-resident ordinary Fork
   does not eagerly copy the whole recurrent image in the binding operation.
3. KV history binding reuses/forks history membership, checks whether pages are
   already device-covered, and reserves transfers only for missing replicas or
   a writable partial tail
   (`src/models/common/context/directory/history.cpp:972-1035`). It does not
   unconditionally copy all 136 MB of active KV. Mutable continuations use the
   state/history ownership machinery; this is not unsafe aliasing of a mutable
   checkpoint. Host restore and page-tail copy paths exist, but cannot be assumed
   taken from `prefix_reuse_path=1` alone.
4. Prefill begins and ends at the restored frontier, giving width zero
   (`src/models/qwen3_5/session/execution.cpp:39-60`). `begin_target` returns for
   width zero and `advance_target` immediately completes
   (`src/models/qwen3_5/program/decode.cpp:127-128,198`). No last chunk is rerun.
5. NInfer retains **terminal hidden**, not a preselected next token or all old
   logits for this path. `src/models/qwen3_5/program/execution.cpp:94-100`
   saves the last prefill hidden row into the continuation image. On width zero,
   `src/models/qwen3_5/program/decision.cpp:170-201` reads that retained hidden
   view, projects the output head, and samples with the current request settings.
   It sets frontier/count metadata and copies frame egress to host asynchronously
   (`decision.cpp:182-209`). Result readiness is event-based
   (`src/models/qwen3_5/program/execution.cpp:145-154`). Thus it pays roughly one
   head/sample plus scheduling, not a decoder forward or a full-capacity clear.

NInfer request 5 reports 2,080 reused, zero computed, prefix path 1, and 1.021081 ms
to observed first token. Source establishes the mechanism; the evidence does
not identify the exact Fork/Move residency choice or provide a per-copy trace.

## Correction and remaining costs

`restore-cost.patch` adds `ResidentState::for_prefix_restore` and separates
backing allocation from cold initialization. Only `PrefixCheckpoint::restore`
calls it. Cold sessions still use the original initializer. The restore's Plan
already requires the complete canonical Qwen layout and enumerates all defined
GDN state and active KV rows. Those bytes are copied before the saved cursor is
forked/published; future KV rows are append-before-read, just as in existing
selective initialization. Padding and unused KV rows are not observable model
state. Paged storage still requires the existing selective mode and maps restored
ranges through the existing copy methods. Errors drop partial owners without
publishing a session. No new unsafe code, selector, identity relaxation, shared
mutable ownership, or arithmetic change was introduced.

The fix removes 2.84 GB of pointless host traffic on the baseline restore path.
It deliberately retains independent D2D restoration, hidden copying, context
fences, and dense allocation/pool behavior. Those leave a possible few-ms gap
against NInfer's retained image/history bindings; 129 synchronous D2D calls are
not free even if bulk bandwidth is high. Removing hidden copies on exact hits
or introducing COW/device-session ownership is a separate optimization, not
needed to remove the traced dominant cause. No claim of measured post-fix parity.

## Gates and reproduction

Executed on Carrack, isolated copy and target directory, serially while holding
`flock /tmp/mesh-specialize-build.lock`, nightly-2026-09-25:

- `cargo fmt --all --check`: exit 0, empty `restore-gates/fmt.log`.
- `just with-lld cargo test -p mesh-specialize --lib`: exit 0; 1,828 passed,
  zero failed, one pre-existing ignored; `restore-gates/test.log`.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`:
  exit 0; `restore-gates/clippy.log`.

Cargo emits pre-existing workspace manifest warnings (missing inherited lints,
redundant homepage/repository, unused workspace dependency). The test link emits
the existing mold-unavailable fallback warning; warning-denying Clippy passes.
The first attempted inline gate command had a shell quoting error before running
the gates. The checked-in `restore-gates.sh` corrected that; the complete rerun
exited 0. Shell syntax checks of both scripts pass. Rust LSP diagnostics were
not used on remote source; compiler and Clippy checked the Linux implementation.
No new host-only test pretends to prove CUDA initialization correctness. Existing
checkpoint tests cover canonical complete ranges, saved selection, identity
rejection, cursor forks, and suffix behavior. Existing real-device boundary proof
compares restored state/hidden; it was read, not executed by this helper.

Operator GPU replay (not run here): build a patched xtask through the permitted
Just build lane in this isolated copy, then run on Carrack:

```bash
bash .omo/notes/restore-check.sh /absolute/path/to/patched/xtask /absolute/path/to/matching/probes.ptx
```

The script acquires the GPU0 lock before any work, creates a new evidence dir,
replays the original sequence with BF16 KV, graph modes off, host zero mode, and
a clean environment, then fails unless all 64 restored IDs equal the cold IDs
and the historical cold IDs. It also checks prompt equality, identity receipt,
and reused/computed accounting, and reports cold/restored TTFT in milliseconds.
The matching binary/PTX are explicit arguments to prevent accidentally checking
the old unpatched bundle. No CUDA command was run during this task.

kb: none in the shared tree. This scoped source/cost investigation is recorded
here as requested; the parent can promote it into the knowledge index after
real-device qualification. The shared working-tree Rust files and index remain
untouched; the deliverable is the isolated implementation plus this patch.


## GPU check (2026-10-29 21:08, restore-cand-bundle = HEAD + patch)

Evidence `/data/parity4-evidence-20261025/restore-check-jJSiq6mM`. Restored request token IDs equal the cold request IDs (ids_equal true), reused 2080, computed 0. Restored TTFT 129.75 ms -> 2.70 ms; cold TTFT 282.5 ms unchanged. NInfer exact restore: 1.02 ms.
