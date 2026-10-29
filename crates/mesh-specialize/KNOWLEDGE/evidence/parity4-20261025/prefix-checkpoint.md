# Reusable CUDA target prefix checkpoint, 2026-10-25

Parent checkpoint: registered implementation and six native pure tests pass.
Actual exact restore and two different suffix continuations after eviction passed
BF16/FP8 with eager/graph settings, comparing full active state, hidden, logits,
and selected tokens. Each partition recorded three cache hits. See
`runtime-hardware-checkpoint.json`. Default-off ordinary raw-request integration
now consumes these checkpoints; its separate live replay test is queued.
Sanitizer, latency, throughput, draft rebuild, and complete prefix-parity evidence
remain open. The original source/ownership contract follows.

## Delivered ownership contract

`src/kernels/cuda/stream_forward/prefix_checkpoint.rs` is explicitly specialized
to the current Qwen3.8-27B schedule. `Plan::new` (line 61) first requires equality
with `Schedule::with_kv_dtype(capacity, kv).states`, then reuses
`kernels::prefill_boundary_check::compare::defined_ranges`. This rejects missing,
extra, foreign, mis-sized, or noncanonical regions before applying that planner's
fixed Qwen strides. It does not infer generic geometry from names.

The immutable `PrefixCheckpoint` owns one packed device allocation, range
metadata, the exact `PrefixIdentity`, consumed token IDs, a fork of the healthy
committed cursor, the session's `SessionVFormat`, and the terminal selected token.
The allocation contains all 48 convolution histories and recurrences, active K/V
rows and FP8 scale/status rows when applicable, followed by all BF16 hidden rows.
Neither state padding nor unused KV capacity is copied. No checkpoint buffer or
device pointer is exposed to callers, kernels, or CUDA graphs.

`capture` (line 221) checks the source cursor, nonempty token prefix, vocabulary,
selection frontier, exact hidden extent, actual context, Qwen shape, capacity,
storage format, layout, arena extent, and existence of a completed forward. It
calls real `Context::synchronize` before copying and checks the retained selection
against the supplied terminal `StreamOutput`. All active FP8 status bytes must
be zero. Copies and the final context fence must succeed before publication.
Completion/copy/status failure poisons the source session. Boundary validation
failure leaves the caller's session unchanged.

`restore` (line 287) checks the exact identity, prefix relation, token vocabulary,
request capacity, actual context, forward geometry/capacity and storage format.
It allocates fresh `ResidentState` with the saved layout/format and a fresh hidden
buffer. The saved ranges and hidden rows are copied, followed by a real context
fence; only then is the saved valid cursor forked into the returned `Session`.
It never fabricates cursor advancement with dummy transactions. Failed restores
publish no owner. All allocations use existing Buffer RAII and synchronous copy
APIs; no unsafe code or raw-pointer copy was added.

For an exact request, `Continuation::Selected(token)` is the pending next token,
not an additional consumed row. For a longer request,
`Continuation::Suffix { first }` requires the actual suffix tokens to be prefilled
through target forward before selecting again. It intentionally does not expose
the old selection on this branch. Repeated restores can take different suffixes
without mutating the checkpoint or another restored session.

## Source proof and limits

Paths in this section are relative to `crates/mesh-specialize/`.

| Contract | Existing source inspected |
| --- | --- |
| Immutable borrowed payload, exact longest-prefix LRU, bounded bytes | `src/engine/prefix_cache.rs`, `PrefixCache::insert` and `lookup` |
| Healthy cursor fork and poisoned transaction rejection | `src/engine/session.rs`, `Cursor::fork`, `begin`, `Transaction::drop` |
| Real forward synchronizes and checks FP8 status before commit | `src/kernels/cuda/stream_forward.rs:552`, `execute_checked` |
| Whole-prompt hidden accumulation | `src/kernels/cuda/stream_forward/prefill_boundary_check/prefill.rs:94` |
| Retained allocations still execute all prompt rows | `src/kernels/cuda/stream_forward/speculation/reuse.rs:15` |
| Fused draft append and final context fence | `src/kernels/cuda/stream_forward/speculation/decode/fused_prefill.rs:21` |
| Latest-forward-only hidden export and legacy-stream fence | `src/kernels/cuda/stream_forward/verify.rs:190` and `:206` |
| Existing region-safe device copies | `src/kernels/cuda/resident_state.rs:148` and `:160` |
| Full storage contract construction | `src/kernels/cuda/resident_state.rs:28`; `src/kernels/kv_v_format.rs`, `ensure_same_storage` |
| Synchronous disjoint D2D copy and graph-capture exclusion | `src/kernels/cuda/driver.rs:492` |
| Real context completion and graph-capture exclusion | `src/kernels/cuda/driver.rs:382` |
| Existing GDN packing and nonblocking-stream ordering precedent | `src/kernels/cuda/stream_forward/gdn_snapshot.rs` |
| Canonical geometry and exact complete region roster | `src/packages/qwen3_8_27b/decoder.rs` and `schedule.rs` |

Completion does not authenticate provenance. Existing Session/Buffer/StreamOutput
types do not carry token history, an execution generation, or hidden-export
provenance. The parent must supply the identity and tokens used to run the source
session, and the full hidden export from that same prefill, at its terminal
boundary before another target forward. A same-size unrelated hidden buffer, a
forged StreamOutput with the same token, or a falsely labeled weight/profile
identity cannot be detected by these existing types. The adapter rejects stale
frontier/extent/selection values that it can observe; it does not claim to solve
the missing provenance contract. A stronger producer-issued boundary receipt
would require parent-owned changes to Session/forward/export metadata, not a
fabricated completion boolean or another worker-owned generic policy.

Checkpoint memory cannot become a graph dependency: its pointer stays private and
copy APIs reject graph capture. Borrowed restore completes before the cache can
be mutated or evicted. Returned owners are independent; their graph lifecycle
must still use the existing forward binding/retirement rules. Source-session and
restored-session graph retirement are not equivalent to checkpoint eviction.
An unrecoverable CUDA error remains subject to the driver's existing cleanup
contract; this adapter does not introduce asynchronous transfers or a new recovery
policy.

## Exact parent integration hooks

No visibility changes to existing methods are needed when this file is registered
as a child of `stream_forward`; Rust descendants can access its private fields,
and ResidentState/Buffer/Session methods already have CUDA-parent visibility.

1. In `src/kernels/cuda/stream_forward.rs`, add
   `pub(in crate::kernels::cuda) mod prefix_checkpoint;`. No Cargo manifest change
   is needed. The existing `engine::prefix_cache` and host `compare` modules are
   already registered.
2. At the terminal target-prefill boundary, while the real `StreamOutput` remains
   available and before speculative continuation, call:

   ```rust
   let checkpoint = PrefixCheckpoint::capture(
       stream, identity.clone(), prompt, &mut target, &hidden, &output,
   )?;
   let captured = checkpoint.capture_stats();
   checkpoint.insert(&mut cache)?;
   ```

   Use the `(output, hidden)` boundary in `prefill_boundary_check/prefill.rs`;
   corresponding retained/fused paths also retain `output`. A final chunk must
   actually select. Do not call with `verify_hidden`, only the last chunk, or
   `forward_chunked` without separately accumulating each chunk's hidden rows.
3. Keep `PrefixCache<PrefixCheckpoint<'ctx>>` owned within the CUDA context
   lifetime. Populate identity from the artifact content identity, complete
   arithmetic/execution profile, KV/storage format and geometry/capacity. Never
   use allocation address or allocation reuse as identity or a prefix hit.
4. On `cache.lookup(&identity, request)`, call
   `hit.payload.restore(stream, &identity, request)?` while the immutable borrow
   lives. It returns `RestoredPrefix { session, prefix_hidden, continuation,
   copied }`. Release the cache borrow before insertion/eviction. `insert` binds
   the key and byte charge to its payload; avoid the generic insert method with
   manually mismatched metadata.
5. For `Suffix { first }`, allocate a full-request hidden buffer, copy the restored
   `[0, first)` rows into it, then use the actual prompt-forward chunk loop on
   `request[first..]`, exporting each chunk at its absolute hidden-row offset.
   Select on the terminal suffix chunk. Preserve all hidden rows for later draft
   initialization. Rebuild draft state from the complete hidden/shifted-token
   sequence; draft state is not included in this target checkpoint. The original
   full-prompt loops assume a zero cursor and must not simply be called unchanged.
6. Register/use all exposed methods and types in the real integration before
   warning-denying compilation; merely registering unused experimental APIs may
   surface dead-code/unused-import warnings. Do not suppress those warnings.

The six inline tests can run under this Linux module without executing CUDA.
For non-Linux host tests, the parent can path-include this same file under
`kernels.rs` with `#[cfg(all(test, not(target_os = "linux")))]` and
`#[path = "kernels/cuda/stream_forward/prefix_checkpoint.rs"] mod prefix_checkpoint_tests;`.
Only the device implementation is Linux-gated. That optional registration must
also satisfy local dead-code checks; no alternate implementation was added.

## Accounting and validation

For prefix length P, state bytes are `153944064 + 65536*P` for BF16 and
`153944064 + 33536*P` for FP8. Hidden bytes are `10240*P`. The packed payload is
their exact sum; state range counts are 128/192, plus one hidden copy per capture
or restore. FP8 capture additionally reads `512*P` status bytes using 4 KiB host
scratch. Counters increase after successful API calls; partial failure returns
an error, not a success receipt. `bytes()` charges the device payload to the LRU,
excluding Rust token/layout/range/identity metadata and allocator pool reserves.
Fresh restore initialization is real work but not included in copy counters;
whole-request timing and allocator measurements must account for it separately.

Six tests are authored for BF16/FP8 packing at partial/full capacity, canonical
layout rejection, hidden/frontier/selection/poison rejection, identity components,
exact versus differing suffix continuation, and independent cursor forks. Tests
were NOT RUN. Source audit found 562 source lines, below the 700-line bound; every
function is below the workspace's 200-line limit. Patch tooling reported rustfmt
formatting. Rust diagnostics, Cargo check, Clippy and test commands were not run
because no build slot was assigned. No existing file was edited.

Parent qualification still needs real cold/restored byte comparison of defined
target state, complete hidden exports, token chains, cursors and draft behavior;
two suffixes from one checkpoint; cache eviction before restored continuation;
BF16/FP8 and graph/eager paths; negative context/capacity/status cases; sanitizers;
and measured copy counts, peak memory and whole-request latency. Partitioned
suffix prefill may change arithmetic order relative to a different cold chunk
partition, so byte-exact equivalence must be tested, not inferred from copying.

Host: macOS arm64. CUDA device, driver, clocks and GPU toolchain: not exercised.
Revision: uncommitted scoped new files in the supplied shared workspace; no git
commands or commits were run. Reproduction commands: none executed. No C++ source
was copied. No service, SSH, child task, environment flag or global was added.
