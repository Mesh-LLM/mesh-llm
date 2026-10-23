# Native draft graph event ordering

F4 revises the existing default-off MESH_SPECIALIZE_MTP_DRAFT_GRAPH=off|on
experiment at base 1b7948d4c. Class remains EXACT. Kernel arithmetic, launch
dimensions, graph capture/replay contents, chain routes, and the OFF path are
unchanged. No PTX or assembly sites changed.

## Ordering

The eager suffix seed ends in execution/proposal.rs::enqueue_chained, whose
selector and proposal-token kernels use Function::launch on the legacy default
stream. The draft graph owns a nonblocking stream, so implicit default-stream
ordering does not cover graph writes.

Two request-owned events replace the explicit per-round host waits:

1. Upload the two host cursor positions as before, then record ready on the
   legacy stream and enqueue cuStreamWaitEvent on the graph stream. Both the seed
   outputs and staged position upload precede the graph input copy and replay.
2. After the final graph output copies, record finished on the graph stream and
   enqueue cuStreamWaitEvent on the legacy stream. The existing blocking
   cuMemcpyDtoH_v2 in TokenChain::read then completes the graph writes as well as
   the eager seed before buffers can be released.

finish_round now publishes a device dependency, not host completion. Its two
callers retain buffers until their following synchronous read or whole-context
drain. The op check's per-step hidden downloads are also legacy ordered.

ChainRoutes still poisons incomplete submissions and drains the whole context.
ChainCompletion still guards early returns, and DraftGraph::drop still drains
before freeing executables, intermediates, stream, events, and model bindings.
No error-path drain was narrowed to one stream. Events can be recorded again:
each stream wait captures the latest record at submission, and production reuse
follows the blocking chain read.

The host cursor is the authority after acceptance/rewind. There is no equivalent
persistent device cursor to copy from, so the 8-byte H2D position upload stays.
It may itself stage or block; this change does not claim a completely asynchronous
round. The ready event is deliberately recorded after that upload.

The two removed explicit waits are cuCtxSynchronize at begin_round and
cuStreamSynchronize at finish_round. Counting the required chain D2H completion,
the graph round has three host completion boundaries before and one after.
The H2D upload remains one potentially blocking transfer in both versions.
Unchanged eager-seed internals and error/request-teardown drains are excluded.

## Reference and rejected alternative

N:models/qwen3_5/program/graphs.cpp:517-534 prepares persistent graph families;
N:models/qwen3_5/program/decode.cpp:498-513 submits forward and finish before its
single result wait at :520. This change follows that dependency ordering across
our two streams rather than introducing an extra device-wide barrier. Moving
everything to the legacy stream would need a separate capture stream because
CUDA cannot capture the legacy stream, broadening the stream ownership contract.

cuEventRecord already exists in the driver. Only cuStreamWaitEvent is newly
resolved, when the opt-in LegacyOrdering owner is constructed. Default-off
driver loading does not acquire a new mandatory symbol.

## Verification and limitations

The existing mtp-draft-graph-check is unchanged: eight rounds, count four,
bit-exact proposal IDs and hidden bytes against Model::forward_chained, with
all_passed JSON and nonzero exit on failure. Its graph_seconds field now ends
at dependency submission rather than a completed replay; it is not a comparable
GPU latency measurement. The report already declares timing_claim=false.

GPU execution, CUDA sanitizers, and paired BF16 512/8K qwen-model-bench timing
must run on Carrack. This Mac has no CUDA GPU, and this lane has no SSH access.
Miri cannot execute the CUDA driver FFI. Local check receipts are in the lane
handoff; no speedup or GPU correctness pass is claimed here.
