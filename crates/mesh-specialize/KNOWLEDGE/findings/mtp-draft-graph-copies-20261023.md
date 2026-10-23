# Native draft graph captures recursive copies

F4b revises MESH_SPECIALIZE_MTP_DRAFT_GRAPH=off|on (default off), class EXACT,
at base 1c2821eec. F4's event ordering measured full-request 1.0020x OFF
[1.0017, 1.0023] at BF16 512, MTP4. Removing explicit host syncs did not
remove the roughly 35 us/round regression. This revision is not GPU-qualified.

## Design

The chain allocation and its slot lanes persist for the request; only their
contents change each round. Capture the token, position, recurrent hidden and
proposal-output DtoD copies with the unchanged forward kernels. Cache three
topologies: step zero, step one (for the original diagnostic), and both steps.
Production count four uses the two-step topology and one cuGraphLaunch. Count
three uses step zero; count two has no recursive launch. No graph node update,
new driver symbol, device kernel or assembly site is needed.

This follows the persistent controls and graph families in
N:models/qwen3_5/program/graphs.cpp:212-216,306,517-534 and the forward/finish
submission before one wait in N:models/qwen3_5/program/decode.cpp:498-520.
Our scope remains the recursive draft suffix, not target verify or finish.

One 8-byte positions upload is the entire per-round host control write. The
host cursor remains authoritative after rewind, so replacing it with a device
cursor would require another ownership contract. There are no changing route
addresses to upload. The one seed-hidden DtoD copy remains outside capture:
the eager start owns a transient allocation. Capturing its raw address would
be invalid across rounds. It is copied once into persistent graph storage,
after the existing ready event, rather than paying node updates every round.

One ChainRoutes guard reserves all recursive outputs and one cursor transaction
covers both steps. They publish progress only after a successful graph launch.
A failed capture, binding check or launch poisons the chain and cursor and
drains the whole context. The previous per-step path and its failure behavior
remain for the original diagnostic. Default-off eager sequencing is unchanged.
The cached topology checks every route address before replay, rejecting a
different chain binding. The caller retains the request chain/session through
graph destruction, as it retains model bindings; the graph owns intermediates.
The legacy-stream finish event plus blocking chain D2H remains the completion
boundary. Error and teardown drains remain whole-context drains.

## Submission counts

Steady-state count four, excluding eager start, first capture, teardown and
context activation push/pop wrappers:

| Driver operation | F4 | F4b |
| --- | ---: | ---: |
| H2D positions | 1 | 1 |
| DtoD seed hidden | 1 | 1 |
| DtoD recursive input/output | 11 | 0 |
| cuGraphLaunch | 2 | 1 |
| cuEventRecord + cuStreamWaitEvent | 4 | 4 |
| Chain D2H read | 1 | 1 |
| Total | 20 | 8 |

The copy/launch portion alone falls from 14 calls to 2. Captured memcpy nodes
still execute on the GPU; this removes host submissions, not transferred bytes.
There remains one blocking result read and one potentially blocking H2D upload.
No latency or throughput improvement is claimed without paired Carrack timing.
Kernel grid/block, shared-memory bytes, arithmetic and register use are unchanged.

## Correctness gates

mtp-draft-graph-check retains its eight count-four rounds, per-step hidden
byte comparisons and exact token comparisons against independent eager
Model::forward_chained. It additionally runs 24 rounds cycling counts 4, 2, 3
on the same graph and chain, checking seed/final hidden bytes, all live draft
K/V bytes, tokens, teacher rewind behavior, exactly one launch for counts 3/4,
zero for count 2, and exactly two production captures. Every comparison is
bit-exact; aggregate all_passed includes both checks. Host progress tests cover
atomic span commit, invalid reservations and poisoning after a failed span.

Local format, host/Linux Clippy, library tests and xtask Clippy receipts belong
in the lane handoff. GPU op check, memcheck/racecheck/synccheck and paired
qwen-model-bench remain for the lead on Carrack; this Mac has no CUDA GPU.
Miri cannot execute CUDA driver FFI. No NVPTX build is needed for this host-only
capture change. Test MTP_SESSION_REUSE=on and off; graph lifetime remains one
request even when its underlying session arena is reused.
