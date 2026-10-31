# Device-resident proposal handoff (`MESH_SPECIALIZE_DEVICE_PROPOSAL`), 2026-10-31

## Gap

Attribution at e7f863fe14 charged 0.135 ms/round (BF16; 0.134 FP8) to the transition from the
last MTP proposal kernel to the first target verify kernel. NInfer's matching transition costs
0.007 ms/round. Joining the device timeline with CUPTI runtime-API rows of the same trace splits
ours in two:

- **About 0.074 ms/round steady state.** The host blocks on a synchronous `cuMemcpyDtoH_v2` of
  the draft suffix (`resident_native_mtp_forward/device_tokens.rs:157`), uploads 24 B of verify
  ingress (`stream_forward/verify_graph_exec.rs:84`), then calls `cuGraphLaunch` (`:85`, about
  62 us of host API time for the ~710-node verify graph). The GPU idles for all of it. The
  DtoH and HtoD round trip itself is only about 5 us.
- **About 0.06 ms/round is first-use verify graph capture.** There are three per request, at
  2.3-2.9 ms each. This cost is unchanged here and is paid equally by NInfer's adapter run.

## NInfer mechanism

NInfer never brings unconstrained proposals to the host before verify.
`src/models/qwen3_5/program/decode.cpp:104-117` runs the draft and then
`ops::prepare_verify_ids` (`src/ops/sequence/verify.cu:16-35`) builds the verify input IDs on
device. `begin_target` follows without a host wait (`execution.cpp:46-52`). A host copy of the
drafts is made only for constrained rows (`decode.cpp:118-124`).

## Our implementation

With `MESH_SPECIALIZE_DEVICE_PROPOSAL=on`:

1. The draft suffix is enqueued without the blocking readback.
2. The target stream waits on an event recorded after the draft.
3. 4-byte device copies move each proposal ID from the token chain into the persistent verify
   ingress buffer (or into the arena token slot when eager).
4. The verify launch is issued immediately.
5. The host reads the chain while verify runs, then computes acceptance exactly as before.

The captured graph is unchanged, and every pointer is a persistent buffer, so the capture stays
valid. Arithmetic is EXACT: identical IDs, rounds and acceptance are required.

Behaviour differences when on:

- Reported draft time is enqueue time only; verify absorbs the rest. Compare draft plus verify,
  or wall time per round.
- An invalid proposal still fails the round with the `off` error, after verify has been queued
  with a placeholder ID.

## Result

**Promoted as the default (unset = `auto`).** `auto` selects `on` in host-seed device-suffix token
mode, the default and the only mode where it applies, and `off` elsewhere. An explicit `on`
stays strict; `off` is the control.

Carrack GPU0, MTP4, pg19-8k, 256 outputs, capacity 40960, graphs auto, 7 alternating pairs per KV
(`/data/parity4-evidence-20261025/devprop-20261031`):

| KV | IDs, rounds, per-round acceptance | Wall ms/round off -> on (median) | Paired ratio median (range) | Decode tok/s |
|---|---|---|---|---|
| BF16 | identical 7/7 | 17.014 -> 16.986 | 0.9984 (0.9980-0.9987) | 176.32 -> 176.62 |
| FP8 | identical 7/7 | 16.794 -> 16.775 | 0.9987 (0.9985-0.9990; one outlier 1.0732) | 170.60 -> 170.80 |

The FP8 outlier (pair 6, `on`, 18.03 ms/round) put its extra time in verify (+2.4 ms/round) and
teacher (+0.37), which use identical kernels in both arms; draft enqueue was normal. The other 13
pairs moved by -0.017 to -0.034 ms/round. Treat it as external interference in one run, not
candidate behaviour. The median contract is unaffected.

Measured gain: about -0.02 to -0.03 ms/round. That is less than half the -0.065 to -0.07 estimated
from the 62 us `cuGraphLaunch` window. Submission now overlaps the draft, but the verify graph's
first node still waits on the draft-complete event, so only the readback and turnaround is
removed from the critical path.

Safety: compute-sanitizer memcheck and synccheck reported 0 errors with graphs auto and off
(MTP draft graph off). A non-gating synccheck with the MTP draft graph on also reported 0 errors.
Host gates: fmt, 1854 lib tests, clippy `-D warnings`.
