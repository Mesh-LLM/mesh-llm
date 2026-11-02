# Device-resident proposal handoff (`MESH_SPECIALIZE_DEVICE_PROPOSAL=off|on`), 2026-10-30

Base: HEAD `e8d8d08e57`. Patch: `.omo/notes/devprop.patch` (14 files, +595/-29, sha256
`50feb5d9...e4e5`). Class: EXACT candidate, opt-in, default `off`. The helper ran no GPU
work. The CPU gates pass (below). The GPU proof is `devprop-run.sh`, which the parent queues.

## 1. What the 0.135 ms/round gap is

The attribution (`reattr-head-e7f863fe14-20261030/attribution/attribution.md:58`) reports
'Verify input / proposal control -> Target embedding / entry norm: 85 gaps, 0.135368 ms/round'
for BF16 and 89 gaps at 0.134005 ms/round for FP8 (`:393`). NInfer's matching transition costs
0.0066/0.0070 ms/round (`:78`, `:413`). I joined the device timeline with the CUPTI runtime-API
rows of the same `ours/{bf16,fp8}.sqlite`, using `devprop-gap-inventory.py`. The output is in
`devprop-gap-inventory.txt`.

| | BF16 | FP8 |
| --- | --- | --- |
| proposal-token -> verify gaps | 86 | 90 |
| median / p90 gap | 75.9 / 80.5 us | 75.6 / 81.9 us |
| gaps > 1 ms (first-use verify graph capture + instantiate) | 3 (2.3-2.9 ms each) | 3 |
| steady-state sum, gaps < 1 ms | 6.32 ms = 0.074 ms/round | 6.64 ms = 0.075 ms/round |

The attributed 0.135 ms/round therefore splits in two:

- About 0.074 ms/round is steady-state host turnaround.
- About 0.06 ms/round is three first-use captures. Inside the gap, the host runs
  `cuStreamBeginCapture`, records the graph, then calls `cuGraphInstantiateWithFlags`
  (about 1.5 ms) and `cuGraphDestroy`. That cost is per request and per verify row-count
  key, and it is not touched here.

A typical steady-state round, BF16, with times relative to the end of the last `native_mtp_proposal_token`:

```
host  -1934.4 ..   +2.4 us  cuMemcpyDtoH_v2        (blocks through the whole draft)
dev      +0.7 us            DtoH 96 B               (3 suffix slots x 32 B)
host     +3.1 ..   +4.2 us  cuMemcpyHtoDAsync_v2   (24 B verify ingress)
dev      +6.5 us            HtoD 24 B
host     +4.3 ..  +66.0 us  cuGraphLaunch          (~62 us submit of the ~710-node verify graph)
dev     +69.1 us            DtoD 20 B (captured ingress -> arena token slot)
dev     +70.5 us            fp8_embedding_gather   (first target kernel)
```

The DtoH and HtoD round trip takes about 5 us. Most of the gap, about 62 us, is
`cuGraphLaunch` submission latency. It is serialized behind the blocking proposal readback, so
the GPU idles for all of it. Removing the readback alone would save about 5 us. Issuing the verify
launch before the draft finishes hides the whole submission behind draft execution, which
takes about 1.4-2 ms per round.

## 2. Synchronization inventory: last draft proposal kernel -> first verify kernel

Default stack (`HostSeedDeviceSuffix`, `MTP_DRAFT_GRAPH` unset, `VERIFY_GRAPH=auto`,
`MTP_DEVICE_ROUND` off). File:line are at HEAD `e8d8d08e57`, under
`crates/mesh-specialize/src/kernels/cuda/`.

| # | Site | Operation | Blocks host? |
| --- | --- | --- | --- |
| 1 | `stream_forward/speculation/decode.rs:541` -> `decode/suffix.rs:123,32-33` | enqueue seed + recursive draft steps on the legacy stream; each step ends in `native_mtp_proposal_token` (`resident_native_mtp_forward/device_tokens.rs:221`), with no drain | no |
| 1a | with `MTP_DRAFT_GRAPH=on`: `native_draft_graph/mod.rs:117` | synchronous 8-byte positions `upload` (legacy) | yes (small) |
| 1b | `native_draft_graph/mod.rs:118`, `:175` | `cuEventRecord` + `cuStreamWaitEvent` legacy<->graph stream | no |
| 2 | `decode/suffix.rs:95` -> `resident_native_mtp_forward/device_tokens/routing.rs:209` -> `device_tokens.rs:157` -> `driver.rs:572-584` | **synchronous `cuMemcpyDtoH_v2` of (count-1)*32 B: the host waits for the whole draft** | **yes** |
| 3 | `decode/suffix.rs:135`, `decode.rs:563-565` | host cursor rewind, verify input vector `[pending, seed, d2..]` | no |
| 4 | `stream_forward.rs:552-640` (`execute_checked`) | host planning: split/direct plan, FP8 `validate_once` (cached), no device work | no |
| 5 | `stream_forward/verify_graph_exec.rs:131,84` | **`cuMemcpyHtoDAsync_v2` 24-byte ingress (pageable)** | staged |
| 6 | `stream_forward/verify_graph_exec.rs:85` | **`cuGraphLaunch`, about 62 us host API time** | yes (API time) |
| 6' | eager fallback (`VERIFY_GRAPH=off`): `stream_forward.rs:695` | `cuMemcpyHtoDAsync_v2` of rows*4 B into the arena token slot, then about 700 `cuLaunchKernel` | API time |
| 7 | captured node `stream_forward/verify_graph_exec.rs:171` | DtoD ingress -> token slot (device) | no |

After the first verify kernel (outside the gap): `verify_graph_exec.rs:134` stream
synchronize, then the `verify.rs:170` rows*16 B selection DtoH (or `verify_schedule/round_control.rs:231`
16 B control DtoH), and for FP8 the `stream_forward/kv_fp8.rs:280` status DtoH.

## 3. NInfer (`/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, head 2c94555b8a)

The proposal IDs never leave the device on the unconstrained path:

- `src/models/qwen3_5/program/execution.cpp:46-52`: `begin_draft(operation)`, then
  `request_decision`, then `begin_target(operation)`, all in the same stage, with no host wait.
- `src/models/qwen3_5/program/decode.cpp:104-117`: the draft runs (as a graph, `:106`), then
  `ops::prepare_verify_ids(frame.anchors, proposals /* frame.mtp->drafts, device */,
  frame.extents, input.ids, ...)` writes the verify input IDs on device.
- `src/ops/sequence/verify.cu:16-35`: `prepare_verify_inputs_kernel` computes
  `verify_ids[row*T + j] = j == 0 ? anchors[row] : drafts[row*k + j - 1]`. This is the
  `prepare_verify_inputs_kernel` listed in our attribution (`attribution.md:338`, 1 call/round).
  It is launched at `verify.cu:54-67` (`prepare_verify_ids_launch`, positions `nullptr`).
- `decode.cpp:118-124`: a host copy of the drafts is made only when a row is
  `constrained`, as `cudaMemcpyAsync` plus a `drafts_ready` event. `decision.cpp:30` waits on
  that event only for constrained decisions.
- `decode.cpp:135-149`: `begin_target` starts the verify phase graph
  (`graphs->start(GraphPhase::Verify, ...)`) immediately, and the verify graph reads `input.ids`.

So NInfer's draft-to-verify boundary is device-ordered, and the draft-ID host read happens off
the critical path. Its 0.0066 ms/round boundary cost is the launch-to-launch device gap.

## 4. Design (`MESH_SPECIALIZE_DEVICE_PROPOSAL=on`)

The selector is in `src/kernels/device_proposal.rs`: process-fixed, `off` when unset, Unicode
`off|on` only, invalid values cached as errors. It is used only by the native
`HostSeedDeviceSuffix` round when `count >= 2`. Count 1 and diagnostic (boundary-check
verify-diagnostic) rounds keep the `off` path. Any other token mode fails loudly under `on`.

Round under `on` (`stream_forward/speculation/decode/device_proposal.rs:29-73`):

1. `Engines::enqueue_suffix` (`decode/suffix.rs:153-179`) enqueues the same seed and recursive
   draft steps as `propose_suffix` (same `SuffixDraft::start` / `recurse_steps`, same routes),
   publishes draft-graph writes to the legacy stream (`finish_round`), rewinds the draft cursor,
   and returns the hidden scratch rows **without reading the chain**.
2. `TokenChain::id_lanes(count-1)` (`device_tokens.rs:154`) takes the 4-byte target-id lane
   addresses of exactly the produced suffix slots. `validate_read` requires `count-1 == produced`.
3. `StreamForward::forward_verify_device` (`stream_forward/verify_device.rs:159`) runs the normal
   recorded `Head::EveryRow` `execute_checked`, with host inputs `[pending, seed, 0..]`:
   - Graph path (`verify_graph_exec.rs:70-90,141-145`): the HtoD 24-byte ingress upload is
     unchanged. Then `enqueue_device_rows` (`verify_device.rs:134-154`) records an event on the
     legacy stream after the draft, makes the non-blocking target stream wait on it
     (`LegacyOrdering::wait_for_legacy`, the same mechanism the draft graph uses), and
     enqueues one 4-byte `cuMemcpyDtoDAsync` per suffix row from the chain id lane into the
     ingress words `2..rows`. Then it calls `cuGraphLaunch`.
   - Eager path (`stream_forward.rs:699-704`): the same wait and copies target the arena token
     slot after the host token upload.
   - Then `DeviceRows::resolve` runs the deferred `read_chain`. That is the unchanged validated,
     decoded, blocking legacy DtoH, now issued while verify is queued or executing on the
     target stream (`stream_forward.rs:666-669`, `verify_graph_exec.rs:144`). Then the existing
     stream synchronize runs.
   - In the `read` closure (`verify_device.rs:186-211`), the resolved IDs replace the
     placeholders, and acceptance is computed exactly as on the host path: `read_decision`
     with the device round enabled, otherwise `read_selections` plus `longest_accepted_prefix`.
4. Scratch rows drop only after the resolved read has completed the draft. A whole-context
   `ChainCompletion` guard drains on any error first (drop order is documented at
   `device_proposal.rs:50-51`).

Why outputs are EXACT: the verify graph and eager body are unchanged and read the same 4-byte
words. The device copies the same `id` lane that `decode_proposals` checks against the host map
(`device_tokens.rs`, `id == expected`). Acceptance, correction, fold, teacher and accounting
consume the same host vector as `off`. The captured graph is untouched: `ingress`, the token
slot and the chain buffer are persistent request or stream allocations, so pointers are stable
across replays. The event wait and copies are ordinary stream operations issued outside
capture (`LegacyOrdering::validate` rejects capture). The one behavioral difference is on an
error. If a suffix slot is nonfinite or rejected, its placeholder id 0 is already queued into
verify before `resolve` fails the round with the same error as `off`. The forward then fails,
and the cursor transaction stays uncommitted (poisoned), as for any failed forward.

Timing semantics under `on`: `phase.draft` is enqueue time only, and `phase.verify` includes the
remaining draft execution. Compare draft+verify and wall time per round, not the split. The bench
report gains `stream_forward.device_proposal {env, selected, rounds, scope}`.
`devprop-run.sh` asserts `rounds > 0` for `on` and `== 0` for `off`.

## 5. Expected gain

- Steady state: the verify submission (about 62 us) and the 24-byte upload are overlapped with
  draft execution. The boundary becomes event wait + 2-3 x 4-byte DtoD + the captured 20-byte
  DtoD + the first node. Estimate: about 5-8 us vs 75.9 us median. **About -0.065 to -0.07
  ms/round BF16 and FP8 (about 0.4% of 17.3 ms), about +0.6-0.7 tok/s at about 29 tok/s.**
  That closes most of the steady-state part of the 0.135 ms gap and the FP8 +0.097 ms/round
  boundary delta vs NInfer.
- Not addressed: three first-use verify graph captures per request (about 0.06 ms/round
  amortized over 85 rounds). Both arms capture identically.
- The host DtoH is now off the critical path. It finishes when the draft finishes, while verify
  runs (about 15 ms), so it cannot extend the round.
- Risk: under `on` the target stream waits on a legacy event, so verify cannot start before the
  draft completes, the same order as `off`. No GPU result exists yet. The 7 pairs decide.

## 6. Gates (Carrack, nightly-2026-09-25, CUDA 13.4, build lock held)

Tree `RT/helper-devprop` = fresh `git archive` of `e8d8d08e57` + `devprop.patch`. Target dir
`RT/tmp/target-devprop`. Script `.omo/notes/devprop-gates.sh`. Logs are in
`.omo/notes/devprop-gate-logs/` (mirrors `RT/helper-devprop-gates/`).

| Gate | Result |
| --- | --- |
| `just with-lld cargo fmt --all --check` | PASS (`fmt rc=0`) |
| `just with-lld cargo test -p mesh-specialize --lib` | PASS: 1852 passed, 0 failed, 1 ignored. The 5 `fatal_child_entry` panic lines are that pre-existing test's expected child panics (`... ok`) |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS (only pre-existing Cargo manifest warnings) |
| `just with-lld cargo build --release -p xtask` | PASS |
| PTX per `RT/inputs/headbundle2.sh` (sm_120a, build-std core, maxnreg 168/80 rewrites) | PASS |
| Bundle `RT/helper-devprop-gates/{xtask,probes.ptx,SOURCE_REVISION,SHA256SUMS}` | `sha256sum -c` OK; xtask `8c4bb5f0...4ddf`, probes.ptx `5367f1c5...08b4d0` |

New host unit tests (13):
- `device_proposal::tests::*` (3): parse, default off, caching.
- `verify_device::tests::*` (4): row offsets and bounds, placeholder merge, read-once ordering
  (no read before resolve, a second resolve fails), and failed or short reads never resolving.
- `decode::suffix::tests::deferred_suffix_*` (2): deferred enqueue issues start plus count-2
  recursions and never reads; it rejects counts 0, 1 and 5 before any draft operation.

KNOWLEDGE: `kb: none` in this patch. The parent should add
`findings/device-proposal-handoff-20261030.md` with the `devprop-run.sh` result when it integrates.
No PTX site was added, so `asm-inventory.md` is unchanged.

## 7. Parent run

`EVIDENCE_ROOT=/data/parity4-evidence-20261025/devprop-<stamp> bash RT/inputs/devprop-run.sh`
(a copy of `.omo/notes/devprop-run.sh`). It takes a blocking `flock /tmp/mesh-specialize-gpu0.lock`
and its default bundle is `RT/helper-devprop-gates`.

1. compute-sanitizer memcheck and synccheck with `DEVICE_PROPOSAL=on`, on the BF16 MTP4
   2049-token, 16-output boundary case. It runs with graphs `auto` and `off`, with
   `DECODE_GRAPH`/`VERIFY_GRAPH` matching. It needs rc 0, `ERROR SUMMARY: 0` and a passing case.
2. 7 alternating off/on pairs each for BF16 and FP8: MTP4, pg19-8k, 256 outputs, capacity
   40960. It requires identical IDs, rounds and `accepted_per_round` per pair. It reports
   per-run and median `wall_ms_per_round`, `decode_tokens_per_second` and draft+verify
   ms/round (`summary.json`, `medians.txt`).
3. A non-gating synccheck with `MTP_DRAFT_GRAPH=on`, which exercises the graph-stream -> legacy
   -> target event chain.

`bash -n` and shellcheck are clean.
