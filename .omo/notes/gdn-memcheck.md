# Memcheck-only Run/Skip state mismatch in qwen-prefill-boundary-check

Scope: root-cause analysis, code reading plus offline analysis of the retained dumps. No GPU
job was run by the helper. Tree: 577b99011e. The failing bundle is RT/helper-pattn-auto-gates
(a774762e87 + prefill-attn-auto.patch).

## Verdict

- **Code reading rules out all four hypotheses.** None of (a) uninitialized/stale read,
  (b) missing stream/event dependency, (c) atomics or split-order nondeterminism, or
  (d) an unsynchronized comparison holds in the code paths these failures exercise.
- **The dumps show a transient, localized numeric perturbation.** It is not a structural Run
  vs Skip difference. It lands in a different kernel class and layer on every failure. It can
  hit Run, Skip or both within one process. The side it spares matches a non-memcheck
  reference bit for bit.
- **It is not GDN-specific and not an FP8 encode or rounding problem.**
- **No fix patch is delivered.** No code defect was identified to fix. A speculative change
  could not be shown to be exact or effective.
- **The leading open hypothesis** is that a timing- or clock-sensitive transient fault hits
  uninstrumented kernels that run at native speed between the sanitizer's host-serialized
  launches. It could be a hardware or boost-transient effect, or an intra-kernel async-proxy
  (TMA/mbarrier/cp.async) ordering bug that racecheck cannot see. `gdn-memcheck-repro.sh`
  separates these.

## Evidence (all from retained receipts; scripts and outputs under `.omo/notes/gdn-memcheck*`)

Tools: `gdn-memcheck-cmp.py` compares region digests per boundary. `gdn-memcheck-bytes.py`
does an f32 per-head diff of recurrent state. `gdn-memcheck-rows.py` finds the differing FP8
K/V token rows. The repro script embeds the classifier that compares each side against a
reference. Outputs: `gdn-memcheck/run-skip-regions.txt`, `gdnmc-bytes.out`,
`gdnmc-rows.out`, `l07-k-only.txt`, `classify-existing.txt`, `attention-layer-entries.txt`.

1. **Upstream is bit-equal, downstream diverges.** In every failure, all regions before the
   first differing region are bit-equal. Everything after it differs through the residual
   stream (e.g. disc-off-0 b0: first `layers.13.gdn.recurrent`, then 127 regions). The token
   IDs are identical in all 7 failures (`ordinary/speculative ids equal: True`).
2. **The magnitude is tiny and the extent partial.** GDN recurrent state: 17–31 of 48 heads
   differ, max |diff| 6.6e-5 .. 4.2e-4, with no NaN (`gdnmc-bytes.out`). FP8 K/V:
   - disc-auto-1 L07: only **K**, only **kv head 1**, only **rows 307 and 309**. V, V scale and
     the previous layers are equal (`l07-k-only.txt`).
   - disc-off-2 L35: K and V rows **944..959**, exactly one 16-row block. Rows after 959 in
     L35 are equal (`gdnmc-rows.out`).
3. **The "±1 FP8 code" difference is upstream of the encoder.** The per-row FP16 `k_scale`
   itself differs (L07 row 307 head 1: 0.008026 vs 0.008102), and the scale is computed from
   the row's BF16 absmax. So the BF16 K row that reached `kv_fp8_encode` already differed: the
   encode is deterministic given its input. The ±1 codes come from re-quantizing a slightly
   different row, not from an encode reduction order.
4. **Which side is wrong varies.** Classification against `model-fp8-synccheck` (same case,
   passed; racecheck receipt also identical), from `classify-existing.txt`:

   | trial | run deviates | skip deviates |
   | --- | --- | --- |
   | disc-off-0 | no | yes (b0 L13) |
   | disc-auto-0 | yes (b1 L13) | no |
   | disc-auto-1 | yes (b0 L50) | yes (b0 L07) |
   | disc-off-1 | yes (b0 L10) | yes (b0 L05) |
   | disc-off-2 | yes (b1 L15) | yes (b0 L35) |
   | disc-auto-2 | no | yes (b1 L56) |
   | pattn model-fp8-memcheck | yes (b0 L49) | no |

   Two independent deviations in one process (auto-1, off-1, off-2) rule out anything
   Run/Skip-specific: the chunk-head policy, the head launch, the skip-side state handling,
   or comparison order. Each execution of the same body has an independent chance of a
   perturbation. The deviation sometimes starts in chunk 1 (b1) with b0 clean.
5. **It is a per-execution transient, not a deterministic consequence of memcheck.** The
   2026-10-30 BF16 2049-token repro gave 12/12 clean memcheck trials with identical digests
   (gdn-glitch-repro-20261030/summary.txt). That included unfiltered memcheck, which
   instruments every kernel. The FP8 4097-token case failed 7/7 with memcheck filtered to the
   two prompt-attention kernels (6/6 gdn-disc, 1/1 pattn-san). The same case passed under
   filtered synccheck and racecheck.

## Hypotheses, by code reading

- **(a) Uninitialized or stale read: not supported.**
  - The session arena is poisoned to 0xa5 before initialization
    (`prefill_boundary_check/prefill.rs:72`, `resident_state.rs:84-92`). A read of
    never-written state would show 0xa5-derived garbage, not 1e-4 perturbations.
  - Every GDN chunk workspace slot is fully written by prepare before recurrence reads it.
    The control padding is zeroed (`kernels/nvptx/gdn_chunked_ninfer/prepare.rs:177-179`,
    `:258-271`). Out-of-range V rows use zero-fill cp.async
    (`gdn_chunked_ninfer/recurrence.rs:68-79`).
  - The split-K partial workspace is reused across launches without zeroing
    (`src/kernels/cuda/stream_forward/fp8_gemm_tail.rs:74-83`). But every partial CTA writes
    its full 128x256 tile, padded rows included (`kernels/nvptx/fp8_gemm_tail_producer.rs:167-182`),
    before the stream-ordered reduce reads it. So the reuse is safe.
  - The only uninitialized accesses initcheck ever found (26) are host `cuMemcpyDtoH` reads
    of token-chain padding in MTP decode (notepad 06:55). They come after prefill and do not
    feed state.
  - Not yet measured for the FP8 case: initcheck. The repro script runs it once.
- **(b) Missing stream/event dependency: not supported.**
  - The whole prefill body is eager on one non-blocking stream
    (`driver_graph.rs:194`, `CU_STREAM_NON_BLOCKING`). It is issued in order through
    `Enqueue::launch_shared` (`stream_forward/ops.rs:160`), so consecutive kernels cannot
    overlap.
  - PDL applies only inside `pdl_verify_scope` (`stream_forward.rs:502`, verify forwards).
    Otherwise it applies only while the stream is capturing (`driver_graph.rs:701-704`). Eager
    prefill launches therefore carry no programmatic-dependency attribute.
  - The legacy-stream copies (GDN snapshot, FP8 status gather) run only after full
    synchronizes (`gdn_snapshot.rs:8-9`, `kv_fp8.rs:253-280`).
  - The pooled-buffer reuse contract covers only legacy-stream per-op buffers
    (`driver_pool.rs:8-10`). The prefill arena and the TMA maps are persistent.
  - The deviation is also row/tile-local (point 2), not a whole-buffer read-before-write.
- **(c) Atomics or split-reduction order: rejected.**
  - The only `atom.` in the device crate is `row_logprob_topk.rs:99`, which is not in prefill
    (`gdn-memcheck/atomics-grep.txt`).
  - The split-K reduce sums partials in a fixed order (`kernels/nvptx/fp8_gemm_tail.rs:176`).
  - The GDN recurrence is a fixed MMA sequence with no atomics. The FP8 KV scale is a per-row
    in-CTA reduction, and point 3 shows the encode is not where the values diverge.
- **(d) Comparison before sync: rejected.**
  - `CheckContext::observe` runs `stream.drain()` and then `context.synchronize()` before any
    download (`prefill_boundary_check/capture.rs:172-174`). Downloads are synchronous
    `cuMemcpyDtoH_v2` (`driver.rs:576-596`).
  - The state is also persisted to sidecar files. The deviation is visible in those bytes,
    and it propagates consistently through every later boundary, the continuation and the
    draft. A torn read would not propagate.

## What memcheck changes, and the remaining candidates

- **Memcheck already gets a serial stream.** The stream is in-order, so memcheck's
  serialization adds no ordering the program lacks.
- **What memcheck does change.**
  - Every launch is intercepted on the host.
  - Filtered-out kernels run natively, but with host gaps between launches.
  - Allocations are padded and tracked.
  - The GPU sees a bursty idle/boost pattern instead of a saturated queue.
  - The two instrumented kernels run 10–100x slower.
- **Candidates consistent with all of the evidence:**
  1. A timing- or clock-transient fault in a native-speed kernel. The location changes every
     time, both sides of one process can be hit, the perturbation is low-magnitude and
     partial-tile, and there is no NaN. Unfiltered memcheck slows every kernel and was 12/12
     clean on the BF16 case. Filtered memcheck leaves native kernels between long gaps and
     failed 7/7 on FP8. The GPU reported `clocks_event_reasons.active=0x400` (Reliability)
     at the time of reading (`filter-and-clock-context.txt`).
  2. An intra-kernel async-proxy ordering bug that only shows when a kernel starts on an
     idle, freshly-boosted GPU or with cold L2. racecheck checks only generic shared-memory
     hazards. It does not check TMA/mbarrier transaction accounting or async-proxy versus
     generic-proxy shared reuse. The kernels with that pattern in the failing body are
     `fp8_gemm_tail_partial_producer` (producer-warp TMA), `nvfp4_a4_*_tma_ldm`, and the GDN
     recurrence's cp.async double buffer. Those cp.async waits read correctly by inspection
     (`recurrence.rs:226-230`, `:312`).

  The perturbed tensors are the outputs of different kernel classes: the K projection or
  prep, GDN output rows, and GDN state. That points away from a single kernel bug and toward
  candidate 1. It is not proven.

## Repro script: `.omo/notes/gdn-memcheck-repro.sh`

- **Safety rails:** parent-only. Blocking `flock 9` on `/tmp/mesh-specialize-gpu0.lock`,
  requires a new absolute `EVIDENCE_ROOT`, refuses to run without a cgroup MemoryMax,
  verifies the bundle checksums, and unsets all `MESH_SPECIALIZE_*`.
- **Case:** the exact 6/6 case.
- **Arms,** rotated over `REPS` (default 3):

  | arm | configuration |
  | --- | --- |
  | `attn` | the failing filter, positive control |
  | `unrel` | memcheck on `fp8_embedding_gather` only |
  | `nomatch` | memcheck on a non-existent kernel name, so nothing is instrumented |
  | `full` | unfiltered memcheck |
  | `nopool`, `notma`, `noprod` | `attn` plus device pool off, NVFP4 TMA schedules set to cp-async, or FP8 producer mainloop off |
  | `blocking` | `CUDA_LAUNCH_BLOCKING=1`, no sanitizer |
  | `plain` | no sanitizer, no blocking |
  | `attnlgc` | `attn` with SM clocks locked, only if `LOCK_SM_MHZ` is set; uses `sudo -n nvidia-smi -lgc`, resets on exit |
  | `initcheck` | one unfiltered initcheck run |

- **Recording:**
  - Every trial records rc, the sanitizer summary and the error.
  - Each side is classified against the synccheck reference: the deviating region count and
    the first deviating boundary and region.
  - A 250 ms SM clock, power and throttle trace is written to `<trial>.clocks.csv`.
  - The run ends with `GDNMC_ARM <arm> failed=x/y` and then `GDNMC_DONE`.
- **Lint:** `bash -n` and ShellCheck clean (`gdn-memcheck/repro-shellcheck.log`). The
  embedded classifier was exercised on the 9 existing receipts
  (`gdn-memcheck/classify-existing.txt`).
- **Reading the result:**

  | result | meaning |
  | --- | --- |
  | `nomatch`/`unrel` fail | tool attachment is sufficient: candidate 1, or host-gap timing |
  | `blocking` fails | no sanitizer is needed at all |
  | `plain` fails | a production nondeterminism; escalate |
  | `attnlgc` clean while `attn` fails | clock or voltage margin, a hardware explanation |
  | one of `nopool`/`notma`/`noprod` clean | names the implicated subsystem for a targeted fix |
  | `full` clean while `attn` fails | confirms the native-speed-between-gaps condition |

## Fix

None delivered. No hypothesis (a)–(d) holds, so there is no code defect to fix exactly.
Requested gates (fmt, `cargo test -p mesh-specialize --lib`, clippy) were not run because no
patch exists. Next step: run the repro. If an env arm isolates a subsystem, audit that
kernel's async-proxy fences, for example a `fence.proxy.async.shared::cta` before reusing
shared memory that TMA wrote. If only `attnlgc` or the clock trace separates the outcomes,
treat it as hardware margin: qualify sanitizer rows with locked clocks, and record the
limitation instead of changing kernels.
