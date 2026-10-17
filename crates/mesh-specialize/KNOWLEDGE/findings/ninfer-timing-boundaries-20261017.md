# NInfer timing boundaries, 2026-10-17

Item 25 source investigation is complete for the pinned Qwen3.5 text path.
Chat Completions already exports continuous generation wall time, and all 245
measured item26-b NInfer trials retained it. Aligned item-25/item-26 qualification
remains blocked. This finding changes no code, baseline, or runner formula.

## Identity and scope

Independently inspected with read-only SSH on `carrack.patio51.com`:
`/home/ndizazzo/dev/oss/ninfer`, pinned and current HEAD
`d44ab58408aa389728cd8b1ee50179527e1f3e0d`.
Local contrast is at mesh HEAD `b5f36c5a4e550a9631a36d3c5071ea69c0d69cf6`; all listed NInfer files match the pinned bytes in the live checkout.
The checkout is not clean: `src/serve/serve_options.h` changes default
`max_concurrency` from 1 to 2; `.omo/` and `tools/convert/qwen3_8_27b/` are untracked.

`build/apps/ninfer-serve` SHA-256 is
`c2c9c7e625270a102c75779fafb7ceb6e11ef493d6b72b152bbd84669ec6050d`,
matching the recorded item26-b binary. Matching HEAD, timer-file bytes, and
executable SHA does not prove that executable was built from this source.

SHA-256 below covers each complete, exact `git show REV:PATH` byte stream,
not reformatted excerpts. Paths are relative to the NInfer checkout.

| Source | SHA-256 |
| --- | --- |
| `src/runtime/engine/engine_core.h` | `825f9dcba98e25c5f2840ab5441991113a212b120468da488e3f0ad7fae93a77` |
| `src/serve/generation_service.cpp` | `fd43825b37e110d78975612f2c90c7133702a6a6acaf09c3a02df4e981fb3a9c` |
| `src/serve/request_log.cpp` | `45ac536b0344affc5b7d78916e14dc93fee8e3f803c018eb3e5dffa62a5eb239` |
| `src/serve/openai_chat_response.cpp` | `3e62ffe7d10f6b3c0198b64486c339c54e6aecef0555053b86f63abb997c4113` |
| `src/models/qwen3_5/execution/text.cpp` | `40a0da0ed0e35299ad3699c21fd3adb65d09c81665c3769e600c5f841dedbea2` |
| `src/models/qwen3_5/program/prefill.cpp` | `6e1998e01eeb14f580c888830b2542281aefe3a3715810deff300b300afffa0f` |
| `src/models/qwen3_5/program/decode.cpp` | `a0c1c4360f50f7c74d70f6845d34647b730541720e0e44be812536e3e82fb41e` |
| `src/models/qwen3_5/program/program_impl.cpp` | `56929f18382b0b120e8976d5c2b835640e22b6e6129818c421746548e2705464` |
| `apps/serve/main.cpp` | `ef861a9b9e0a57acf7ec7b211cfa8315e3eecc54726b7ab813e461dd158672d9` |

## Boundary table

| Quantity | Verified boundary and consequence |
| --- | --- |
| Persistent allocation | `program_impl.cpp:38-89` constructs persistent/workspace arenas and their backing during program startup. `apps/serve/main.cpp:63-90` constructs the service and warms it before serving. These reservations are outside timed requests; request-time KV mapping/materialization can still occur. |
| Prefill | `program/prefill.cpp:206,670,967,1120-1141,1181-1217` accumulates staged host intervals through final token/draft readback and device synchronization, subtracting vision time. It is not just target kernels or a continuous admission-to-token wall interval. |
| MTP prompt work | `execution/text.cpp:1287-1363` runs shifted-prompt draft prefills and initial autoregressive proposals inside target prompt execution. NInfer MTP prefill includes this work; it is not zero-cost or deferred entirely to decode. |
| Decode | `program/decode.cpp:301-377,439-558` adds synchronized ordinary/MTP batch durations. `program/prefill.cpp:799-942` additionally charges speculative commit-tail work. This sum is not continuous first-to-last-token wall time. |
| TTFT | `engine_core.h:678-699,868-870` stamps first committed accepted output, then adds prepare plus submission-to-first-commit elapsed. This is not the first callback, socket write, or first client-visible text delta. |
| Prompt/generation wall | `engine_core.h:834-838` uses admission-to-first-commit and first-to-last-commit respectively when phase observations are enabled. These are distinct from prefill/decode sums. |
| Total | `engine_core.h:874-876` uses prepare plus submission-to-now. Resource finishing at 957-964 and planning/prompt release at 840-842 precede this timestamp, so part of cleanup is inside total. Sequence/lane/budget resets at 877-880 follow it; total does not include all cleanup or HTTP delivery. |
| Service/log export | `generation_service.cpp:427-438` replaces engine prepare with service prepare for TTFT/total and copies phase/wall fields. `request_log.cpp:573-576` exports prepare, ttft, vision, prefill, decode, total; this `request_done.timings_seconds` object lacks `generation_wall_seconds`. |
| Chat Completions export | `openai_chat_response.cpp:64-107,354-382` exports `timings.predicted_ms` as first-to-last-commit wall milliseconds and `predicted_n` as accepted generated tokens. Terminal SSE includes final timings with or without usage; per-token timing is not required. `prompt_ms` starts at admission, after some preallocation, and is not preallocation-inclusive TTFT. |

## Decisive excerpts

Pinned `engine_core.h:685-691,834-838,868-876`, selected lines:

```cpp
const Clock::time_point now = need_now ? Clock::now() : Clock::time_point{};
if (!request->first_token) { request->first_token = now; }
request->last_token = now;
prompt_wall_seconds =
    std::chrono::duration<double>(*request->first_token - *request->admitted_at)
        .count();
generation_wall_seconds =
    std::chrono::duration<double>(*request->last_token - *request->first_token).count();
result.timings.first_token_seconds =
    request->prepare_seconds +
    std::chrono::duration<double>(*request->first_token - request->submitted).count();
result.timings.total_seconds =
    request->prepare_seconds +
    std::chrono::duration<double>(Clock::now() - request->submitted).count();
```

`engine_core.h:1226-1228` calls `record_committed_output` before `append_output`.
`generation_service.cpp:218-224` separately invokes reasoning/content callbacks.
`engine_core.h:957-964` calls `resources_.finish(...)`, assigns its timings, then
calls `complete_success(...)`.

Pinned `generation_service.cpp:427-438`, selected TTFT/total assignments:

```cpp
outcome.metrics.ttft_seconds =
    prepared.prepare_seconds +
    std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
outcome.metrics.total_seconds =
    prepared.prepare_seconds +
    std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
```

Pinned `execution/text.cpp:1339-1354` calls `mtp_prefill_chunk(...)` with
`&draft0`, then loops from `i = 1` to `mtp_proposal_extent_` calling
`mtp_forward_ar_step(...)`. `program/prefill.cpp:1188-1217` ends that phase:

```cpp
device.synchronize();
timing.end_wait();
staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
// Later assignment, after frontier validation:
request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);
```

`program/decode.cpp:356,377,516,558` measures elapsed batch time and adds
`request.timings.decode_seconds += seconds`. The commit tail starts at
`program/prefill.cpp:799`, includes replay-fold/hidden correction and synchronization
at 874-877, freezes `tail_seconds` at 887, then adds it at 942. Subsequent host
ledger/state updates are not inside that tail interval. Do not reconstruct
generation wall from these sums or relabel `total - ttft` as first-to-last wall.

## Existing wall-time export and archived values

`generation_service.cpp:421,434-435` copies generated-token count and both wall
durations. `openai_chat_response.cpp:91-98` passes those fields to the serializer.
Its assignments at 64-68 are:

```cpp
timings.predicted_n                  = generated_tokens;
timings.predicted_ms                 = finite_nonnegative(generation_ms);
const std::uint32_t decode_intervals = generated_tokens > 0 ? generated_tokens - 1 : 0;
```

The serializer computes rates using that token count minus one. Accepted tokens
in one speculative group share a commit timestamp; `predicted_n` counts tokens,
not groups or proposals. `engine_core.h:681-699,1221-1228,1899-1906` records one
timestamp per nonempty accepted group. `prompt_ms` uses admission-to-first-commit
wall time, not accumulated prefill or prepare-plus-submission TTFT.

All 245 measured `item26-b/raw/ninfer-*/trial-*.json` files, excluding warmup,
retain `observation.timings` with `predicted_n=256`. Each matches the final JSON
SSE record's timings. Under the Carrack matrix root named below, examples are:

| Archive path | `predicted_ms` | `predicted_n` |
| --- | --- | --- |
| `item26-b/raw/ninfer-mtp0-bf16-wiki-2k-rep1/trial-wiki-2k-rep1.json` | 3339.531185 | 256 |
| `item26-b/raw/ninfer-mtp4-bf16-story-128-rep1/trial-story-128-rep1.json` | 2118.636485 | 256 |

## Local contrast and collector consequence

Local paths below are under `src/kernels/cuda/` in `mesh-specialize`.
`resident_model_bench.rs:438-447,488-520` allocates/synchronizes the plain session
before sequence wall begins. Sequence wall includes decode setup and host loop,
pauses for memory checkpoints, and ends before graph/session destruction.
Plain decode sums timed intervals; setup has a separate field.

`resident_model_bench/speculation.rs:112-114` surrounds the whole
`speculator.decode(...)` call. `stream_forward/speculation/bench.rs:58-98` runs
prefill/speculation, final context synchronization, checks, and report assembly
before returning. The outer MTP wall therefore includes session allocation and
post-phase cleanup, unlike plain sequence wall. In
`stream_forward/speculation/decode.rs:297-348`, draft prefill and decode have
separate clocks; `base.hidden` cleanup occurs after both phase timers stop.

The historical collector, retained in
`../evidence/matched-runner-20261017/stats.py:156-164,241-249`, charges local draft
prefill to MTP decode via `decode_including_draft_prefill_tokens_per_second`.
NInfer decode excludes initial MTP prompt work because it is charged to prefill.
The collector also aliases local TTFT to target prefill and compares local
sequence wall to NInfer total. Those labels do not establish aligned boundaries.
`stats.py:254-255` already computes the exported wall-time rate as
`info.client_predicted_decode_tok_s = (predicted_n - 1) / (predicted_ms / 1000)`.
Despite its name, this is server committed-output wall time, not client delivery
time. The historical gate still uses accumulated `timings_seconds.decode`.

## Limits and qualification

This inspection read source and existing receipts. It took no new GPU timings or
measurements of allocation duration, startup cost, callback/socket latency, driver
counters, or aligned requests. GPU/toolchain/clocks are not applicable to this
inspection; it makes no new model-speed or memory claim. Export discovery is
complete for this Chat Completions path. Aligned instrumentation and analysis
remain OPEN; the existing export does not resolve the other boundary differences.

Historical evidence remains under Carrack
`/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/`:
`item26-b/manifest.json` and `item26-b-reanalysis-20261017-r1/gate.json`.
The recovered diagnostic matrix is complete at 35 cells, seven pairs per cell,
490 samples, with unchanged verdict FAIL: one PASS and 34 FAIL cells. It is not
qualified. See [the runner audit](../evidence/matched-runner-20261017/AUDIT.md).
Server token-ID proof, aligned TTFT/allocation/wall metrics, total warmup alignment,
quality, peak memory, and source-to-executable build provenance remain unresolved.

Durable rule: preserve phase sums and wall clocks as separate measurements.
Do not close item 25 or qualify item 26 by moving work between phase labels.

## Additive local committed-output measurement

The local implementation adds `repetitions[].committed_output_timing` with
contract `accepted-output-commit-wall-v1`. A stack-only clock retains the first
and last nonempty host commit timestamps, output-token count, and group count.
Wall seconds are null without commits and zero for one commit. Rate is
`(output_tokens - 1) / wall_seconds` only for at least two tokens and positive
wall duration; otherwise it is null. Report assembly never advances the endpoint.

Plain decode stamps immediately before each output push, after the prefill
checkpoint and output-vector allocation for the first token, and after each
successful timed decode thereafter. This continuous interval includes decode
setup, intervening memory sampling, and timestamp overhead. The final post-commit
memory checkpoint is outside its endpoint. Historical clocks still pause for
memory checkpoints, and all historical fields and formulas remain unchanged.

MTP stamps the first singleton after draft initialization/drain and device-round
enablement, immediately before creating the output vector. Each completed round
adds one group immediately before extending the output with the retained IDs,
including EOS but excluding discarded IDs. Terminal seed validation, final drain,
cursor checks, and destruction never advance the endpoint. Successful plain
groups equal output tokens; successful MTP groups equal rounds plus one.
Pending EOS has one output, one group, zero wall seconds, and null rate.

This is host commitment of GPU-resolved IDs, not an all-GPU-complete boundary.
Local fold/teacher work may remain queued at commitment; NInfer commits after
its synchronized commit tail. Completion policies and CUDA calls are unchanged.
The new field is neither TTFT nor an aligned full-request metric. It supplies no
cross-engine speedup claim and changes no collector or historical receipt.

Completed Carrack GPU QA has [106 invocation receipts](../evidence/committed-output-timing-20261017/README.md):
52 successful control/instrumented pairs produced 104 successful reports, and one
invalid-output=1 pair produced two expected invalid-request failures. The bounded
comparisons preserve tokens, cursors, acceptance counters, and PTX. They do not
prove instrumentation overhead, speed, or cross-engine timing alignment. Linux
warning-denied Clippy failed with 13 errors matching the untouched baseline;
the original failure logs and receipts remain intact.

## Read-only reproduction
Run from the NInfer checkout on Carrack; substitute each path in the hash table.
```bash
REV=d44ab58408aa389728cd8b1ee50179527e1f3e0d
GIT_MASTER=1 git show "$REV:src/runtime/engine/engine_core.h" | sha256sum
GIT_MASTER=1 git show "$REV:src/runtime/engine/engine_core.h" | rg -n -C 8 'record_committed_output|generation_wall_seconds|resources_\.finish|total_seconds ='
sha256sum build/apps/ninfer-serve
GIT_MASTER=1 git diff -- src/serve/serve_options.h
```
