# NInfer parity adapter extension N2 (2026-11-07)

**DEVELOPMENT-ONLY parity harness tooling (user-approved 2026-11-07). Not product code; remove before shipping/packaging.** This covers the N2 flags in
`evidence/parity4-20261025/ninfer-adapter/ninfer_parity_adapter.cpp` and this note. Delete both, or at least the N2 flags, before any shipping or packaging step. The adapter is not part of any build target.

Reference: NInfer `2c94555b8a74c3feff25df8a50b767c22961e559`. Public headers are under `include/ninfer/`. Citations below are `file:line` in that tree.

## Compatibility

Every N2 flag is optional and off by default. When no N2 flag is passed:

- The report keeps the same keys and values as before, including `options.cuda_graph: true` and `options.max_concurrency: 1`.
- Requests use the same `SamplingOverrides`: temperature and seed only.
- Scheduling observations keep the same five fields.
- `--clock-lead-us` and its constraints are unchanged.

When any N2 flag is passed, the report gains an `n2` object and the effective values in `options.cuda_graph` and `options.max_concurrency`.

## Status

- **Local check:** `clang++ -std=c++20 -fsyntax-only -Wall -Wextra` against the pinned headers plus nlohmann/json 3.11.3 passes with no diagnostics on macOS.
- **GPU smoke (2026-11-07, Carrack RTX 5090):** built against NInfer 2c94555b and run in roots `ninfer-adapter-n2-smoke-galaxy-20261107-v1/v2`. All N2 flags were exercised: the default report is unchanged; graph-off works; fail-at capacity works; snapshots work; concurrency 4 works; sampling overrides (top_k 20, top_p 0.9) are echoed back.
- **N3 extension (2026-11-08):** `ninfer_parity_adapter_n3.inc` and `_n3_distribution.inc` add `--observe-prefill-schedule`, `--drain-probe`, `--lifetime-probe`, `--retire-prefix-probe` and `--dump-target-distribution`. They read NInfer internals only, and output appears only under `report["n3"]`. Built on Carrack (`BUILD_OK d47833d2`); smoke root `ninfer-adapter-n3-smoke-galaxy-20261108-v1`, all probes rc 0. The C3 raw-assembly commands are in `technique-plans/ninfer-n3-raw-assembly.md`.

## Flags

| Flag | API (file:line) | Report keys | Serves |
|---|---|---|---|
| `--cuda-graph true\|false` (default true) | `EngineOptions::use_cuda_graph` types.h:168 | `options.cuda_graph`, `n2.cuda_graph` | graph-device-control/graph-eager; context-cache-ownership/replay-ownership (identical IDs graph vs eager, plus existing `engine_timing.decode_rounds`) |
| `--fail-at none\|capacity` (default none) | `Engine::prepare_tokens` engine.h:74, `Engine::submit` engine.h:94-98, `RequestError::kind()` types.h:552-559, `RequestErrorKind` types.h:530-548 | `failure_probe.{mode, prompt_tokens, max_context, rejected, request_error, error_kind, error_kind_value, error_message, error_stage, next_request_succeeded, next_request, next_request_error}` | gdn-recurrence-recovery/failure-cleanup; session-initialization-reuse/failure-cleanup |
| `--max-concurrency N` (1..32; requires `--sequence`) | `EngineOptions::max_concurrency` types.h:155; submit-all then wait-each-in-order (engine.h:88-98) | `options.max_concurrency`, `n2.concurrent_sequence`; per request `scheduling_observations[]` also gains `route, engine_request_id, preemption_index, global_{prefill,decode,replayed}_tokens, request_replayed_tokens` (types.h:685-698); existing `first_token_observation.queue_wait_seconds` and `engine_timing.queue_wait_seconds` | scheduler-executor/fairness; scheduler-executor/admission (`--max-concurrency 1`: second request `queue_wait_seconds > 0`) |
| `--snapshots true\|false` (default false) | `Engine::snapshot()` engine.h:107; `EngineSnapshot` observability/snapshot.h:187-194; `RuntimeStats` snapshot.h:38-94; `ContextPoolUsage` observability/resources.h:149-167; `ContextKvPoolUsage` observability/execution.h:196-201 | `snapshots[]` = `{label, stamp_sequence, sampled_ns, runtime{...}}` | context-cache-ownership/lifetime; replay-ownership; prefix-reuse/eviction; supporting evidence for fairness/admission |
| `--host-cache-bytes N` | `ContextCacheOptions::host_capacity_bytes` types.h:112-120; resolved value via `Engine::options()` engine.h:104 (types.h:119) | `n2.host_cache_bytes`, `n2.resolved_host_cache_bytes` | prefix-reuse/eviction (small budget; observe `reused_prompt_tokens` per request plus `checkpoint_selections` / `pressure_spill_pages` deltas) |
| `--top-k --top-p --min-p --presence-penalty --frequency-penalty` | `SamplingOverrides` types.h:201-209; `GenerationHandle::resolved_sampling()` engine.h:47 -> `ResolvedSamplingParameters` types.h:212-220 | `n2.sampling_overrides`; per request `resolved_sampling{temperature, top_k, top_p, min_p, presence_penalty, frequency_penalty, seed}` | sampling/seeded-filtering-penalties (greedy + penalties) |

`--fail-at capacity` builds a prompt of `max_context + 1` tokens by cycling `ids`. It submits that prompt with the run's output count and prefix reuse off. It catches `RequestError` and records the stage that threw (`prepare` / `submit` / `wait`). It then runs one normal request with the run's configuration.

- If the engine does not throw (for example it finishes with `ContextCapacity`), `rejected:false` is recorded with `finish_reason` and `generated_count`.
- A non-`RequestError` exception is recorded with `error_kind: "non-RequestError"`.

### Snapshot labels

- Always: `before_warmup`, `after_warmup`, `final`.
- Single-prompt mode: `after_repetition_<i>`.
- Serial sequence mode: `repetition_<i>_after_request_<k>`.
- Concurrent sequence mode: `repetition_<i>_all_submitted`, then `repetition_<i>_after_wait_<k>`.
- With `--fail-at`: `before_failure_probe`, `after_failure_probe`.
- With `--sequence`: `after_cancellation`.

### Snapshot `runtime` keys

- **Totals:** `prompt_tokens`, `generated_tokens`, `computed_prefill_tokens`, `committed_decode_tokens`, `decode_rounds`.
- **Request gauges:** `running_requests`, `prefilling_requests`, `decode_ready_requests`, `waiting_requests`, `paused_requests`, `replaying_requests`, `materializing_requests`, `capture_pending_requests`, `terminal_pending_requests`.
- **Preemption and replay:** `preemptions`, `snapshot_restores`, `replay_restores`, `replayed_tokens`.
- **Prefix selection:** `root_selections`, `checkpoint_selections`, `reused_prompt_tokens`, `last_selected_frontier_tokens`.
- **State and memory:** `state_moves`, `state_forks`, `state_restores`, `state_objects`, `history_objects`, `pressure_spill_pages`, `partial_tail_cow_pages`.
- **`kv_pools[]`:** `id`, `label`, `occupied_page_groups`.
- **`context_pools[]`:** `rank`, `domain`, `capacity_bytes`, `block_bytes`, `live_bytes`, `reserved_bytes`, `pending_retirement_bytes`, `peak_occupied_bytes`.

## Checks still blocked or partial after N2

- **scheduler-executor/fairness (partial):** concurrent submission now exists. However, `GenerationSchedulingTransition` (types.h:669-678) has only pause, restore, replay, recovery and terminal transitions, with no prefill-chunk transition. The planned `/derived/prefill_rotation` owner order cannot be read straight from the observer. It must be derived from the `global_prefill_tokens` / `request_prefill_tokens` counters at each observation, or from snapshot deltas, and only if pauses occur. If no pause happens, rotation is not observable through the public API.
- **scheduler-executor/drain (blocked):** N2 adds no "destroy the Engine with a request in flight" probe. `~Engine()` (engine.h:62) offers no observable drain result beyond process exit. The existing cancellation probe plus the `after_cancellation` / `final` snapshots (`running_requests`, `terminal_pending_requests` == 0) is the closest public witness. Whether that counts as drain is the lead's call.
- **context-cache-ownership/lifetime (partial):** `snapshot()` needs a live Engine, so there is no reading after Engine destruction. The `final` snapshot is the last observation before teardown (`state_objects`, `context_pools[].live_bytes`). Note that `history_objects` legitimately stays nonzero while prefix history is retained.
- **prefix-reuse/in-flight-retirement (blocked):** there is no public API to retire a cache entry. The prefix index is internal, so `--retire-prefix-during` was not implemented.
- **sampling/target-distribution, N5 (blocked):** no public header exposes the full target probability distribution.
  - `Engine::score_tokens` (engine.h:80-82) returns log p only for the given tokens.
  - `ops::target_logprobs` / `vocabulary_logprob_stats` (ops/target_logprobs.h) return the target log-prob or the (max, sum-exp, target) statistics.
  - `ops::sample` (ops/sampling.h) writes only selected token IDs. Its post-filter support and probabilities are internal.
  - The op headers also include `core/device.h`, `core/arena.h` and `core/tensor.h`, which are not in the public `include/ninfer` tree.
  - Only a sampled-ID histogram over many seeds could approximate the distribution, and that is not the predeclared check.

## Compile risks for the lead

- `std::optional<std::size_t>` from `--host-cache-bytes` relies on a 64-bit `size_t`.
- `json` serialization assumptions:
  - `ContextKvPoolUsage::id` is `uint16_t` and `label` is `std::string`.
  - `ResolvedSamplingParameters::seed` is `uint64_t`.
  - `kv_pools` / `context_pools` are `std::vector`.
  - All of these serialize with nlohmann 3.11.3 locally; an older nlohmann on Carrack is unlikely to differ.
- `GenerationHandle` is held in a heap-owned `PendingRequest`. Observer lambdas capture a raw pointer to it; this is stable because the `unique_ptr` is never moved out before `wait()`.
- In concurrent mode the engine must accept up to 32 pending submits. `EngineOptions::max_pending_requests` defaults to 16 (types.h:156) and is not raised. A `--sequence` with more than 16 prompts plus `max_concurrency` could raise `Overloaded` at submit. Keep concurrent sequences at 16 or fewer prompts.
