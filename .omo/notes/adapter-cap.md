# NInfer parity adapter: explicit Context capacity for 40960 tokens

Pinned NInfer: `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b` at `2c94555b8a74c3feff25df8a50b767c22961e559` (read only, not modified).
Local base: HEAD `e7f863fe144c9a8e1fdb0fb124755c45efa0beda` plus `.omo/notes/adapter-cap.patch`.

## Problem

The adapter set `EngineOptions::max_context` (a per-request token ceiling, `include/ninfer/types.h:153`) and never set `EngineOptions::context_capacity` (`types.h:154`). The default policy is `ContextCapacityPolicy::automatic()` (`types.h:41-55`) with 1 GiB headroom (`kDefaultContextHeadroomBytes`, `types.h:39`). In automatic mode, `resolve_group_context_capacity` grows the device Context pool to the largest block count that fits the free memory, minus the fixed reservation and headroom (`src/runtime/engine/context_capacity.cpp:158-188`). On the 5090 that fills the card: ~30.7 GB peak, against our ~24-25 GB at 40960 tokens.

## API facts (pinned checkout, file:line)

- `ContextCapacityPolicy::explicit_capacity(bytes)` sets `mode=Explicit`, `explicit_bytes=bytes`, and headroom 0 (`include/ninfer/types.h:46-49`). The unit is bytes, which matches `reference-contract.json:29`.
- Explicit validation: `selected = policy.explicit_bytes` must satisfy `minimum <= selected <= usable`, otherwise startup throws (`context_capacity.cpp:143-149`). Explicit mode never grows the pool; the growth loop runs only when `mode == Automatic` (`:158`).
- `minimum` is the largest `geometry.required_bytes(set.records)` over the plan's startup working sets (`context_capacity.cpp:22-30`). `required_bytes` is the sum over record classes of `ceil(count / records_per_block)` blocks, times `block_bytes` (`src/core/context_pool.cpp:71-77`). The result is a whole number of blocks.
- Qwen3.5 / Qwen3.8 working sets (`src/models/qwen3_5/program/planning/startup.cpp:643-673`), with `transition = 1` under MTP and `page_count(t) = ceil(t / 64)` (`:50-53`, `kPagedKVPageSize = 64` at `src/core/paged_kv_geometry.h:11`):
  - "maximum context": `1+transition` state records and `page_count(max_context)+transition` main and backend KV pages (`:660-662`).
  - "concurrent requests": `max_concurrency * short_pages` with `short_tokens = min(max_context, prefill_chunk + draft + 1)` (`:664-668`).
  - "checkpoint handover", if the context cache is enabled: `maximum_pages + max_concurrency` (`:669-672`).
- Public read-back after startup: `Engine::startup_report().ranks[i]` is a `RankMemoryBudget` with `context_capacity_bytes` (selected) and `minimum_context_capacity_bytes` (`include/ninfer/observability/resources.h:122-135`). Both are filled from the resolution (`src/runtime/engine/startup.inl:318-331`, `.device_bytes = owner.selected` and `.minimum_device_bytes = owner.minimum` at `context_capacity.cpp:201-203`). `Engine::description().context_pools[*].block_bytes` gives the pool block size (`resources.h:139-145`, `snapshot.h:150`, filled at `src/runtime/engine/engine.cpp:203-206`).
- The public API exposes no pre-startup geometry query. `ContextCapacityPlan`, `describe_context_pool`, and `minimum_capacity()` are internal (`src/runtime/contract/resources.h:140-151`). The minimum is therefore only readable from a constructed Engine, which is why resolution takes two phases.

## How the old `--kv-capacity N` translated

Before `2705a728 refactor(context): unify state and kv storage`, policies were in tokens: `KvCapacityPolicy::explicit_capacity(tokens)`. The selected KV extent was `primary_page_groups = 1 + (explicit_tokens - 1) / page_tokens` (64-token pages), and validation required `explicit_tokens >= max_context` (`git show 2705a728^:src/runtime/engine/context_capacity.cpp:108-112`, `2705a728^:src/models/qwen3_5/program/planning/startup.cpp:570-579`). In explicit mode the old resolver also did not grow pages (`2705a728^:context_capacity.cpp:148`). The server's `kv_follows_context` default set `kv_capacity = explicit_capacity(max_context)` (`git show 2705a728 -- src/product/config/options.cpp`, removed lines). So `--kv-capacity 40960` meant exactly `ceil(40960/64) = 640` KV pages, the same page count as `page_count(max_context)` in today's "maximum context" working set. After 2705a728 the CLI flag is `--context-capacity SIZE|auto` in bytes (`src/product/config/schema.cpp:22`, `options.cpp:381-385`). No token-to-bytes helper remains; the bytes come from the native pool geometry.

## Chosen byte rule and why it equals 40960 tokens

`explicit_bytes = minimum_context_capacity_bytes` that NInfer itself resolves for this exact `EngineOptions` (`max_context = 40960`, `max_concurrency = 1`, the cell's `prefill_chunk`, KV storage, and MTP depth). It is the largest startup working set. For `max_concurrency = 1` with `prefill_chunk + draft + 1 <= 40960`, that is "maximum context" or "checkpoint handover": the 640 pages `page_count(40960)` plus the MTP transition page, the `max_concurrency` checkpoint page, and their state records, rounded up to whole pool blocks. That is the smallest pool NInfer accepts for a 40960-token request (`selected < minimum` throws), and it holds exactly one request at the full 40960-token ceiling. This is the byte-domain equivalent of the old `kv_follows_context` / `--kv-capacity 40960` (640 pages, no growth). The extra transition/checkpoint records are NInfer's own required working set, so no smaller explicit value is legal. Our engine likewise sizes for `--capacity 40960` with a single request.

## Implementation (adapter)

`probe_context_capacity()` forks a child. The child constructs an Engine with the unchanged automatic options, reads `startup_report().ranks[0].minimum_context_capacity_bytes`, `context_capacity_bytes` (the automatic size, kept for the record), and the device pool `block_bytes`, writes them over a pipe, destroys the Engine, and `_exit`s. The parent checks the child's exit status, that the read was complete, and that the minimum is a positive multiple of the block size. The parent then sets `options.context_capacity = ContextCapacityPolicy::explicit_capacity(minimum)`, constructs the measured Engine, and fails unless `context_capacity_bytes == minimum_context_capacity_bytes == explicit_bytes`. Running the probe in a child keeps the automatic fill-the-card allocation out of the measured PID's NVML high-water mark, and its device memory is freed before the measured engine starts.

New report object `context_capacity`:
`{mode:"explicit", tokens:<max_context>, rule, explicit_bytes, resolved_bytes, minimum_bytes, block_bytes, runtime_reservation_bytes, probe_automatic_bytes, probe_process_id}`.

## Collector (xtask)

`tools/xtask/src/specialize/parity_contract/ninfer.rs`: `AdapterReport.context_capacity` is required, so old-format reports without it are rejected at deserialization. `check_report` requires `mode == "explicit"`, `tokens == cell.resolved.capacity` (40960), `resolved_bytes == minimum_bytes == explicit_bytes > 0`, and `explicit_bytes` to be a whole number of `block_bytes`. Unit test `context_capacity_must_be_explicit_native_minimum_for_cell_capacity` (`ninfer_tests.rs`) accepts a valid report against the real fixture cell and rejects automatic mode, wrong tokens, resolved != explicit, minimum != explicit, and non-block-aligned bytes.

The adapter build-receipt hash changes. A manifest that pins `builds.ninfer.build_receipt_sha256` must be regenerated against `RT/helper-adapter-cap/SHA256SUMS` before `parity-bench-ninfer` accepts the new binary (`ninfer_bench.rs:113-119`).

## Build and gates

See `adapter-cap-gate-logs/` (copied from Carrack `RT/tmp/adapter-cap-logs/`). Script: `adapter-cap-gates.sh`. Fresh `git archive HEAD` in `RT/helper-adapter-cap-src`, patch applied, under `flock /tmp/mesh-specialize-build.lock`. Adapter output: `RT/helper-adapter-cap/`.

Results (run 2, Carrack 2026-10-30, base HEAD e7f863fe14 + patch, exit 0, `done.log` = `ADAPTER_CAP_GATES_OK`):
- Adapter build: `NINFER_ADAPTER_BUILD_OK b02e7e894f976bc515a61a1e1529e54d7cb38aeaa98abb602d2c5fb2eaf0db77`. Receipt is in `adapter-cap-gate-logs/adapter-SHA256SUMS` (source sha `af2cf14c...`). The pinned checkout was verified clean before and after by build-adapter.sh.
- `cargo fmt --all --check`: empty output (`fmt.log`, 0 bytes).
- `just with-lld cargo test -p xtask`: `229 passed; 0 failed; 1 ignored`, including `context_capacity_must_be_explicit_native_minimum_for_cell_capacity ... ok`.
- `just with-lld cargo clippy -p xtask --all-targets -- -D warnings`: Finished. The remaining `warning:` lines are pre-existing Cargo manifest warnings, not lints.
- Run 1 failed clippy `manual_is_multiple_of` on `explicit_bytes % block_bytes == 0`. Fixed with `is_multiple_of`. Run 1 logs are kept on Carrack at `RT/tmp/adapter-cap-logs-run1-clippy-failed/`.

## GPU A/B (parent to queue)

`EVIDENCE_ROOT=/data/parity4-evidence-20261025/<dir> bash .omo/notes/adapter-cap-run.sh` (copy it to Carrack first). It takes `flock /tmp/mesh-specialize-gpu0.lock` (blocking), runs old vs new adapter BF16 MTP4 8192 input 256 outputs, samples NVML per-PID every ~10 ms, and prints `ADAPTER_CAP <arm> main_peak_mib`, probe PID peak, speed lines, the resolved capacity, and `ADAPTER_CAP_IDS_IDENTICAL True|False`. Not run here: GPU0 is off limits to this helper.

Expectations, not measured: the new main-PID peak should be close to the old `--kv-capacity 40960` server figure (~23.2-23.9 GB). Generated IDs should be identical, because capacity changes only pool size, not the kernels or the schedule for a single request.
