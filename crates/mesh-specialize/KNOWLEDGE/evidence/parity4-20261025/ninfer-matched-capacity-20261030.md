# NInfer adapter: matched context capacity, 2026-10-30

Problem: the NInfer parity adapter set only `max_context` (a per-request token ceiling,
`include/ninfer/types.h:153`), so NInfer used `ContextCapacityPolicy::automatic()`
(`types.h:41-55`, 1 GiB headroom `types.h:39`), which grows the context pool to fill free device
memory (`src/runtime/engine/context_capacity.cpp:137-188`). The peak-memory gate
(`tools/xtask/src/specialize/parity_contract/validate.rs:415-427`) then compared our fixed
40960-token capacity against NInfer's fill-the-card reservation.

Fix: the adapter resolves NInfer's native minimum context bytes for the exact options (max_context
40960, concurrency 1, chunk, KV type, MTP depth) by building a throwaway automatic-policy engine in a
forked child and reading `Engine::startup_report().ranks[0]`, then builds the measured engine with
`ContextCapacityPolicy::explicit_capacity(minimum)` and fails unless selected == minimum == explicit.
This equals NInfer's own server behaviour before its commit 2705a728 (`explicit_capacity(max_context)`).
The report gains `context_capacity`; the collector (`parity_contract/ninfer.rs`) rejects reports that
are not explicit, not for the cell capacity, or not block-aligned at the native minimum.

GPU A/B (`/data/parity4-evidence-20261025/adapter-cap-20261030`, BF16 MTP4 8192 input, 256 outputs,
NVML per-process sampling): NInfer peak 30686 MiB (automatic) -> 24372 MiB (explicit 3540948992 B;
the automatic probe would take 10160984064 B). Generated and warmup IDs identical; decode 171.28 vs
171.24 tok/s, 90 rounds both. Our peak at the same capacity is ~24.3-25.1 GB, so memory is roughly at
parity; the earlier "5.6-6.4 GB lower" comparison was a capacity-policy artifact.
