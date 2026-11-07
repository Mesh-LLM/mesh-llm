# Declared parity opt-in flags, 2026-11-07

Status: **UNMEASURED**. This finding records harness plumbing only. It was built
and unit-tested on macOS with no GPU, and nothing here claims a speedup.

## Policy (user decision)

The C2 parity run measures **"Defaults + opt-ins"**. Our side runs with the two
qualified, default-off, committed flags `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on`
and `MESH_SPECIALIZE_FP8_PREFILL_BOUNDS=on`. Both are token-identical and
sanitizer-clean. `speculative_identity` stays `"quality"`.

The claim has to be honest about this. The flags are declared in the manifest,
enforced on every ours job, and visible in what our raw reports and quality rows
record. Nothing injects them silently.

## Mechanism

- **Manifest.** `ours_opt_in_env: [[KEY, VALUE], ...]`. Absent or empty means
  the run measures defaults. An empty list is not serialized, so existing
  manifests stay valid and byte-identical. `validate::manifest` accepts only
  distinct `MESH_SPECIALIZE_*` keys with non-empty values. It rejects any key
  the harness already sets (`model::HARNESS_ENV`: EXECUTION, STREAM_MAX_ROWS,
  BENCH_TIMING, SPECULATION, KV_DTYPE, DECODE_GRAPH, VERIFY_GRAPH,
  CANONICAL_TARGET, BENCH_CLOCK_LEAD_US).
- **Admission** (`execute/admission.rs` `opt_in_env`). Every ours job's set of
  non-harness `MESH_SPECIALIZE_*` pairs must equal the declared set exactly, so
  a missing pair, a wrong value, or an extra undeclared flag is rejected. NInfer
  jobs may carry none of the declared keys.
- **Raw report** (`xtask specialize qwen-model-bench`, `model_bench.rs`). The
  report records `benchmark_opt_ins` as the map of every set `MESH_SPECIALIZE_*`
  key that is neither a recorded `benchmark_selectors` key nor a harness key.
  The key is omitted when the map is empty, so default raw.json is unchanged.
  `raw.rs` rejects the process, and therefore both its warmup and measured
  receipts, when this map differs from the manifest declaration. The
  `mesh-specialize` crate was not changed.
- **Quality rows.** `QualityRow.opt_in_env` (same `[[KEY, VALUE]]` shape, omitted
  when empty) must equal the manifest's `ours_opt_in_env` as a set with no
  duplicates. This applies to every row: NLL, generation, task, operator, state
  and sanitizer. A row produced without the flags therefore cannot validate
  against an opt-in manifest.

## Re-scoring requirement

Re-score the NLL and generation rows, and regenerate the task, state and
sanitizer rows, with both flags set in the scoring process environment. Each
row must carry
`"opt_in_env": [["MESH_SPECIALIZE_FP8_PREFILL_TRIPLE","on"],["MESH_SPECIALIZE_FP8_PREFILL_BOUNDS","on"]]`.
Rows scored under defaults remain valid only for a manifest that declares no
opt-ins.
