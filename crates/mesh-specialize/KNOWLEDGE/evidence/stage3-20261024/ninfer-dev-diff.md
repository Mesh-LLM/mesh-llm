# NInfer 64d10fbf..2c94555b: what changed for Qwen3.8-27B NVFP4 on RTX 5090

124 commits, 616 files. Read with git log/diff on Carrack (~/dev/oss/ninfer-dev-2c94555b).

- Build: 8ed68325 separates RTX 5090 and DGX Spark targets (NINFER_TARGET=rtx5090 default, arch 120a). Binaries move to
  build/<preset>/apps; we built build-dev with the default target (symlink build -> build-dev for the runner).
- CLI/serve (4126ecf4 unified config): --kv-capacity -> --context-capacity, --greedy -> --temperature 0, --default-max-tokens ->
  --max-tokens, --lm-head-draft -> --proposal-head optimized. request_done timings/speculative/result schema unchanged.
- Runtime refactors (71cdd615, 2705a728, 049d5fb4, 1fcc6dc5): unified context/state storage, scheduler and executor split,
  distributed foundations. Serve-mode NVTX changed: no top-level "prefill" or "decode.mtp_round" ranges; one "generate"
  per request with per-layer prefill.* ranges, cuda_graph.launch per round.
- Kernels this model uses: mxfp8_tiled_mma.cuh and the grouped FP8 decode kernels changed only the block-table type
  (int32 page index -> int64 record offset) for the unified pool; schedules, tiles and split rules unchanged. kv_cache write,
  rope rotate, linear split dispatch and bf16 rtx5090 shapes were reorganised; no new fused kernel for this model.
- Everything else (qwen4exp, glm5next, DGX Spark imports, MoE, QSA, vision, KDA) does not apply to Qwen3.8-27B dense.

Measured effect: NInfer dev equals 64d10fbf within about 1% on every matched cell (fastest 32K prefill 2795 vs 2788 ms,
round 16.96 vs 16.87 ms), and its perplexity references are identical to every printed digit (bf16 1.6205715, fp8 1.6208592).
Nothing new in dev needs porting for this model; the gaps are the ones attributed in prefill-attribution.md and
round-attribution.md.
