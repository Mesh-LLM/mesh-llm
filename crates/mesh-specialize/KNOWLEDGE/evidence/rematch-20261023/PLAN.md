# Re-match against NInfer 64d10fbf and prefill attribution (2026-10-23)

## Stage A: matched comparison on today's stack

Same harness, cells, prompts and pair count as `../batched-flags-20261021/matched-64d/`
(runner `../matched-runner-20261017/run-matched.sh`, 7 AB/BA pairs, 256 output tokens, capacity 40960,
NInfer `--prefill-chunk 2048`). Only our side changes.

- Bundle: built from the current integrated HEAD (`6c0632820` code) with `build.sh`.
- `CONFIGS="mtp0-bf16 mtp4-bf16 mtp4-fp8 fastest"`, `INPUTS="pg19-512:512 wiki-2k:2048 pg19-8k:8192 wiki-32k:32767"`.
- `EXPECTED_NINFER_HEAD=64d10fbf9f8e6bfc79ab0570b94674c5b9997929` (the runner's default pin is an older head).
- `NINFER_XTASK` = this bundle's xtask (it only drives NInfer's `specialize baseline` client; the Oct 21 run did the same).
- Our `fastest` env (Oct 21 baseline plus this wave's winners):

      MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_MTP_SESSION_REUSE=on
      MESH_SPECIALIZE_VERIFY_DOWN_ADD=on MESH_SPECIALIZE_VERIFY_FP8_SWIGLU=on
      MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on
      MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on
      MESH_SPECIALIZE_SESSION_ZERO=device

  Our `mtp0-bf16`, `mtp4-bf16` and `mtp4-fp8` cells keep the runner's plain definitions, so they compare
  directly with Oct 21. The `fastest` cells carry the new flags.

Runs inside one GPU0 lock via the runner's lifecycle (stops and restores the two user services).

## Stage B: prefill attribution at 8K and 32K

- Ours: `qwen-model-bench` with `MESH_SPECIALIZE_STREAM_PROFILE=prefill` (per-kernel CUDA-event timing,
  as in the gap-wave `prefill_profile` phase), BF16 and FP8, on the stage-A fastest env with speculation off.
- NInfer: Nsight Systems (`nsys profile --trace=cuda,nvtx`) around `ninfer-serve` with the same server args,
  one request per prompt; NInfer's NVTX `prefill` category bounds the prefill window. Kernel sums come from
  `nsys stats --report cuda_gpu_kern_sum` restricted to that window.
- Both sides use the same frozen prompts (`pg19-8k`, `wiki-32k`).
- Output: a side-by-side table of kernel families (attention, NVFP4 MLP, FP8 GEMM, GDN, norms and elementwise,
  other) with milliseconds per engine and the delta.
