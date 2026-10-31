# Full-coverage racecheck of the boundary case within 48 GB (2026-10-31)

Problem: compute-sanitizer racecheck of `qwen-prefill-boundary-check` (2049 tokens, chunk 2048, 16 outputs,
fresh, depth 4, graphs auto) needs more than the 48G cgroup. The xtask was OOM-killed at 48.2 GB anon RSS
with only 22 kernel-name filters. That filter list came from an 8192/256 bench trace. It covered 41 of the
71 BF16 kernels, missing the prefill GEMMs, prompt attention, GDN chunk/recurrence and the prefill norms.
Some entries matched no kernel the case launches, and their "0 hazards" results instrumented nothing.

Method (racecheck-families-{bf16,fp8}.txt, racecheck-family-coverage.json):
1. Kernel inventory from nsys of the exact case (`--cuda-graph-trace=node`): 90 kernels.
2. A kernel needs racecheck if and only if its sm_120a SASS has a shared-memory instruction (racecheck detects
   only shared-memory hazards, https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).
   47 BF16 and 51 FP8 kernels qualify.
3. One racecheck run per kernel-name family, each in its own 46G unit. The row is the union of all runs.
4. Coverage receipt per family: a memcheck `--dump-kernel-launches` run with the same `--kernel-name` filter.
   The filter is applied before any tool. kns=norm_wide instrumented the same 152/38 launches under memcheck
   as under racecheck, in 117 s. Every family must instrument at least one launch, and the counts must match
   nsys.
5. Kernels that exceed the cap alone use `name:skip:count` passes (`--launch-skip`, `--launch-count`):
   `gdn_chunk_ninfer_prepare_fused` (2 x 24 of 96: both chunks) and `prefill_fused_quant` (4 x 8 of 256:
   both nvfp4 flag paths, both edges, both chunks). launch_caps records why each subset reaches every shared
   path. These two are narrower than full launch coverage and are reported as such.

Failure modes found and fixed: a SIGTERM-stopped unit reported as success, so a clean summary line is now
required. Rewriting the families file mid-pass garbled a line. Stale output dirs triggered "File exists".
